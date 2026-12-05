"""Layer 2 的前半段：基线校准、切窗口、聚合特征。

读取 data/interim/ 下每一份缓存好的 <stem>_frames.csv，输出
data/features/windows.csv，一个 60 秒窗口（50% 重叠）一行。

特征集照 Part 1 锁定的设计：
    说话占比        窗口内 MAR 的方差（相对基线）
    mirror check    yaw 偏离基线超过阈值、且停留时间合理的事件，
                    分左右方向，换算成每分钟次数
    头部动作        yaw 的离散程度与平均角速度、pitch 的离散程度
    表情变化度      41 个表情 blendshape 逐帧变化量的统计量（cues.blendshape_expressiveness）
    身体能量        肩宽归一化後的上半身动作统计量
另外加上 blendshape 聚合特征，独立成几栏，ablation study 要加要拿都乾净。

关於基线：现有五支录影开头都没有「正视前方」那一段，所以改用每支影片
各自的中位数当基线（中位数不受偶发的说话与扫视影响，够稳）。之後录影
如果有拍基线段，就用 --baseline-seconds 从开头那几秒校准。

每支影片属於哪个人，读 data/participants.csv（两栏 video,person）。
没列到的影片才退回 --person 的值，并印出警告。

用法
    python -m src.features [--baseline-seconds N]
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

from . import cues, fatigue

ROOT = cues.ROOT
PARTICIPANTS_PATH = os.path.join(ROOT, "data", "participants.csv")

TRIM_S = 45.0            # 头尾各裁 45 秒，去掉上下车、调手机的杂讯
WINDOW_S = 60.0          # 窗口长度，Part 1 锁定
OVERLAP = 0.5            # 重叠比例，Part 1 锁定，等於每 30 秒推进一个窗口
MIN_FACE_RATIO = 0.7     # 窗口内脸部检出不到七成就丢掉

SMOOTH_SAMPLES = 5       # 头部角度的中值滤波长度，约半秒，压掉 PnP 的抖动
MIRROR_YAW_DEG = 15.0    # 看镜判定：yaw 偏离基线超过这个角度才算一次偏移
MIRROR_MIN_S = 0.3       # 停留太短的算杂讯
MIRROR_MAX_S = 3.0       # 停留太久的不是看镜，是转头看别的
TALK_BLOCK_S = 2.0       # 说话判定：每 2 秒切一块，逐块看有没有在动
TALK_MAR_STD = 0.05      # 块内 MAR 标准差超过这个值，视为嘴部活跃
TALK_MAR_SOFT = 0.04     # 较温和的 MAR 活跃阈值，兼顾斜视角下嘴幅较小的参与者
TALK_JAW_STD = 0.03      # jawOpen 的同款阈值，与 MAR 交叉验证
SCAN_BLOCK_10S = 10.0    # 持续扫视判定：60 秒切 6 个 10 秒子块，过滤单次路口转弯尖峰
SCAN_BLOCK_15S = 15.0    # 持续扫视判定：60 秒切 4 个 15 秒子块，看扫视是否跨子块分布
GATE_YAW_DEG = 11.0      # 姿态门控：转头超过 11° 时嘴宽受透视压缩（5°–15° 扫描最佳点），屏蔽 Expressive 特征
GATE_PITCH_DEG = 15.0    # 姿态门控：大幅低头/抬头超过 15°（看手机/倒车屏/换挡）时同步屏蔽，保留正常点头律动
GATE_SPEED_DEG_S = 20.0  # 姿态门控：瞬时转头角速度超过 20°/s 时一併屏蔽
GROOVE_BLOCK_S = 3.0     # 点头律动：每 3 秒切子块看俯仰活跃占比（过滤单次减速带瞬时弹跳）
FLIP_ROLL_DEG = 90.0     # |roll| 超过这个值视为 solvePnP 解出「翻面」的错误姿态

# 事后疲劳迹象（长闭眼、哈欠）改由 fatigue.py 以事件计算，整支影片不裁头尾，规则与核对结果见该档

# 嘴部与下巴相关的 blendshape 子集（排除眉眼，专门给 Expressive 侦测器用）
MOUTH_BLENDSHAPES = [c for c in cues.EXPR_BLENDSHAPES
                     if c.startswith(("mouth", "jaw"))]

# blendshape 聚合成三个有语义的特征。独立成栏，ablation 时可以整组拿掉
BLEND_AGGREGATES = {
    "bs_smile_mean": ["mouthSmileLeft", "mouthSmileRight"],
    "bs_browdown_mean": ["browDownLeft", "browDownRight"],
    "bs_eyesquint_mean": ["eyeSquintLeft", "eyeSquintRight"],
}


def drop_flipped_pose(frame):
    """solvePnP 偶尔收敛到翻面的错误解（roll 接近 ±180°），那几帧的 yaw、pitch
    也会偏掉 10 到 30°，会被误算成转头或看镜。正常帧的 |roll| 几乎都在 30° 以内，
    中间有一段明显的空档，所以用 90° 切开，把这些帧的头部角度当成缺值。"""
    bad = frame["roll"].abs() > FLIP_ROLL_DEG
    frame.loc[bad, ["yaw", "pitch", "roll"]] = np.nan
    return frame


def median_filter(x, k):
    """中值滤波，两端用边缘值补齐，长度与输入相同。"""
    if k < 3:
        return x
    padded = np.pad(x, k // 2, mode="edge")
    return np.array([np.nanmedian(padded[i:i + k]) for i in range(len(x))])


def excursion_times(dyaw, hz, sign):
    """回传单一方向所有看镜事件在窗口内的中心时间（秒），供计算时间分散度。"""
    active = (dyaw * sign) > MIRROR_YAW_DEG
    times = []
    run = 0
    for idx, a in enumerate(active):
        if a and not np.isnan(a):
            run += 1
        else:
            if MIRROR_MIN_S <= run / hz <= MIRROR_MAX_S:
                times.append((idx - run / 2.0) / hz)
            run = 0
    if MIRROR_MIN_S <= run / hz <= MIRROR_MAX_S:
        times.append((len(active) - run / 2.0) / hz)
    return times


def excursion_events(dyaw, hz, sign):
    """数单一方向的 yaw 偏移事件，停留时间要落在合理区间才算一次。

    sign = +1 看右边，sign = -1 看左边。dyaw 是已经减掉基线的角度。
    """
    return len(excursion_times(dyaw, hz, sign))


def spread_ratio(event_seconds, window_s, block_s):
    """计算看镜事件覆盖了多少比例的子块（区分路口集中看镜与整分钟持续扫视）。"""
    n_blocks = max(1, int(round(window_s / block_s)))
    hit = {min(n_blocks - 1, max(0, int(t // block_s))) for t in event_seconds}
    return len(hit) / float(n_blocks)


def active_ratio(x, hz, block_s, threshold):
    """把序列切成小块，回传「标准差超过阈值」的块数占比，也就是活跃时间比例。"""
    block = max(2, int(block_s * hz))
    stds = [np.nanstd(x[i:i + block]) for i in range(0, len(x) - block + 1, block)]
    stds = [s for s in stds if not np.isnan(s)]
    if not stds:
        return np.nan
    return float(np.mean(np.array(stds) > threshold))


def block_stats(x, hz, block_s, fn):
    """把序列按固定秒数切子块，对每块计算统计量 fn，回传有效子块的值列表。"""
    block = max(2, int(block_s * hz))
    vals = [fn(x[i:i + block]) for i in range(0, len(x) - block + 1, block)]
    return [float(v) for v in vals if not np.isnan(v)]


def window_features(w, hz, trip_scales=None):
    """算出单一窗口的全部特征。w 是这个窗口内的逐帧资料，hz 是取样频率。"""
    dyaw = w["dyaw"].to_numpy()
    spd = np.abs(np.diff(dyaw)) * hz
    left_t = excursion_times(dyaw, hz, -1)
    right_t = excursion_times(dyaw, hz, +1)
    all_t = left_t + right_t
    left_rate = len(left_t) / (WINDOW_S / 60)
    right_rate = len(right_t) / (WINDOW_S / 60)

    yaw_blk_stds = block_stats(dyaw, hz, SCAN_BLOCK_10S, np.nanstd)
    spd_blk_means = block_stats(spd, hz, SCAN_BLOCK_10S, np.nanmean)

    expr_mean = np.nanmean(w["expr"])
    body_mean = np.nanmean(w["body_move"])
    scales = trip_scales or {}
    expr_base = scales.get("expr_med", np.nan)
    body_base = scales.get("body_med", np.nan)
    pitch_thr = max(2.2, scales.get("pitch_std_med", 1.5) * 1.4)

    mar_act = active_ratio(w["dmar"].to_numpy(), hz, TALK_BLOCK_S, TALK_MAR_STD)
    mar_act04 = active_ratio(w["dmar"].to_numpy(), hz, TALK_BLOCK_S, TALK_MAR_SOFT)
    dmar_g = w["dmar_gated"].to_numpy()
    mbs_g = w["mouth_bs_gated"].to_numpy()
    body_g = w["body_gated"].to_numpy()
    dp_g = w["dpitch_gated"].to_numpy()
    mar_g_ratio = active_ratio(dmar_g, hz, TALK_BLOCK_S, TALK_MAR_STD)
    mar_g_04 = active_ratio(dmar_g, hz, TALK_BLOCK_S, TALK_MAR_SOFT)
    mbs_mean = np.nanmean(w["mouth_bs_diff"])
    mbs_g_mean = (float(np.nanmean(mbs_g))
                  if np.any(~np.isnan(mbs_g)) else mbs_mean)
    body_g_mean = (float(np.nanmean(body_g))
                   if np.any(~np.isnan(body_g)) else body_mean)
    pg_g = active_ratio(dp_g, hz, GROOVE_BLOCK_S, pitch_thr)
    pg_u = active_ratio(w["dpitch"].to_numpy(), hz, GROOVE_BLOCK_S, pitch_thr)

    out = {
        "mar_std": np.nanstd(w["dmar"]),
        "mar_active_ratio": mar_act,
        "mar_active_04": mar_act04,
        "mar_gated_ratio": mar_act if np.isnan(mar_g_ratio) else mar_g_ratio,
        "mar_gated_04": mar_act04 if np.isnan(mar_g_04) else mar_g_04,
        "jaw_std": np.nanstd(w["jawOpen"]),
        "jaw_active_ratio": active_ratio(w["jawOpen"].to_numpy(), hz,
                                         TALK_BLOCK_S, TALK_JAW_STD),
        "mouth_bs_diff_mean": mbs_mean,
        "mouth_bs_gated_mean": mbs_g_mean,
        "mirror_left_rate": left_rate,
        "mirror_right_rate": right_rate,
        "mirror_total_rate": left_rate + right_rate,
        "mirror_spread_15s": spread_ratio(all_t, WINDOW_S, SCAN_BLOCK_15S),
        "mirror_spread_10s": spread_ratio(all_t, WINDOW_S, SCAN_BLOCK_10S),
        "head_yaw_std": np.nanstd(dyaw),
        "head_yaw_range": np.nanpercentile(dyaw, 95) - np.nanpercentile(dyaw, 5),
        "head_speed_mean": np.nanmean(spd),
        "yaw_blk_med_std": float(np.median(yaw_blk_stds)) if yaw_blk_stds else np.nan,
        "speed_blk_med": float(np.median(spd_blk_means)) if spd_blk_means else np.nan,
        "speed_blk_p33": float(np.percentile(spd_blk_means, 33)) if spd_blk_means else np.nan,
        "pitch_std": np.nanstd(w["dpitch"]),
        "pitch_groove": pg_u if np.isnan(pg_g) else pg_g,
        "expr_mean": expr_mean,
        "expr_std": np.nanstd(w["expr"]),
        "expr_rel": (expr_mean / (expr_base + 1e-6)
                     if not np.isnan(expr_base) else np.nan),
        "body_mean": body_mean,
        "body_std": np.nanstd(w["body_move"]),
        "body_rel": (body_g_mean / (body_base + 1e-6)
                     if not np.isnan(body_base) else np.nan),
        "ear_mean": np.nanmean(w["ear"]),
        "ear_std": np.nanstd(w["ear"]),
        "face_valid_ratio": w["face"].mean(),
        "pose_valid_ratio": w["pose"].mean(),
    }
    for name, cols in BLEND_AGGREGATES.items():
        out[name] = np.nanmean(w[cols].to_numpy())
    return out


def process_video(path, person, baseline_seconds, trim_s=TRIM_S,
                  trim_start=None, trim_end=None, events_out=None):
    """处理一支影片的缓存表，回传这支影片切出来的所有窗口特征。

    events_out 若是 list，会被加入这支影片的疲劳事件（整支影片计算，不受 trim 影响）。
    """
    t_trim_start = trim_s if trim_start is None else float(trim_start)
    t_trim_end = trim_s if trim_end is None else float(trim_end)
    frame = pd.read_csv(path)
    stem = os.path.basename(path).replace("_frames.csv", "")
    # 疲劳事件在原始逐帧表上计算，必须在裁头尾与其他处理之前
    events = fatigue.detect_events(frame)
    if events_out is not None:
        events_out.extend({"video": stem, "person": person, **e} for e in events)
    t = frame["time_s"].to_numpy()
    hz = 1.0 / np.median(np.diff(t))

    # 先剔除翻面的错误姿态，再平滑，否则 PnP 的抖动会灌水到动作量上
    frame = drop_flipped_pose(frame)
    # 表情变化度改用 blendshape 重算，覆盖 extract.py 写的关键点位移版
    frame["expr"] = cues.blendshape_expressiveness(frame)
    frame["mouth_bs_diff"] = (frame[MOUTH_BLENDSHAPES].diff().abs()
                              .mean(axis=1, skipna=False))
    for col in ("yaw", "pitch"):
        frame[col] = median_filter(frame[col].to_numpy(), SMOOTH_SAMPLES)

    # 基线校准：有拍「正视前方」就用影片最开头那几秒，没有就用裁剪後的中位数。
    # 一定要在裁头尾之前取，否则基线段（就在开头）会先被裁掉
    if baseline_seconds:
        base = frame.loc[t <= t[0] + baseline_seconds]
    else:
        base = frame.loc[(t >= t_trim_start) & (t <= t[-1] - t_trim_end)]
    if base.empty:
        return []
    frame["dyaw"] = frame["yaw"] - np.nanmedian(base["yaw"])
    frame["dpitch"] = frame["pitch"] - np.nanmedian(base["pitch"])
    frame["dmar"] = frame["mar"] - np.nanmedian(base["mar"])

    # 裁掉头尾（时间轴不归零，labels.join 要靠原始秒数对上片段）
    keep = (t >= t_trim_start) & (t <= t[-1] - t_trim_end)
    frame = frame.loc[keep].reset_index(drop=True)
    if frame.empty:
        return []
    t = frame["time_s"].to_numpy()

    # 全姿态门控：大幅转头(>11°)、快速摆头(>20°/s) 或大幅低头/抬头(>15°) 时，
    # 屏蔽 Expressive 相关特征（嘴部、身体、俯仰律动），防看镜/倒车/看手机误判成说话或点头
    dyaw_arr = frame["dyaw"].to_numpy()
    yaw_spd = np.abs(np.diff(dyaw_arr, prepend=dyaw_arr[0])) * hz
    pose_gate = ((frame["dyaw"].abs() > GATE_YAW_DEG)
                 | (yaw_spd > GATE_SPEED_DEG_S)
                 | (frame["dpitch"].abs() > GATE_PITCH_DEG))
    frame["dmar_gated"] = frame["dmar"].mask(pose_gate)
    frame["mouth_bs_gated"] = frame["mouth_bs_diff"].mask(pose_gate)
    frame["body_gated"] = frame["body_move"].mask(pose_gate)
    frame["dpitch_gated"] = frame["dpitch"].mask(pose_gate)

    dp = frame["dpitch_gated"].to_numpy()
    p_stds = [np.nanstd(dp[i:i + 20]) for i in range(0, max(1, len(dp) - 20), 20)]
    p_stds = [s for s in p_stds if not np.isnan(s)]

    # 行程内中位数基准（消除不同人与不同镜头距离带来的基础幅度差异）
    trip_scales = {
        "expr_med": float(np.nanmedian(frame["expr"]))
                    if frame["expr"].notna().any() else np.nan,
        "body_med": float(np.nanmedian(frame["body_gated"]))
                    if frame["body_gated"].notna().any()
                    else (float(np.nanmedian(frame["body_move"]))
                          if frame["body_move"].notna().any() else np.nan),
        "pitch_std_med": float(np.median(p_stds)) if p_stds else 1.5,
    }

    # 滑动窗口，每次前进 30 秒
    step_s = WINDOW_S * (1 - OVERLAP)
    rows = []
    win_id = 0
    start = t[0]
    while start + WINDOW_S <= t[-1]:
        w = frame.loc[(t >= start) & (t < start + WINDOW_S)]
        if len(w) and w["face"].mean() >= MIN_FACE_RATIO:
            row = {"video": stem, "person": person, "window": win_id,
                   "t_start": round(start, 1), "t_end": round(start + WINDOW_S, 1)}
            row.update({k: round(float(v), 5) if not np.isnan(v) else np.nan
                        for k, v in window_features(w, hz, trip_scales).items()})
            rows.append(row)
        win_id += 1
        start += step_s
    # 每个疲劳事件只归给一个窗口（离事件最近的窗口中心），不重复计算
    fatigue.assign_to_windows(events, rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-seconds", type=float, default=0.0,
                        help="use the first N seconds as the calibration "
                             "baseline instead of the whole video median")
    parser.add_argument("--person", default="researcher",
                        help="fallback person id for videos missing from "
                             "data/participants.csv")
    parser.add_argument("--trim", type=float, default=TRIM_S,
                        help="seconds to trim from the start and end of each recording")
    parser.add_argument("--trim-start", type=float, default=None,
                        help="override seconds to trim from the start (default: --trim)")
    parser.add_argument("--trim-end", type=float, default=None,
                        help="override seconds to trim from the end (default: --trim)")
    args = parser.parse_args()

    # 影片 -> 人 的对照表。LOPO 按 person 分组，所以每支影片必须对到正确的人
    people = {}
    if os.path.exists(PARTICIPANTS_PATH):
        mapping = pd.read_csv(PARTICIPANTS_PATH, dtype=str)
        people = dict(zip(mapping["video"].str.strip(), mapping["person"].str.strip()))

    paths = sorted(glob.glob(os.path.join(ROOT, "data", "interim", "*_frames.csv")))
    if not paths:
        raise SystemExit("no cached frame tables in data/interim")

    all_rows = []
    all_events = []
    for path in paths:
        stem = os.path.basename(path).replace("_frames.csv", "")
        person = people.get(stem)
        if person is None:
            person = args.person
            print(f"!! {stem} not in participants.csv, using '{person}'")
        n_before = len(all_events)
        rows = process_video(path, person, args.baseline_seconds, trim_s=args.trim,
                             trim_start=args.trim_start, trim_end=args.trim_end,
                             events_out=all_events)
        print(f"{os.path.basename(path):32s} windows kept {len(rows)}"
              f"  fatigue events {len(all_events) - n_before}")
        all_rows.extend(rows)

    out = pd.DataFrame(all_rows)
    out_path = os.path.join(ROOT, "data", "features", "windows.csv")
    out.to_csv(out_path, index=False)
    print(f"\nwrote {len(out)} windows -> {out_path}")

    ev_cols = ["video", "person", "type", "start_s", "end_s", "dur_s", "head_drop_deg", "mouth_std"]
    ev = pd.DataFrame(all_events, columns=ev_cols + ["kept"])[ev_cols]
    ev_path = os.path.join(ROOT, "data", "features", "fatigue_events.csv")
    ev.to_csv(ev_path, index=False)
    print(f"wrote {len(ev)} fatigue events -> {ev_path}")


if __name__ == "__main__":
    main()
