"""事后疲劳迹象检测（规则叠加层，不影响驾驶风格分类模型）。

以「事件」为单位，在整支影片上找两种疲劳迹象，不裁头尾：

    长闭眼   眼睛闭上至少 1 秒（含闭眼後点头）
    哈欠     嘴巴持续大张至少 2.5 秒

2026-12-04 依 Kxi 逐段核对影片後定案（v4）。前一版的问题与本版的对应修正：

    问题（旧版）                                   修正（本版）
    眯眼、往下看、大笑都被当成闭眼                   闭眼要真的闭上，并排除笑
    低头超过 15° 一律排除，漏掉打瞌睡的点头          开始闭眼时是正脸即可，之後头垂下去继续算
    门槛太严，长时间半闭眼被切成碎片                 双门槛：进入闭眼严、维持闭眼宽
    唱歌时眯眼被当成闭眼                             闭眼期间嘴巴在动就不算
    调手机（转头或仰头）被当成闭眼                   闭眼期间大幅转头就中断，仰头开始不算
    哈欠用固定门槛，镜头偏低的人张大嘴也到不了       哈欠改用相对本趟的门槛
    一次闭眼被重叠窗口算两次，疲劳时段拉得很长       以事件计算，每次事件只归给一个窗口

为什么不排除「眼睛往下看」：MediaPipe 的 eyeLookDown 在真正闭眼时也会升高
（试做中 99% 的闭眼帧都被判成往下看），两者分不开，排除会连真正的闭眼一起丢掉。

核对结果（11 个案例全部判对，其中後 4 个是规则定下後才核对的）：
    P01 8:44 闭眼加点头 8.7 秒、10:22 半闭眼 20.4 秒；P02 IMG_3437 3:26 哈欠；
    P03 test_data_5 4:38 闭眼；P04 0:18 故意闭眼；P05 VID_20261123_175956 13:23 哈欠；
    排除：P03 唱歌 2 处、P01 说话 1 处、调手机 2 处。
限制：规则是在这 11 个案例上调出来的，正式评估需要另外录的测试片段（务必在停好的车里录）。
"""

import numpy as np
import pandas as pd

HZ_DEFAULT = 10.0

# 闭眼：双门槛（hysteresis）
ENTER_BLINK = 0.55      # 进入闭眼：eyeBlink 平均 >= 0.55，或
ENTER_EAR = 0.45        #           EAR <= 个人睁眼基线的 45%
STAY_BLINK = 0.40       # 维持闭眼：eyeBlink >= 0.40，而且
STAY_EAR = 0.62         #           EAR <= 基线的 62%（半闭着的眼睛也继续算）
SMILE_MAX = 0.30        # mouthSmile 超过此值视为在笑，笑时眯眼不算闭眼
ONSET_YAW = 20.0        # 开始闭眼那一刻：转头不超过 20°
ONSET_PITCH_DOWN = -15.0  #             低头不超过 15°
ONSET_PITCH_UP = 15.0     #             仰头不超过 15°（仰头往下看手机不算）
CONT_YAW = 25.0         # 闭眼期间转头超过 25° 就中断（点头可以，转头看别处不行）
GAP_S = 0.3             # 中间缺脸不超过 0.3 秒不打断
MERGE_S = 0.4           # 两段闭眼间隔不超过 0.4 秒合并成一次
MOUTH_STD_MAX = 0.05    # 闭眼期间 jawOpen 标准差超过此值视为在说话或唱歌，不算
CLOSE_MIN_S = 1.0       # 长闭眼至少 1 秒

# 哈欠：相对本趟的门槛（镜头角度不同，jawOpen 的绝对值差很多）
YAWN_JAW_FLOOR = 0.15   # jawOpen 至少 0.15，而且高于本趟第 99 百分位
YAWN_JAW_PCT = 99
YAWN_MAR_X = 1.6        # MAR 至少是本趟中位数的 1.6 倍
YAWN_MIN_S = 2.5        # 持续至少 2.5 秒（说话的张嘴通常不到 1 秒）


def _runs(mask):
    """回传布林序列中连续 True 段的 [起点, 终点) 列表。"""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append([i, j])
            i = j
        else:
            i += 1
    return out


def _merge(segs, max_gap_frames):
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] <= max_gap_frames:
            merged[-1][1] = s[1]
        else:
            merged.append(list(s))
    return merged


def detect_events(frame, include_rejected=False):
    """在一支影片的逐帧缓存表（extract.py 的原始输出）上找疲劳事件。

    frame 不会被修改。回传事件 dict 的列表，依时间排序，每个事件有
    type（"eye closure" 或 "yawn"）、start_s、end_s、dur_s、head_drop_deg、mouth_std。
    include_rejected=True 时连「嘴巴在动而排除」的闭眼也一起回传（kept=False），供检查用。
    """
    from .features import SMOOTH_SAMPLES, drop_flipped_pose, median_filter

    f = drop_flipped_pose(frame.copy())
    if f.empty:
        return []
    for col in ("yaw", "pitch"):
        f[col] = median_filter(f[col].to_numpy(), SMOOTH_SAMPLES)
    t = f["time_s"].to_numpy()
    n = len(t)
    hz = 1.0 / np.median(np.diff(t)) if n > 1 else HZ_DEFAULT

    # 整支影片的中位数当基线（疲劳不裁头尾，所以基线也用全片）
    dy = (f["yaw"] - np.nanmedian(f["yaw"])).to_numpy()
    dp = (f["pitch"] - np.nanmedian(f["pitch"])).to_numpy()
    face = (f["face"] == 1).to_numpy()
    frontal = (face & np.isfinite(dy) & (np.abs(dy) <= ONSET_YAW)
               & (dp >= ONSET_PITCH_DOWN) & (dp <= ONSET_PITCH_UP))
    if not frontal.any() or not np.isfinite(f.loc[frontal, "ear"]).any():
        return []
    ear_med = float(np.nanmedian(f.loc[frontal, "ear"]))
    ear_r = (f["ear"] / ear_med).to_numpy()
    blink = (0.5 * (f["eyeBlinkLeft"] + f["eyeBlinkRight"])).to_numpy()
    smile = (0.5 * (f["mouthSmileLeft"] + f["mouthSmileRight"])).to_numpy()
    jaw = f["jawOpen"].to_numpy()
    mar = f["mar"].to_numpy()
    yaw_ok = ~(np.isfinite(dy) & (np.abs(dy) > CONT_YAW))
    not_smiling = ~(smile > SMILE_MAX)

    enter = face & ((blink >= ENTER_BLINK) | (ear_r <= ENTER_EAR)) & not_smiling & frontal
    stay = face & (blink >= STAY_BLINK) & (ear_r <= STAY_EAR) & not_smiling & yaw_ok

    events = []

    # ---- 长闭眼
    segs, i, gap = [], 0, int(round(GAP_S * hz))
    while i < n:
        if enter[i]:
            j, last, miss = i, i, 0
            while j + 1 < n:
                j += 1
                if stay[j] or enter[j]:
                    last, miss = j, 0
                elif not face[j] and miss < gap:
                    miss += 1
                else:
                    break
            segs.append([i, last + 1])
            i = last + 1
        else:
            i += 1
    for a, z in _merge(segs, int(round(MERGE_S * hz))):
        dur = (z - a) / hz
        if dur < CLOSE_MIN_S:
            continue
        mouth_std = float(np.nanstd(jaw[a:z]))
        kept = mouth_std <= MOUTH_STD_MAX
        if not kept and not include_rejected:
            continue
        drop = (dp[a] - np.nanmin(dp[a:z])) if np.isfinite(dp[a]) else np.nan
        events.append({"type": "eye closure", "start_s": round(float(t[a]), 1),
                       "end_s": round(float(t[z - 1]), 1), "dur_s": round(dur, 1),
                       "head_drop_deg": round(float(drop), 1) if np.isfinite(drop) else np.nan,
                       "mouth_std": round(mouth_std, 3), "kept": kept})

    # ---- 哈欠
    if face.any():
        jaw_thr = max(YAWN_JAW_FLOOR, float(np.nanpercentile(jaw[face], YAWN_JAW_PCT)))
        mar_med = float(np.nanmedian(mar[face]))
        yawn = face & (jaw >= jaw_thr) & (mar >= YAWN_MAR_X * mar_med) & yaw_ok
        for a, z in _merge(_runs(yawn), int(round(GAP_S * hz))):
            dur = (z - a) / hz
            if dur >= YAWN_MIN_S:
                events.append({"type": "yawn", "start_s": round(float(t[a]), 1),
                               "end_s": round(float(t[z - 1]), 1), "dur_s": round(dur, 1),
                               "head_drop_deg": np.nan,
                               "mouth_std": round(float(np.nanstd(jaw[a:z])), 3), "kept": True})

    return sorted(events, key=lambda e: e["start_s"])


def fmt_mmss(s):
    return f"{int(s // 60)}:{int(s % 60):02d}"


def assign_to_windows(events, windows):
    """把每个事件只归给一个窗口：窗口中心离事件开始时间最近的那个。

    窗口每 30 秒前进一步，所以「最近的中心」等於事件落在该窗口中间 30 秒内，
    同一事件不会被重叠的两个窗口重复计算。落在裁掉的头尾范围内的事件，
    归给最前或最後一个窗口。windows 是 dict 列表（会被就地加上疲劳栏位）。
    """
    for w in windows:
        w.update({"closure_count": 0, "longest_closure_s": 0.0, "yawn_count": 0,
                  "fatigue": 0, "fatigue_detail": ""})
    if not windows:
        return windows
    centres = np.array([(w["t_start"] + w["t_end"]) / 2 for w in windows])
    for e in events:
        if not e.get("kept", True):
            continue
        w = windows[int(np.argmin(np.abs(centres - e["start_s"])))]
        if e["type"] == "eye closure":
            w["closure_count"] += 1
            w["longest_closure_s"] = max(w["longest_closure_s"], e["dur_s"])
        else:
            w["yawn_count"] += 1
        w["fatigue"] = 1
        text = f"{e['type']} {e['dur_s']:.1f}s at {fmt_mmss(e['start_s'])}"
        w["fatigue_detail"] = text if not w["fatigue_detail"] else w["fatigue_detail"] + " | " + text
    return windows
