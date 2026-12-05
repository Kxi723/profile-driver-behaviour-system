"""P5 预览版。structured behavioural assessment report 产生器，输出 HTML。

单一档案。图表是直接拿 pipeline 资料生成的 inline SVG 与 HTML，有 hover tooltip，
另附可收合的资料表供无障碍阅读。唯一的外部资源是 Google Fonts 的字体，
离线时会退回系统字体，版面不受影响。
视觉与 nilai 网页（ui/index.html）一致：深色底、Manrope 字体、橘色强调。
三个类别的色调也与网页首屏相同：橘（Expressive）、暖白（Vigilant）、灰（Calm and Reserved）。

注意：目前的 style label 来自 classify_windows()，那是暂代的分群模型，
凡是依赖它的段落都挂着 DEMO 标记。等训练好的分类器出来，只要换掉那一个
函式，整份报告就跟着升级。

    python -m src.report                       每个人各产生一份
    python -m src.report --person P02          只产生 P02 的
    python -m src.report --person P02 --name "Driver B"   报告上显示的名字另外指定
    -> reports/report_<person>_<date>.html

报告只包含该参与者自己的窗口（windows.csv 的 person 栏），不会混入别人的行程。

报告里的英文叙述遵守本专案的写作规则：英式拼字，句中不用冒号、分号与连字号。
"""

import argparse
import datetime
import html
import json
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from . import cues

ROOT = cues.ROOT
PRED_PATH = os.path.join(ROOT, "data", "features", "predictions.csv")
# 三个类别的固定顺序。CSS 里的 s-0 / s-1 / s-2 配色就照这个索引对应
STYLES = ["Expressive", "Vigilant", "Calm and Reserved"]
# 给参与者看的白话描述，不是技术定义
PERSONA = {
    "Expressive":
        "Because no audio is recorded, the system cannot tell whether you "
        "are singing, chatting with a passenger or thinking aloud. Being "
        "Expressive does not necessarily mean you are an extrovert. It may "
        "simply be a favourite song coming on, catching up with a friend or "
        "a chatty passenger keeping the conversation going.",
    "Vigilant":
        "Because no location data is collected, the system cannot tell "
        "whether each head turn is a necessary junction check or a habit of "
        "closely monitoring traffic. Being Vigilant does not mean "
        "exaggerated movements. It reflects staying aware of your "
        "surroundings, whether looking around during a traffic jam, checking "
        "for an overtake or simply being a watchful driver.",
    "Calm and Reserved":
        "Calm is set as default because driving requires sustained focus, "
        "and no driver stays lively or constantly scanning the whole trip. "
        "Falling outside Expressive and Vigilant reflects a composed, "
        "unhurried style behind the wheel, with smooth, steady posture and "
        "minimal unnecessary movement.",
}

# 丢进暂代分群模型的特征栏，与 analysis/unsupervised_preview.py 用的是同一组
FEATURES = ["mar_std", "mar_active_ratio", "jaw_std", "jaw_active_ratio",
            "mirror_left_rate", "mirror_right_rate",
            "head_yaw_std", "head_yaw_range", "head_speed_mean", "pitch_std",
            "expr_mean", "expr_std", "body_mean", "body_std"]

# 特征栏名对应到报告上的白话说法（目前保留备用，正文里是直接写死的）
CUE_LABELS = {"jaw_active_ratio": "mouth activity",
              "mirror_rate": "mirror checks per min",
              "head_yaw_std": "head movement",
              "expr_mean": "facial expressiveness",
              "body_mean": "body movement"}


# --------------------------------------------------------------------------
# 分类：优先读 classify.py 的预测，没有才退回 KMeans 暂代
# --------------------------------------------------------------------------

def classify_windows(df):
    """回传 (labels, both_flags, mode)。

    有 data/features/predictions.csv（classify.py / cloud_job.py 的输出）就照它，
    mode 是 "trained"（人工标注训练）或 "demo-labels"（DEMO 伪标注训练）。
    若 predictions.csv 含有 both 栏（Expressive 与 Vigilant 同时触发），一并读出。
    没有的话退回 KMeans 暂代，mode 回传 "demo"。
    """
    if os.path.exists(PRED_PATH):
        pred = pd.read_csv(PRED_PATH)
        merged = df[["video", "window"]].merge(pred, on=["video", "window"],
                                               how="left")
        if merged["style"].notna().all():
            source = str(merged["label_source"].iloc[0])
            if "both" in merged.columns:
                both = [bool(x) if pd.notna(x) else False for x in merged["both"]]
            elif {"is_expressive", "is_vigilant"} <= set(merged.columns):
                both = [
                    bool(int(e) == 1 and int(v) == 1)
                    if (pd.notna(e) and pd.notna(v)) else False
                    for e, v in zip(merged["is_expressive"], merged["is_vigilant"])
                ]
            else:
                both = [False] * len(merged)
            return list(merged["style"]), both, ("trained" if source.startswith("human")
                                                 else "demo-labels")
        print("!! predictions.csv does not cover every window, "
              "falling back to the placeholder grouping")

    X = StandardScaler().fit_transform(df[FEATURES])
    km = KMeans(n_clusters=3, n_init=50, random_state=42).fit(X)
    z = pd.DataFrame(X, columns=FEATURES)
    z["c"] = km.labels_
    means = z.groupby("c").mean()
    expressive = means["jaw_active_ratio"].idxmax()
    rest = [c for c in means.index if c != expressive]
    mirror = means.loc[rest, ["mirror_left_rate", "mirror_right_rate"]].sum(axis=1)
    vigilant = mirror.idxmax()
    calm = [c for c in rest if c != vigilant][0]
    name = {expressive: "Expressive", vigilant: "Vigilant",
            calm: "Calm and Reserved"}
    return [name[c] for c in km.labels_], [False] * len(df), "demo"


def _style_counts(sub):
    """按方案 A 计分：both 窗口同时给 Expressive 与 Vigilant 各加 1 分。"""
    c = {s: 0 for s in STYLES}
    for _, r in sub.iterrows():
        if bool(r.get("both", False)):
            c["Expressive"] += 1
            c["Vigilant"] += 1
        elif r["style"] in c:
            c[r["style"]] += 1
        else:
            c["Calm and Reserved"] += 1
    return c


def _pct_map(counts):
    """将三类计数换算成严格加总 100% 的整数百分比字典（与 ui/app.html 一致）。"""
    score_total = sum(counts.values())
    if not score_total:
        return {s: 0 for s in STYLES}
    p = {s: int(round(100.0 * counts[s] / score_total)) for s in STYLES}
    diff = 100 - sum(p.values())
    if diff != 0:
        top = max(STYLES, key=lambda s: counts[s])
        p[top] += diff
    return p


def _dominant_style(counts):
    """与 ui/app.html 相同的 25% 透明区间判定规则。"""
    score_total = sum(counts.values())
    if not score_total:
        return "Calm and Reserved"
    pe = counts["Expressive"] / score_total
    pv = counts["Vigilant"] / score_total
    if pe >= 0.25 and pv >= 0.25 and abs(pe - pv) <= 0.05:
        return "Expressive and Vigilant"
    if pe >= 0.25 and pe >= pv:
        return "Expressive"
    if pv >= 0.25 and pv > pe:
        return "Vigilant"
    return "Calm and Reserved"


# --------------------------------------------------------------------------
# SVG 绘图工具
# --------------------------------------------------------------------------

def esc(s):
    return html.escape(str(s), quote=True)


def fmt_mmss(seconds):
    return f"{int(seconds) // 60}m {int(seconds) % 60:02d}s"


def donut_svg(counts, total):
    """依各类别的窗口数画环圈图，弧段之间留空隙，每段带 hover tooltip。"""
    import math
    cx = cy = 105
    r = 78
    stroke = 30
    gap_deg = 2.5
    angle = -90.0
    arcs = []
    for s in STYLES:
        n = int(counts.get(s, 0))
        if n == 0:
            continue
        span = 360.0 * n / total - gap_deg
        a0 = math.radians(angle + gap_deg / 2)
        a1 = math.radians(angle + gap_deg / 2 + span)
        x0, y0 = cx + r * math.cos(a0), cy + r * math.sin(a0)
        x1, y1 = cx + r * math.cos(a1), cy + r * math.sin(a1)
        large = 1 if span > 180 else 0
        pct = 100.0 * n / total
        arcs.append(
            f'<path d="M {x0:.1f} {y0:.1f} A {r} {r} 0 {large} 1 '
            f'{x1:.1f} {y1:.1f}" fill="none" class="s-{STYLES.index(s)}-st" '
            f'stroke-width="{stroke}" data-tip="{esc(s)} · {n} windows '
            f'({pct:.0f}%)"/>')
        mid = math.radians(angle + gap_deg / 2 + span / 2)
        if pct >= 8:
            lx = cx + (r) * math.cos(mid)
            ly = cy + (r) * math.sin(mid)
            arcs.append(f'<text x="{lx:.0f}" y="{ly:.0f}" '
                        f'class="donut-pct t-{STYLES.index(s)}" '
                        f'text-anchor="middle" dy="4">{pct:.0f}%</text>')
        angle += span + gap_deg
    return (f'<svg viewBox="0 0 210 210" class="donut" role="img" '
            f'aria-label="style share donut">{"".join(arcs)}</svg>')


def _fatigue_tip(r):
    """若该窗口被分到疲劳事件，回传附加在 tooltip 後的说明字串（事件类型、长度、时间点）。

    疲劳事件由 fatigue.py 在整支影片上以事件计算，每个事件只归给一个窗口。
    """
    if not bool(int(r.get("fatigue", 0) or 0)):
        return ""
    detail = r.get("fatigue_detail", "")
    if not isinstance(detail, str) or not detail:
        return " · Fatigue cue"
    return " · Fatigue cue (" + detail.replace(" | ", ", ") + ")"


def timeline_svg(df, trips, trip_minutes):
    """一张 SVG，每趟以交错双轨呈现 60 秒、50% 重叠窗口（上轨 0/2/4…，下轨 1/3/5…）。

    锁定合理的胶囊宽高比（每分钟 28–54 px，高 14 px），避免短行程被拉成长条、
    也避免超长行程被挤扁；长于画布时外层容器可横向平滑滚动。
    """
    import math
    bar_h, lane_gap, trip_gap = 14, 5, 22
    row_h = bar_h * 2 + lane_gap + trip_gap
    top_pad, pad_l, pad_r = 14, 58, 18
    base_width = 860
    base_plot_w = base_width - pad_l - pad_r

    raw_max_min = max(float(df.t_end.max()) / 60.0, 1.0)
    # 刻度步长随最长行程动态调整，末尾总是向上对齐到完整刻度（例如 23.5m -> 25m）
    tick_step = 2 if raw_max_min <= 18 else (5 if raw_max_min <= 40 else 10)
    axis_min = max(int(math.ceil(raw_max_min / tick_step) * tick_step), 10)
    scale = max(28.0, base_plot_w / axis_min)
    width = max(base_width, int(math.ceil(pad_l + axis_min * scale + pad_r)))

    defs = ('<defs><linearGradient id="bothGrad" x1="0" y1="0" x2="1" y2="1">'
            '<stop offset="50%" stop-color="#F28C28"/>'
            '<stop offset="50%" stop-color="#E7E5E0"/></linearGradient></defs>')
    parts = [defs]
    fatigue_rings = []
    for i, v in enumerate(trips):
        y0 = top_pad + i * row_h
        y_lbl = y0 + bar_h + lane_gap / 2 + 4.0
        parts.append(f'<text x="{pad_l - 12}" y="{y_lbl:.1f}" '
                     f'class="ax" text-anchor="end">Trip {i + 1}</text>')
        sub = df[df.video == v].sort_values("t_start").reset_index(drop=True)
        first_start = float(sub.t_start.iloc[0]) if len(sub) else 0.0
        for _, r in sub.iterrows():
            if "window" in sub.columns and pd.notna(r["window"]):
                lane = int(r["window"]) % 2
            else:
                lane = int(round((float(r.t_start) - first_start) / 30.0)) % 2
            y = y0 + lane * (bar_h + lane_gap)
            x = pad_l + float(r.t_start) / 60.0 * scale
            gap_x = 3.0 if scale >= 34.0 else 2.2
            w = max((float(r.t_end) - float(r.t_start)) / 60.0 * scale - gap_x, 4.0)
            is_both = bool(r.get("both", False))
            if is_both:
                fill_attr = 'fill="url(#bothGrad)"'
                label = "Expressive + Vigilant"
            else:
                si = STYLES.index(r.style)
                fill_attr = f'class="s-{si}"'
                label = r.style
            tip = (f'Trip {i + 1} · {fmt_mmss(r.t_start)} to '
                   f'{fmt_mmss(r.t_end)} · {esc(label)}{esc(_fatigue_tip(r))}')
            parts.append(
                f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{bar_h}" '
                f'rx="4.5" {fill_attr} data-tip="{tip}"/>')
            if bool(int(r.get("fatigue", 0) or 0)):
                fatigue_rings.append(
                    f'<rect x="{x - 1.4:.1f}" y="{y - 1.4:.1f}" '
                    f'width="{w + 2.8:.1f}" height="{bar_h + 2.8:.1f}" '
                    f'rx="5.5" class="fat-ring" data-tip="{tip}"/>')
    h = top_pad + len(trips) * row_h - trip_gap + 32
    ticks = []
    for m in range(0, int(axis_min) + 1, tick_step):
        x = pad_l + m * scale
        ticks.append(f'<line x1="{x:.1f}" y1="6" x2="{x:.1f}" '
                     f'y2="{h - 22}" class="grid"/>'
                     f'<text x="{x:.1f}" y="{h - 6}" class="ax" '
                     f'text-anchor="middle">{m}m</text>')
    # 始终保留最小宽度，避免手机端把整张时间轴硬压成蚂蚁大小；靠横向暗色滚动条顺滑滑动
    min_w = max(width, 640)
    return (f'<div class="tl-card"><svg viewBox="0 0 {width} {h}" '
            f'class="tl-svg" style="min-width:{min_w}px" role="img" '
            f'aria-label="trip timelines">'
            f'{"".join(ticks)}{"".join(parts)}{"".join(fatigue_rings)}'
            f'</svg></div>'
            f'<div class="tl-readout" id="tlReadout">Tap or hover any window '
            f'to inspect its time, style and fatigue details.</div>')


def consistency_html(df, trips, talk_col):
    """方案 1：指标范围条 + 稳定度标签（Steady / Moderate / Varies），手机端完全自适应。"""
    if len(trips) < 2:
        return (
            '<div class="cons-card"><p class="cons-empty">Only one trip has '
            'been analysed so far. Record at least two trips to see whether '
            'your driving cues stay steady from trip to trip.</p></div>'
        )

    specs = [
        ("Mouth activity",
         df.groupby("video")[talk_col].mean() * 100.0,
         lambda v: f"{v:.0f}%", 60.0),
        ("Mirror checks",
         df.groupby("video").apply(
             lambda g: (g.mirror_left_rate + g.mirror_right_rate).mean(),
             include_groups=False),
         lambda v: f"{v:.1f} /min", 12.0),
        ("Head movement",
         df.groupby("video").head_yaw_std.mean(),
         lambda v: f"{v:.1f}°", 20.0),
        ("Facial expressiveness",
         df.groupby("video").expr_mean.mean(),
         lambda v: f"{v:.3f}", 0.025),
        ("Body movement",
         df.groupby("video").body_mean.mean(),
         lambda v: f"{v:.3f}", 0.08),
    ]

    rows = []
    for label, series, fmt, floor_max in specs:
        vals = series.reindex(trips).dropna().to_numpy(dtype=float)
        if not len(vals):
            continue
        avg = float(np.mean(vals))
        lo = float(np.min(vals))
        hi = float(np.max(vals))
        sd = float(np.std(vals, ddof=0))
        cv = (sd / avg) if avg > 1e-6 else 0.0
        if cv <= 0.20:
            lvl, cls = "Steady", "st-steady"
        elif cv <= 0.40:
            lvl, cls = "Moderate", "st-mod"
        else:
            lvl, cls = "Varies", "st-varies"

        scale_max = max(floor_max, hi * 1.15, 1e-6)
        lo_p = min(100.0, max(0.0, 100.0 * lo / scale_max))
        hi_p = min(100.0, max(lo_p, 100.0 * hi / scale_max))
        avg_p = min(100.0, max(0.0, 100.0 * avg / scale_max))
        span_w = max(hi_p - lo_p, 1.5)

        rows.append(f"""
      <div class="cons-row">
        <div class="cons-top">
          <div class="cons-name"><b>{esc(label)}</b><span>avg {fmt(avg)}</span></div>
          <span class="st-pill {cls}">{lvl}</span>
        </div>
        <div class="cons-bar" aria-hidden="true">
          <span class="cons-span" style="left:{lo_p:.1f}%;width:{span_w:.1f}%"></span>
          <i class="cons-avg" style="left:{avg_p:.1f}%"></i>
        </div>
        <div class="cons-foot"><span>Lowest trip {fmt(lo)}</span><span>Highest trip {fmt(hi)}</span></div>
      </div>""")
    return f'<div class="cons-card">{"".join(rows)}</div>'


def excerpt_svg(df, trips):
    """截一段原始的 yaw 与嘴部讯号，下面配上对应的 style 色带。

    作用是让读者看到「系统到底在看什麽」，而不是只看到结论。
    """
    variety = {v: df.loc[df.video == v, "style"].nunique() for v in trips}
    video = max(variety, key=variety.get)
    frames = pd.read_csv(os.path.join(ROOT, "data", "interim",
                                      f"{video}_frames.csv"),
                         usecols=["time_s", "jawOpen", "yaw"])
    sub = df[df.video == video]
    t0 = float(sub.t_start.min())
    seg = frames[(frames.time_s >= t0) & (frames.time_s <= t0 + 300)].copy()
    seg = seg.iloc[::4]                       # 抽到约 2.5 Hz，画图够用了

    width, pad_l = 880, 58
    plot_w = width - pad_l - 14

    def poly(series, y_top, y_h):
        s = series.to_numpy(dtype=float)
        t = seg.time_s.to_numpy()
        lo, hi = np.nanpercentile(s, 1), np.nanpercentile(s, 99)
        span = (hi - lo) or 1.0
        pts = []
        for ti, vi in zip(t, s):
            if np.isnan(vi):
                continue
            x = pad_l + (ti - t0) / 300 * plot_w
            y = y_top + y_h - (min(max(vi, lo), hi) - lo) / span * y_h
            pts.append(f"{x:.1f},{y:.1f}")
        return " ".join(pts)

    parts = [
        '<defs><linearGradient id="bothGradEx" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="50%" stop-color="#F28C28"/>'
        '<stop offset="50%" stop-color="#E7E5E0"/></linearGradient></defs>',
        f'<text x="{pad_l - 10}" y="40" class="ax" text-anchor="end">head</text>',
        f'<text x="{pad_l - 10}" y="53" class="ax" text-anchor="end">turn</text>',
        f'<polyline points="{poly(seg.yaw, 12, 66)}" class="sig"/>',
        f'<text x="{pad_l - 10}" y="118" class="ax" text-anchor="end">mouth</text>',
        f'<text x="{pad_l - 10}" y="131" class="ax" text-anchor="end">open</text>',
        f'<polyline points="{poly(seg.jawOpen, 92, 62)}" class="sig"/>',
        f'<text x="{pad_l - 10}" y="186" class="ax" text-anchor="end">style</text>',
    ]
    fat_rings = []
    ex_sub = sub[sub.t_start < t0 + 300].sort_values("t_start").reset_index(drop=True)
    for _, r in ex_sub.iterrows():
        if "window" in ex_sub.columns and pd.notna(r["window"]):
            lane = int(r["window"]) % 2
        else:
            lane = int(round((float(r.t_start) - t0) / 30.0)) % 2
        y = 166 + lane * 18
        x = pad_l + (max(r.t_start, t0) - t0) / 300 * plot_w
        x1 = pad_l + (min(r.t_end, t0 + 300) - t0) / 300 * plot_w
        w = max(x1 - x - 3.0, 4.0)
        is_both = bool(r.get("both", False))
        if is_both:
            fill_attr = 'fill="url(#bothGradEx)"'
            label = "Expressive + Vigilant"
        else:
            si = STYLES.index(r.style)
            fill_attr = f'class="s-{si}"'
            label = r.style
        tip = f'{fmt_mmss(r.t_start)} to {fmt_mmss(r.t_end)} · {esc(label)}{esc(_fatigue_tip(r))}'
        parts.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" '
                     f'height="13" rx="4" {fill_attr} data-tip="{tip}"/>')
        if bool(int(r.get("fatigue", 0) or 0)):
            fat_rings.append(
                f'<rect x="{x - 1.4:.1f}" y="{y - 1.4:.1f}" width="{w + 2.8:.1f}" '
                f'height="15.8" rx="5" class="fat-ring" data-tip="{tip}"/>')
    parts.extend(fat_rings)
    for m in range(0, 6):
        x = pad_l + m / 5 * plot_w
        parts.append(f'<line x1="{x:.0f}" y1="8" x2="{x:.0f}" y2="202" '
                     f'class="grid"/>'
                     f'<text x="{x:.0f}" y="218" class="ax" '
                     f'text-anchor="middle">{fmt_mmss(t0 + m * 60)}</text>')
    return (f'<svg viewBox="0 0 {width} 228" class="wide" role="img" '
            f'aria-label="raw signal excerpt">{"".join(parts)}</svg>',
            trips.index(video) + 1)


# --------------------------------------------------------------------------
# 组装报告
# --------------------------------------------------------------------------

CSS = """
/* 视觉与 nilai 网页（ui/index.html）一致：深色底、暖白字、橘色只给重点，
   三种风格的色调是橘（Expressive）、暖白（Vigilant）、灰（Calm and Reserved），靠明暗就分得开。
   报告只有深色一套，列印时也保留底色 */
:root { color-scheme: dark;
  --bg:#111214; --ink:#F2F1EE; --ink2:#A3A7AF; --muted:#7A7F87;
  --grid:rgba(255,255,255,.09); --hair:rgba(255,255,255,.09);
  --accent:#F28C28; --badge-bg:rgba(242,140,40,.16); --badge-fg:#F28C28;
  --card:linear-gradient(180deg,#202226,#16171A);
  --s0:#F28C28; --s1:#E7E5E0; --s2:#646970; }
* { box-sizing:border-box; }
html { background:var(--bg); }
body { font-family:'Manrope',system-ui,-apple-system,"Segoe UI",sans-serif;
  background:var(--bg); color:var(--ink); margin:0; padding:0 24px 72px;
  line-height:1.55; -webkit-print-color-adjust:exact; print-color-adjust:exact; }
.page { max-width:920px; margin:0 auto; }
.top { display:flex; align-items:center; justify-content:space-between;
  height:60px; border-bottom:1px solid var(--hair); }
.wordmark { font-family:'Nunito','Manrope',sans-serif; font-weight:900;
  font-size:24px; letter-spacing:-.02em; line-height:1; color:#fff; }
.wordmark i { font-style:italic; color:var(--accent); }
.top span:last-child { font-size:13px; font-weight:600; color:var(--ink2); }
.hero { padding:56px 0 8px; }
.eyebrow { font-size:13px; font-weight:600; letter-spacing:.01em;
  color:var(--ink2); margin:0 0 14px; }
.hero h1 { font-size:clamp(40px,7vw,68px); line-height:1; font-weight:700;
  letter-spacing:-.045em; margin:0 0 16px; max-width:14ch; }
.hero h1 em { font-style:normal; color:var(--accent); }
.hero .sub { font-size:17px; line-height:1.6; color:var(--ink2); margin:0;
  max-width:56ch; }
.tiles { display:grid; grid-template-columns:repeat(2,1fr);
  gap:12px; margin:32px 0 0; }
@media (min-width:640px) { .tiles { grid-template-columns:repeat(4,1fr); } }
.tile { background:var(--card); border:1px solid var(--hair);
  border-radius:14px; padding:16px 18px; }
.tile .v { font-size:30px; font-weight:700; letter-spacing:-.03em; line-height:1.1;
  font-variant-numeric:tabular-nums; }
.tile .k { font-size:12.5px; color:var(--ink2); margin-top:4px; }
section + section { margin-top:72px; }
h2 { font-size:clamp(26px,4.4vw,34px); line-height:1.1; font-weight:700;
  letter-spacing:-.035em; margin:0 0 10px; }
.badge { background:var(--badge-bg); color:var(--badge-fg); font-size:10.5px;
  font-weight:700; padding:3px 10px; border-radius:999px; letter-spacing:.08em;
  vertical-align:middle; margin-left:10px; }
p.lead { color:var(--ink2); font-size:15.5px; line-height:1.6; margin:0 0 22px;
  max-width:64ch; }
.card-row { display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr));
  gap:16px; }
.persona { background:var(--card); border:1px solid var(--hair);
  border-radius:24px; padding:22px; position:relative; overflow:hidden;
  display:flex; flex-direction:column; }
.persona.dom { border-color:var(--accent); }
.persona h3 { margin:0 0 8px; font-size:17px; font-weight:700;
  letter-spacing:-.01em; display:flex; gap:9px; align-items:center; }
.swatch { width:10px; height:10px; border-radius:3px; display:inline-block;
  flex:none; }
.persona p { font-size:14px; line-height:1.6; color:var(--ink2); margin:0 0 18px;
  flex:1; }
.share-track { background:rgba(255,255,255,.08); border-radius:4px; height:8px;
  overflow:hidden; }
.share-fill { height:100%; border-radius:4px;
  animation:grow 0.9s cubic-bezier(.2,.7,.3,1) both; }
.persona .pct { font-size:13px; font-weight:600; margin-top:8px;
  font-variant-numeric:tabular-nums; }
.dom-tag { position:absolute; top:20px; right:20px; font-size:10px;
  font-weight:700; letter-spacing:.1em; color:var(--accent); }
.split { display:flex; gap:40px; align-items:center; flex-wrap:wrap;
  background:var(--card); border:1px solid var(--hair); border-radius:24px;
  padding:24px 28px; }
.donut { width:220px; }
.donut-pct { font-size:11px; font-weight:700; }
.t-0, .t-1 { fill:#111214; } .t-2 { fill:#fff; }
.legend { font-size:15px; }
.legend div { display:flex; align-items:center; gap:10px; margin:10px 0;
  color:var(--ink2); }
.legend b { color:var(--ink); font-variant-numeric:tabular-nums; }
.tripbars { display:flex; flex-direction:column; gap:16px; margin:0;
  background:var(--card); border:1px solid var(--hair); border-radius:24px;
  padding:22px 24px; }
.triprow { display:grid; grid-template-columns:116px 1fr; align-items:center; gap:12px; }
.trip-head { display:flex; align-items:baseline; justify-content:space-between; gap:8px; }
.trip-id { display:flex; align-items:baseline; gap:8px; white-space:nowrap; }
.trip-id .tl { font-size:13.5px; font-weight:700; color:var(--ink); }
.trip-id .tm { font-size:12px; color:var(--ink2); font-variant-numeric:tabular-nums; }
.trip-pcts { display:none; align-items:center; gap:10px; font-size:12px;
  font-weight:600; color:var(--ink2); font-variant-numeric:tabular-nums; }
.trip-pcts span { display:inline-flex; align-items:center; gap:4px; }
.trip-pcts i { width:7px; height:7px; border-radius:2px; display:inline-block; }
.bar { display:flex; gap:2px; height:26px; width:100%; }
.seg { height:100%; border-radius:4px; min-width:3px; display:flex;
  align-items:center; justify-content:center; font-size:11.5px;
  font-weight:700; overflow:hidden; white-space:nowrap; padding:0 4px;
  font-variant-numeric:tabular-nums; }
.seg.bg-0, .seg.bg-1 { color:#111214; } .seg.bg-2 { color:#fff; }
.seg:first-child { border-top-left-radius:7px; border-bottom-left-radius:7px; }
.seg:last-child { border-top-right-radius:7px; border-bottom-right-radius:7px; }
.wide { width:100%; background:var(--card); border:1px solid var(--hair);
  border-radius:24px; padding:18px 16px; display:block; }
.tl-card { background:var(--card); border:1px solid var(--hair);
  border-radius:24px; padding:18px 16px 12px; overflow-x:auto;
  -webkit-overflow-scrolling:touch; }
.tl-card::-webkit-scrollbar { height:6px; }
.tl-card::-webkit-scrollbar-track { background:rgba(255,255,255,.06); border-radius:999px; }
.tl-card::-webkit-scrollbar-thumb { background:rgba(255,255,255,.24); border-radius:999px; }
.tl-card::-webkit-scrollbar-thumb:hover { background:rgba(242,140,40,.75); }
.tl-card::-webkit-scrollbar-thumb:active { background:var(--accent); }
.tl-card::-webkit-scrollbar-button { display:none; width:0; height:0; }
@supports not selector(::-webkit-scrollbar) {
  .tl-card { scrollbar-width:thin; scrollbar-color:rgba(255,255,255,.24) rgba(255,255,255,.06); }
}
.tl-svg { width:100%; height:auto; display:block; }
.tl-svg rect[data-tip] { cursor:pointer; }
.tl-svg rect.tl-sel { stroke:#fff; stroke-width:2.2; }
.tl-readout { margin-top:10px; padding:10px 14px; border-radius:12px;
  background:rgba(255,255,255,.04); border:1px solid var(--hair);
  font-size:13px; color:var(--ink2); font-variant-numeric:tabular-nums; }
.tl-readout.active { color:var(--ink); border-color:rgba(242,140,40,.45); }
/* 跨趟稳定度卡片（方案 1） */
.cons-card { background:var(--card); border:1px solid var(--hair);
  border-radius:24px; padding:20px 24px; display:flex; flex-direction:column; gap:18px; }
.cons-empty { margin:0; font-size:14.5px; color:var(--ink2); }
.cons-row { display:flex; flex-direction:column; gap:8px; }
.cons-row + .cons-row { padding-top:16px; border-top:1px solid var(--grid); }
.cons-top { display:flex; align-items:center; justify-content:space-between; gap:10px; }
.cons-name { display:flex; align-items:baseline; flex-wrap:wrap; gap:6px 10px; }
.cons-name b { font-size:15px; font-weight:700; color:var(--ink); }
.cons-name span { font-size:13.5px; font-weight:600; color:var(--accent);
  font-variant-numeric:tabular-nums; }
.st-pill { font-size:11.5px; font-weight:700; padding:3px 10px; border-radius:999px;
  white-space:nowrap; }
.st-steady { background:rgba(231,229,224,.12); color:#E7E5E0; border:1px solid rgba(231,229,224,.24); }
.st-mod { background:rgba(255,255,255,.06); color:var(--ink2); border:1px solid var(--hair); }
.st-varies { background:rgba(242,140,40,.14); color:var(--accent); border:1px solid rgba(242,140,40,.32); }
.cons-bar { position:relative; height:6px; border-radius:999px; background:rgba(255,255,255,.08); }
.cons-span { position:absolute; top:0; bottom:0; border-radius:999px;
  background:rgba(242,140,40,.45); }
.cons-avg { position:absolute; top:50%; width:12px; height:12px; border-radius:50%;
  background:#fff; border:2px solid #16171A; transform:translate(-50%,-50%); }
.cons-foot { display:flex; justify-content:space-between; font-size:12px; color:var(--muted);
  font-variant-numeric:tabular-nums; }
@media (max-width:640px) {
  body { padding:0 16px 56px; }
  .tripbars { padding:18px 16px; gap:18px; }
  .triprow { grid-template-columns:1fr; gap:8px; }
  .trip-pcts { display:flex; }
  .bar { height:22px; }
  .seg { font-size:10.5px; }
  .seg .seg-name { display:none; }
  .tl-card { padding:14px 12px 10px; border-radius:18px; }
  .cons-card { padding:18px 16px; border-radius:18px; }
}
svg text { font-family:'Manrope',system-ui,sans-serif; }
svg .ax { font-size:12px; fill:var(--muted); }
svg .lbl { font-size:11.5px; fill:var(--ink2); }
svg .grid { stroke:var(--grid); stroke-width:1; }
svg .track { stroke:rgba(255,255,255,.14); stroke-width:2; stroke-linecap:round; }
svg .dot { fill:var(--accent); stroke:#1B1C20; stroke-width:2; }
svg .dot-n { font-size:9px; fill:var(--muted); }
svg .sig { fill:none; stroke:#C9CCD2; stroke-width:1.3; }
.s-0 { fill:var(--s0); } .s-1 { fill:var(--s1); } .s-2 { fill:var(--s2); }
.fat-ring { fill:none; stroke:#EF4444; stroke-width:2.1; pointer-events:stroke; }
.tl-legend { display:flex; flex-wrap:wrap; gap:14px 20px; align-items:center;
  margin:0 0 14px; font-size:13px; color:var(--ink2); }
.tl-legend span { display:inline-flex; align-items:center; gap:7px; }
.swatch-both { background:linear-gradient(135deg,var(--s0) 50%,var(--s1) 50%); }
.swatch-fat { width:14px; height:10px; border-radius:3px; background:transparent;
  border:2px solid #EF4444; display:inline-block; flex:none; }
.s-0-st { stroke:var(--s0); } .s-1-st { stroke:var(--s1); }
.s-2-st { stroke:var(--s2); }
.bg-0 { background:var(--s0); } .bg-1 { background:var(--s1); }
.bg-2 { background:var(--s2); }
.evi { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr));
  gap:16px; }
.evi .cell { background:var(--card); border:1px solid var(--hair);
  border-radius:14px; padding:18px; }
.evi h4 { margin:0 0 14px; font-size:14px; font-weight:700; letter-spacing:-.01em; }
.evi .row { display:flex; align-items:center; gap:10px; margin:9px 0; }
.evi .who { width:38px; font-size:11.5px; color:var(--ink2); }
.evi .tr { flex:1; background:rgba(255,255,255,.08); height:6px; border-radius:3px; }
.evi .fl { height:100%; border-radius:3px;
  animation:grow 0.9s cubic-bezier(.2,.7,.3,1) both; }
.evi .val { width:46px; font-size:12px; font-weight:600;
  font-variant-numeric:tabular-nums; text-align:right; }
.moments { display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr));
  gap:16px; }
.moment { background:var(--card); border:1px solid var(--hair);
  border-radius:14px; padding:18px; }
.moment .t { font-size:12px; font-weight:600; letter-spacing:.08em;
  text-transform:uppercase; color:var(--ink2);
  font-variant-numeric:tabular-nums; margin-bottom:8px; }
.moment b { font-size:17px; letter-spacing:-.01em; }
.moment p { font-size:14.5px; color:var(--ink2); margin:6px 0 0; }
.note { background:var(--accent); color:#111214; padding:22px 26px;
  font-size:15px; line-height:1.6; border-radius:24px; margin-top:72px; }
.note b { display:block; font-size:20px; letter-spacing:-.02em; margin-bottom:4px; }
details { margin-top:16px; font-size:14px; }
summary { cursor:pointer; color:var(--accent); font-weight:700; }
table { border-collapse:collapse; width:100%; margin-top:10px; }
th,td { border-bottom:1px solid var(--grid); padding:9px 10px;
  text-align:left; font-variant-numeric:tabular-nums; }
th { color:var(--ink2); font-size:11px; text-transform:uppercase;
  letter-spacing:.1em; font-weight:600; }
.foot { color:var(--muted); font-size:13px; line-height:1.6; margin-top:28px;
  border-top:1px solid var(--grid); padding-top:18px; }
#tip { position:fixed; pointer-events:none; background:#F2F1EE;
  color:#111214; font-size:12.5px; font-weight:600; padding:6px 11px;
  border-radius:8px; opacity:0; transition:opacity 0.12s; z-index:10;
  max-width:260px; }
@keyframes grow { from { width:0; } }
@media (prefers-reduced-motion: reduce) {
  .share-fill,.evi .fl { animation:none; } }
@media print { .share-fill,.evi .fl { animation:none; }
  section { break-inside:avoid; } }
"""

JS = """
const tip = document.getElementById('tip');
const tlReadout = document.getElementById('tlReadout');
let activeRect = null;
document.addEventListener('mousemove', e => {
  const el = e.target.closest('[data-tip]');
  if (el) { tip.textContent = el.getAttribute('data-tip');
    tip.style.opacity = 1;
    tip.style.left = Math.min(e.clientX + 14, innerWidth - 270) + 'px';
    tip.style.top = (e.clientY + 16) + 'px';
  } else tip.style.opacity = 0;
});
document.addEventListener('click', e => {
  const rect = e.target.closest('.tl-svg rect[data-tip]');
  if (!rect || !tlReadout) return;
  if (activeRect) activeRect.classList.remove('tl-sel');
  activeRect = rect;
  rect.classList.add('tl-sel');
  tlReadout.textContent = rect.getAttribute('data-tip');
  tlReadout.classList.add('active');
});
"""


def make_report(person_id, out_dir, display_name=None):
    """读窗口特征表，只取 person_id 这个人的窗口，产生一份 HTML 报告，回传档案路径。"""
    df = pd.read_csv(os.path.join(ROOT, "data", "features", "windows.csv"))
    df = df[df.person == person_id].reset_index(drop=True)
    if df.empty:
        raise SystemExit(f"no windows for person {person_id!r} in windows.csv")
    person = display_name or person_id   # 报告上显示的名字
    labels, both_flags, mode = classify_windows(df)
    df["style"] = labels
    df["both"] = both_flags
    trips = sorted(df.video.unique())
    counts = _style_counts(df)
    pct_all = _pct_map(counts)
    total = len(df)
    both_n = int(df["both"].sum())
    dominant = _dominant_style(counts)
    lead_trips = sum(
        1 for v in trips if _dominant_style(_style_counts(df[df.video == v])) == dominant
    )
    lead_label = (
        "trips matching profile" if dominant == "Expressive and Vigilant"
        else f"trips led by {dominant}"
    )
    trip_minutes = {v: (df[df.video == v].t_end.max()
                        - df[df.video == v].t_start.min()) / 60 for v in trips}
    minutes = sum(trip_minutes.values())
    mirror_total = int((df.mirror_left_rate + df.mirror_right_rate).sum() / 2)
    talk_col = "mar_gated_04" if "mar_gated_04" in df.columns and df["mar_gated_04"].notna().any() else "jaw_active_ratio"
    talk_share = 100 * df[talk_col].mean()
    fatigue_total = (int(df["closure_count"].fillna(0).sum() + df["yawn_count"].fillna(0).sum())
                     if {"closure_count", "yawn_count"} <= set(df.columns) else 0)

    badge = {"demo": '<span class="badge">DEMO GROUPING</span>',
             "demo-labels": '<span class="badge">DEMO LABELS</span>'}.get(mode, "")

    # 三张人物卡（百分比严格加总 100%） ------------------------------------
    personas = []
    for i, s in enumerate(STYLES):
        n = int(counts.get(s, 0))
        pct = pct_all[s]
        is_dom = (s == dominant) or (dominant == "Expressive and Vigilant" and s in ("Expressive", "Vigilant"))
        dom = ' dom' if is_dom else ''
        tag = '<div class="dom-tag">DOMINANT</div>' if is_dom else ''
        personas.append(f"""
      <div class="persona{dom}">{tag}
        <h3><span class="swatch bg-{i}"></span>{s}</h3>
        <p>{PERSONA[s]}</p>
        <div class="share-track"><div class="share-fill bg-{i}"
             style="width:{pct}%"></div></div>
        <div class="pct">{pct}% share ({n} windows)</div>
      </div>""")

    # 每趟的风格堆叠长条（方案 A + 严格 100% + 百分比直接进条 + 手机双层排布） -
    triprows = []
    short_bar = {"Expressive": "Expr", "Vigilant": "Vigil", "Calm and Reserved": "Calm"}
    for i, v in enumerate(trips):
        sub = df[df.video == v]
        tc = _style_counts(sub)
        tp = _pct_map(tc)
        segs = []
        pct_chips = []
        for si, s in enumerate(STYLES):
            n = tc[s]
            pct = tp[s]
            if pct > 0:
                pct_chips.append(f'<span><i class="bg-{si}"></i>{pct}%</span>')
            if n == 0:
                continue
            if pct >= 22:
                label = f'<span class="seg-name">{short_bar[s]}&nbsp;</span>{pct}%'
            elif pct >= 11:
                label = f'{pct}%'
            else:
                label = ''
            segs.append(f'<div class="seg bg-{si}" style="flex-basis:{pct}%" '
                        f'data-tip="Trip {i + 1} · {esc(s)} · {n} windows '
                        f'({pct}%)">{label}</div>')
        triprows.append(
            f'<div class="triprow">'
            f'<div class="trip-head">'
            f'<div class="trip-id"><span class="tl">Trip {i + 1}</span>'
            f'<span class="tm">{trip_minutes[v]:.0f} min</span></div>'
            f'<div class="trip-pcts">{"".join(pct_chips)}</div>'
            f'</div>'
            f'<div class="bar">{"".join(segs)}</div>'
            f'</div>'
        )

    # 佐证数字：按双检测器归属算均值（both 同时计入 Expr 与 Vigil），统一嘴部指标与精度
    def _style_slice(s):
        if s == "Expressive":
            return df[(df["style"] == s) | (df["both"] == True)]
        if s == "Vigilant":
            return df[(df["style"] == s) | (df["both"] == True)]
        return df[df["style"] == s]

    evid = [
        ("Mouth movement",
         {s: float(_style_slice(s)[talk_col].mean() * 100.0) if len(_style_slice(s)) else 0.0 for s in STYLES},
         lambda v: f"{v:.0f}%"),
        ("Mirror checks (per min)",
         {s: float((_style_slice(s).mirror_left_rate + _style_slice(s).mirror_right_rate).mean()) if len(_style_slice(s)) else 0.0 for s in STYLES},
         lambda v: f"{v:.2f}"),
        ("Head turning (degrees)",
         {s: float(_style_slice(s).head_yaw_std.mean()) if len(_style_slice(s)) else 0.0 for s in STYLES},
         lambda v: f"{v:.2f}"),
        ("Upper body movement",
         {s: float(_style_slice(s).body_mean.mean()) if len(_style_slice(s)) else 0.0 for s in STYLES},
         lambda v: f"{v:.3f}"),
    ]
    cells = []
    short = {"Expressive": "Expr", "Vigilant": "Vigil", "Calm and Reserved": "Calm"}
    for title, vals, fmt in evid:
        mx = max(vals.values()) or 1.0
        rows = "".join(
            f'<div class="row"><div class="who">{short[s]}</div>'
            f'<div class="tr"><div class="fl bg-{i}" '
            f'style="width:{100 * vals[s] / mx:.0f}%"></div></div>'
            f'<div class="val">{fmt(vals[s])}</div></div>'
            for i, s in enumerate(STYLES))
        cells.append(f'<div class="cell"><h4>{esc(title)}</h4>{rows}</div>')

    # 值得一看的片段：话最多、扫视最密、最安静的三个窗口 --------------------------
    def moment(row, title, desc):
        v = trips.index(row.video) + 1
        return (f'<div class="moment">'
                f'<div class="t">Trip {v} · {fmt_mmss(row.t_start)}</div>'
                f'<b>{title}</b><p>{desc}</p></div>')

    talky = df.loc[df[talk_col].idxmax()]
    scanny = df.loc[(df.mirror_left_rate + df.mirror_right_rate).idxmax()]
    calm_pool = df[df["style"] == "Calm and Reserved"]
    stilly = (calm_pool if len(calm_pool) else df).loc[
        (calm_pool if len(calm_pool) else df).expr_mean.idxmin()]
    moments = "".join([
        moment(talky, "Most expressive minute",
               f"Mouth activity reached {100 * talky[talk_col]:.0f} "
               f"percent of this minute, the highest across your trips."),
        moment(scanny, "Most watchful minute",
               f"Around {scanny.mirror_left_rate + scanny.mirror_right_rate:.0f} "
               f"mirror checks in a single minute, looking left and right."),
        moment(stilly, "Calmest minute",
               "Your quietest minute behind the wheel, with the least "
               "facial movement recorded.")])

    # 图表组件 -------------------------------------------------------------
    timelines = timeline_svg(df, trips, trip_minutes)
    consistency = consistency_html(df, trips, talk_col)
    excerpt, excerpt_trip = excerpt_svg(df, trips)

    both_note = (
        f" Out of {total} one minute windows analysed, {both_n} showed both "
        f"styles at once and are counted under both."
        if both_n > 0 else
        f" Shares are calculated across all {total} one minute windows analysed."
    )

    mode_note = {
        "demo": "Style labels on this page come from a placeholder grouping "
                "model and will be replaced by the trained classifier, the "
                "layout and every chart are final.",
        "demo-labels": "Style labels on this page come from a classifier "
                       "trained on placeholder labels, so the style shares "
                       "are not yet meaningful.",
        "trained": "Styles assigned by the trained v1.1 dual binary detectors, "
                   "evaluated under leave one person out validation.",
    }[mode]

    html_doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Driver Behaviour Profile</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700&family=Nunito:ital,wght@0,900;1,900&display=swap">
<style>{CSS}</style></head><body>
<div id="tip"></div>
<div class="page">

<header class="top">
  <span class="wordmark">ni<i>lai</i></span>
  <span>Driving Style Report</span>
</header>

<section class="hero">
  <p class="eyebrow">USER {esc(str(person).lower())} &nbsp;·&nbsp; generated
  {datetime.date.today().isoformat()}</p>
  <h1>Mostly <em>{dominant.lower()}</em> behind the wheel.</h1>
  <p class="sub">Based on {len(trips)} {"trip" if len(trips) == 1 else "trips"}
  totalling {minutes:.0f} minutes of driving, your primary driving style is
  {dominant}.</p>
  <div class="tiles">
    <div class="tile"><div class="v">{lead_trips} / {len(trips)}</div>
      <div class="k">{esc(lead_label)}</div></div>
    <div class="tile"><div class="v">~{mirror_total}</div>
      <div class="k">mirror checks detected</div></div>
    <div class="tile"><div class="v">{talk_share:.0f}%</div>
      <div class="k">time with mouth movement</div></div>
    <div class="tile"><div class="v">{fatigue_total}</div>
      <div class="k">fatigue {"sign" if fatigue_total == 1 else "signs"} detected</div></div>
  </div>
</section>

<section>
  <h2>Your driving style breakdown {badge}</h2>
  <p class="lead">Each minute of your drive is checked for Expressive and
  Vigilant activity, defaulting to Calm and Reserved when neither stands
  out.{both_note}</p>
  <div class="card-row">{"".join(personas)}</div>
</section>

<section>
  <h2>Style across each trip {badge}</h2>
  <p class="lead">Compare how your driving style played out on each trip.
  Similar colour mixes across trips show a consistent personal habit rather
  than a one off mood.</p>
  <div class="tripbars">{"".join(triprows)}</div>
</section>

<section>
  <h2>Minute by minute timeline {badge}</h2>
  <p class="lead">Each block represents one minute of driving, arranged in
  two staggered rows every 30 seconds so overlapping minutes stay easy to
  read. Split orange and white blocks show both styles together, and red
  outlines mark detected eye closures or yawns. Tap or hover any block for
  details.</p>
  <div class="tl-legend">
    <span><i class="swatch bg-0"></i>Expressive</span>
    <span><i class="swatch bg-1"></i>Vigilant</span>
    <span><i class="swatch bg-2"></i>Calm and Reserved</span>
    <span><i class="swatch swatch-both"></i>Both styles</span>
    <span><i class="swatch-fat"></i>Fatigue signs ({fatigue_total} {"event" if fatigue_total == 1 else "events"})</span>
  </div>
  {timelines}
</section>

<section>
  <h2>How consistent you are across trips</h2>
  <p class="lead">See whether your everyday movements stay similar from trip
  to trip. Each bar runs from your lowest trip to your highest, with the
  white dot marking your average.</p>
  {consistency}
</section>

<section>
  <h2>What drives each style {badge}</h2>
  <p class="lead">Average measurements for each style across your trips,
  showing why the system labelled each minute the way it did.</p>
  <div class="evi">{"".join(cells)}</div>
</section>

<section>
  <h2>Standout moments {badge}</h2>
  <p class="lead">The single most expressive, watchful and calmest minutes
  recorded across your trips.</p>
  <div class="moments">{moments}</div>
</section>

<section>
  <h2>Sample sensor readings</h2>
  <p class="lead">A five minute look inside Trip {excerpt_trip}. Spikes in
  head turn show mirror glances, rises in mouth movement show talking or
  singing, and the coloured blocks below show the matched style.</p>
  {excerpt}
</section>

<div class="note"><b>Important note</b> This report describes your everyday
in cabin driving style for self reflection. Red timeline outlines highlight
possible tiredness signs after the trip and are not live drowsiness alerts.
It is not a safety score, a driving skill grade or an emotion test, and
audio is never recorded.</div>

<p class="foot">This report generated by the FYP system of Jason Lai Kwang Xi.</p>

</div>
<script>{JS}</script>
</body></html>"""

    os.makedirs(out_dir, exist_ok=True)
    safe = person_id.lower().replace(" ", "_")
    out = os.path.join(out_dir,
                       f"report_{safe}_{datetime.date.today().isoformat()}.html")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(html_doc)
    print(f"wrote {out}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--person", default="all",
                        help="participant code such as P02, or 'all' for one report each")
    parser.add_argument("--name", default=None,
                        help="name shown on the report, defaults to the participant code")
    parser.add_argument("--out", default=os.path.join(ROOT, "reports"))
    args = parser.parse_args()
    if args.person == "all":
        people = sorted(pd.read_csv(os.path.join(ROOT, "data", "features",
                                                 "windows.csv")).person.unique())
        for p in people:
            make_report(p, args.out)
    else:
        make_report(args.person, args.out, args.name)


if __name__ == "__main__":
    main()
