"""P3 的第 4 到第 8 步。稽核标注、算标注者一致性、把 label 贴到窗口特征表上。

支援 v1.0（三选一）与 v1.1（前/後半分钟双是非题）：
    python -m src.labels audit [--v11] [--unblind]
    python -m src.labels kappa <a> <b> [--v11]
    python -m src.labels join [--v11]
    python -m src.labels join --annotations data/labels/annotations_DEMO.csv
"""

import argparse
import os

import numpy as np
import pandas as pd

from . import cues

ROOT = cues.ROOT
MAP_PATH = os.path.join(ROOT, "data", "labels", "blind_map_DO_NOT_OPEN.csv")
ANNOT_PATH = os.path.join(ROOT, "data", "labels", "annotations.csv")
ANNOT_V11_PATH = os.path.join(ROOT, "data", "labels", "annotations_v11.csv")
WINDOWS_PATH = os.path.join(ROOT, "data", "features", "windows.csv")
OUT_PATH = os.path.join(ROOT, "data", "features", "labeled_windows.csv")
OUT_V11_PATH = os.path.join(ROOT, "data", "features", "labeled_windows_v11.csv")

VALID = ["Expressive", "Vigilant", "Calm"]     # v1.0 三个正式类别
ESCAPE = ["Mixed", "Unratable"]                # v1.0 两个逃生口
FULL_NAME = {"Expressive": "Expressive", "Vigilant": "Vigilant",
             "Calm": "Calm and Reserved"}
VALID_HALF_CODES = {"0", "1", "2", "12"}


def is_v11_file(path):
    with open(path, encoding="utf-8", errors="ignore") as fh:
        head = fh.readline().strip().lower().split(",")
    return "ratable" in head and "expressive" in head and "vigilant" in head


# --------------------------------------------------------------------------
# v1.0 逻辑（原封不动保留，供论文对照）
# --------------------------------------------------------------------------

def load_annotations(path=ANNOT_PATH):
    df = pd.read_csv(path, dtype={"clip_id": str})
    df["label"] = df["label"].fillna("").astype(str).str.strip()
    canon = {v.lower(): v for v in VALID + ESCAPE}
    df["label"] = df["label"].map(lambda s: canon.get(s.lower(), s))
    return df


def audit_v10(ann_path=ANNOT_PATH):
    """检查 v1.0 标注有没有漏填、填错值，以及 label 与三个维度分数互相矛盾的情况。"""
    ann = load_annotations(ann_path)
    mapping = pd.read_csv(MAP_PATH)
    merged = ann.merge(mapping, on="clip_id", how="left")

    total = len(ann)
    labelled = ann["label"] != ""
    print(f"clips total {total}, labelled {labelled.sum()}, "
          f"remaining {(~labelled).sum()}")

    bad = ann.loc[labelled & ~ann["label"].isin(VALID + ESCAPE), "clip_id"]
    if len(bad):
        print(f"\nINVALID label values on: {', '.join(bad)}")
        print(f"allowed: {VALID + ESCAPE}")

    if labelled.sum() == 0:
        return

    sub = merged[merged["label"].isin(VALID)].copy()
    for col in ("social", "scanning", "stillness"):
        sub[col] = pd.to_numeric(sub[col], errors="coerce")

    conflicts = pd.concat([
        sub[(sub.label == "Expressive") & (sub.social <= 2)],
        sub[(sub.label == "Vigilant") & (sub.scanning <= 2)],
        sub[(sub.label == "Calm") & ((sub.social >= 4) | (sub.scanning >= 4))],
    ])
    print(f"\nrule conflicts to re-watch: {len(conflicts)}")
    for _, r in conflicts.iterrows():
        print(f"  {r.clip_id}  {r.label:10s} social {r.social} "
              f"scanning {r.scanning} stillness {r.stillness}")

    print("\nlabel distribution:")
    print(merged.loc[labelled, "label"].value_counts().to_string())
    print("\nper video (unblinded, for the researcher only):")
    print(merged.loc[labelled].groupby("video")["label"]
          .value_counts().unstack(fill_value=0).to_string())


def kappa_v10(path_a, path_b):
    from sklearn.metrics import cohen_kappa_score
    a = load_annotations(path_a)
    b = load_annotations(path_b)
    m = a.merge(b, on="clip_id", suffixes=("_a", "_b"))
    m = m[(m.label_a != "") & (m.label_b != "")]
    if len(m) < 2:
        raise SystemExit("fewer than two commonly labelled clips")
    agree = (m.label_a == m.label_b).mean()
    k = cohen_kappa_score(m.label_a, m.label_b)
    print(f"clips compared {len(m)}")
    print(f"raw agreement  {100*agree:.1f} %")
    print(f"Cohen's kappa  {k:.3f}   "
          f"({'substantial' if k > 0.6 else 'moderate' if k > 0.4 else 'REVISIT RUBRIC'})")
    disagreements = m[m.label_a != m.label_b]
    if len(disagreements):
        print("\ndisagreements:")
        for _, r in disagreements.iterrows():
            print(f"  {r.clip_id}: {r.label_a} vs {r.label_b}")


def join_v10(ann_path=ANNOT_PATH):
    """把 v1.0 片段的 label 贴到 60 秒窗口上，写出可以直接拿去训练的表。"""
    ann = load_annotations(ann_path)
    mapping = pd.read_csv(MAP_PATH)
    clips = ann.merge(mapping, on="clip_id", how="inner")
    windows = pd.read_csv(WINDOWS_PATH)

    labels = []
    for _, w in windows.iterrows():
        over = clips[(clips.video == w.video)
                     & (clips.start_s < w.t_end) & (clips.end_s > w.t_start)]
        found = set(over["label"])
        if len(found) == 1 and next(iter(found)) in VALID:
            labels.append(FULL_NAME[next(iter(found))])
        else:
            labels.append("")

    windows["label"] = labels
    kept = windows[windows.label != ""].copy()
    kept["label_source"] = "demo" if "DEMO" in os.path.basename(ann_path) else "human"
    kept.to_csv(OUT_PATH, index=False)
    print(f"windows total {len(windows)}, labelled kept {len(kept)}, "
          f"dropped {len(windows) - len(kept)}")
    if len(kept):
        print("\nlabelled window distribution:")
        print(kept.groupby(["video", "label"]).size().unstack(fill_value=0)
              .to_string())
        print(f"\nwrote {OUT_PATH}")


# --------------------------------------------------------------------------
# v1.1 逻辑（前/後半分钟双是非题：is_expressive + is_vigilant）
# --------------------------------------------------------------------------

def norm_half_code(val):
    if pd.isna(val):
        return ""
    s = str(val).strip()
    if s.endswith(".0"):
        s = s[:-2]
    if s == "21":
        s = "12"
    return s


def load_annotations_v11(path=ANNOT_V11_PATH):
    df = pd.read_csv(path, dtype=str)
    for col in ("clip_id", "pilot", "ratable", "expressive", "vigilant",
                "confidence", "context", "note"):
        if col not in df.columns:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str).str.strip()
    df["pilot"] = df["pilot"].str.upper()
    df["ratable"] = df["ratable"].str.upper()
    df["expressive"] = df["expressive"].map(norm_half_code)
    df["vigilant"] = df["vigilant"].map(norm_half_code)
    return df


def half_flag(code, half):
    return int(str(half) in code)


def audit_v11(ann_path=ANNOT_V11_PATH, unblind=False):
    """检查 v1.1 标注格式与分布。未全部标完前默认不印逐支影片名称，保护盲标。"""
    ann = load_annotations_v11(ann_path)
    total = len(ann)
    done = ann["ratable"] != ""
    pilots = ann["pilot"] == "Y"
    print(f"[v1.1] clips total {total}, labelled {done.sum()}, "
          f"remaining {(~done).sum()}")
    if pilots.any():
        print(f"       pilot (Y) {pilots.sum()}, labelled {(pilots & done).sum()}, "
              f"remaining {(pilots & ~done).sum()}")

    bad_rat = ann.loc[done & ~ann["ratable"].isin(["Y", "N"]), "clip_id"]
    if len(bad_rat):
        print(f"\nINVALID ratable values (allowed Y/N): {', '.join(bad_rat)}")

    rat_y = ann[ann["ratable"] == "Y"]
    bad_e = rat_y.loc[~rat_y["expressive"].isin(VALID_HALF_CODES), "clip_id"]
    bad_v = rat_y.loc[~rat_y["vigilant"].isin(VALID_HALF_CODES), "clip_id"]
    if len(bad_e):
        print(f"\nINVALID expressive codes (allowed 0/1/2/12): {', '.join(bad_e)}")
    if len(bad_v):
        print(f"\nINVALID vigilant codes (allowed 0/1/2/12): {', '.join(bad_v)}")

    if len(rat_y) == 0:
        return

    print(f"\nratable Y: {len(rat_y)}, unratable N: {(ann['ratable'] == 'N').sum()}")
    halves = []
    for _, r in rat_y.iterrows():
        for h in (1, 2):
            e = half_flag(r.expressive, h)
            v = half_flag(r.vigilant, h)
            if e and v:
                cat = "Both (E+V)"
            elif e:
                cat = "Expressive only"
            elif v:
                cat = "Vigilant only"
            else:
                cat = "Calm (neither)"
            halves.append({"e": e, "v": v, "cat": cat})
    hdf = pd.DataFrame(halves)
    print(f"\nhalf-minute units ({len(hdf)} halves from {len(rat_y)} clips):")
    print(f"  is_expressive = 1 : {hdf.e.sum()} / {len(hdf)} ({100*hdf.e.mean():.1f}%)")
    print(f"  is_vigilant   = 1 : {hdf.v.sum()} / {len(hdf)} ({100*hdf.v.mean():.1f}%)")
    print("\n4-way half combination:")
    print(hdf["cat"].value_counts().to_string())

    ctx = rat_y["context"].str.split().explode()
    ctx = ctx[ctx.notna() & (ctx != "")]
    if len(ctx):
        print("\ncontext tags:")
        print(ctx.value_counts().to_string())

    if unblind or (~done).sum() == 0:
        mapping = pd.read_csv(MAP_PATH)
        merged = rat_y.merge(mapping, on="clip_id", how="left")
        print("\nunblinded video counts:")
        print(merged["video"].value_counts().to_string())
    else:
        print("\n(per-video breakdown hidden while unlabelled clips remain; "
              "pass --unblind to force)")


def kappa_v11(path_a, path_b):
    """对 v1.1 的两个是非题分别按前後半段算 Cohen's kappa（intra/inter-rater）。"""
    from sklearn.metrics import cohen_kappa_score
    a = load_annotations_v11(path_a)
    b = load_annotations_v11(path_b)
    m = a.merge(b, on="clip_id", suffixes=("_a", "_b"))
    m = m[(m.ratable_a == "Y") & (m.ratable_b == "Y")]
    if len(m) < 2:
        raise SystemExit("fewer than two commonly ratable clips")

    for name, col in (("Expressive", "expressive"), ("Vigilant", "vigilant")):
        ya, yb = [], []
        for _, r in m.iterrows():
            for h in (1, 2):
                ya.append(half_flag(r[f"{col}_a"], h))
                yb.append(half_flag(r[f"{col}_b"], h))
        ya, yb = np.array(ya), np.array(yb)
        agree = (ya == yb).mean()
        k = cohen_kappa_score(ya, yb)
        grade = "substantial" if k > 0.6 else "moderate" if k > 0.4 else "REVISIT RUBRIC"
        print(f"{name:10s} ({len(ya)} halves): agreement {100*agree:.1f}%  "
              f"kappa {k:.3f} ({grade})")


def join_v11(ann_path=ANNOT_V11_PATH, out_path=OUT_V11_PATH, unblind=False):
    """把 v1.1 前/後半分钟的双是非标签贴回 60 秒窗口，输出 labeled_windows_v11.csv。"""
    ann = load_annotations_v11(ann_path)
    mapping = pd.read_csv(MAP_PATH)
    clips = ann[ann["ratable"].isin(["Y", "N"])].merge(mapping, on="clip_id", how="inner")
    windows = pd.read_csv(WINDOWS_PATH)

    kept_rows = []
    for _, w in windows.iterrows():
        # 若与已标为无法评（N）的片段重叠超过 15 秒则丢弃
        unrat = clips[(clips.video == w.video) & (clips.ratable == "N")
                      & (clips.start_s < w.t_end) & (clips.end_s > w.t_start)]
        bad_overlap = sum(max(0.0, min(w.t_end, c.end_s) - max(w.t_start, c.start_s))
                          for _, c in unrat.iterrows())
        if bad_overlap > 15.0:
            continue

        # 以窗口中心点落在哪个已标（ratable=Y）片段的前半（<60s）或後半（>=60s）为准
        mid_w = 0.5 * (w.t_start + w.t_end)
        rat = clips[(clips.video == w.video) & (clips.ratable == "Y")
                    & (clips.start_s <= mid_w) & (mid_w < clips.end_s)]
        if len(rat) != 1:
            continue
        cl = rat.iloc[0]
        half = 1 if (mid_w - cl.start_s) < 60.0 else 2
        is_e = half_flag(cl.expressive, half)
        is_v = half_flag(cl.vigilant, half)
        if is_e and is_v:
            label_3 = "Both"
        elif is_e:
            label_3 = "Expressive"
        elif is_v:
            label_3 = "Vigilant"
        else:
            label_3 = "Calm and Reserved"

        row = w.to_dict()
        row["is_expressive"] = is_e
        row["is_vigilant"] = is_v
        row["label"] = label_3
        row["context"] = cl.context
        row["label_source"] = "human_v11"
        kept_rows.append(row)

    kept = pd.DataFrame(kept_rows)
    kept.to_csv(out_path, index=False)
    print(f"[v1.1] windows total {len(windows)}, labelled kept {len(kept)}, "
          f"unlabelled/dropped {len(windows) - len(kept)}")
    if len(kept):
        print(f"       participants covered: {kept.person.nunique()}")
        print(f"       is_expressive = 1   : {kept.is_expressive.sum()} / {len(kept)} "
              f"({100*kept.is_expressive.mean():.1f}%)")
        print(f"       is_vigilant   = 1   : {kept.is_vigilant.sum()} / {len(kept)} "
              f"({100*kept.is_vigilant.mean():.1f}%)")
        print("\n4-way window distribution:")
        print(kept["label"].value_counts().to_string())
        if unblind:
            print("\nper-person window distribution:")
            print(kept.groupby(["person", "label"]).size().unstack(fill_value=0)
                  .to_string())
        print(f"\nwrote {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["audit", "kappa", "join"])
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--annotations", default=None,
                        help="annotation csv to audit or join")
    parser.add_argument("--v11", action="store_true",
                        help="use v1.1 dual binary protocol (annotations_v11.csv)")
    parser.add_argument("--unblind", action="store_true",
                        help="show per-video/person breakdown even before all clips are done")
    args = parser.parse_args()

    ann_path = args.annotations or (ANNOT_V11_PATH if args.v11 else ANNOT_PATH)
    use_v11 = args.v11 or (os.path.exists(ann_path) and is_v11_file(ann_path))

    if args.command == "audit":
        if use_v11:
            audit_v11(ann_path, unblind=args.unblind)
        else:
            audit_v10(ann_path)
    elif args.command == "join":
        if use_v11:
            join_v11(ann_path, unblind=args.unblind)
        else:
            join_v10(ann_path)
    else:
        if len(args.paths) != 2:
            raise SystemExit("kappa needs two annotation csv paths")
        if use_v11 or is_v11_file(args.paths[0]):
            kappa_v11(args.paths[0], args.paths[1])
        else:
            kappa_v10(args.paths[0], args.paths[1])


if __name__ == "__main__":
    main()
