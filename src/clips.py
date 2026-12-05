"""P3 的第 1 与第 2 步。把每支影片切成约 120 秒的片段（stream copy、
音轨丢掉），再打乱改名成盲标用的档案。

    python -m src.clips cut      # ffmpeg 切片，每支影片可中断续跑
    python -m src.clips blind    # 打乱、改名、写出对照表与标注模板

新影片进来时照样先 cut 再 blind。对照表已经存在时，blind 会进入追加模式：
旧片段与已填的答案完全不动，只把新切出来的片段打乱、配上没用过的 id，
接在对照表与 annotations.csv 後面。

cut  -> data/interim/clips_raw/<stem>_%04d.mp4
        data/interim/clips_raw/<stem>_index.csv   每个片段的真实起讫秒数
blind-> data/labels/clips_blind/<id>.mp4          档案是「搬移」不是复制
        data/labels/blind_map_DO_NOT_OPEN.csv     id 对回影片与时间，标注期间别打开
        data/labels/annotations.csv               标注模板，一个 id 一行

stream copy 只能在 keyframe 上切，所以片段长度是「大约」120 秒。
真正的边界以 index CSV 为准，之後把 label 贴回窗口时用的就是它。
"""

import argparse
import csv
import glob
import os
import random
import subprocess
import sys

from . import cues

ROOT = cues.ROOT
RAW_DIR = os.path.join(ROOT, "data", "interim", "clips_raw")
BLIND_DIR = os.path.join(ROOT, "data", "labels", "clips_blind")
MAP_PATH = os.path.join(ROOT, "data", "labels", "blind_map_DO_NOT_OPEN.csv")
TEMPLATE_PATH = os.path.join(ROOT, "data", "labels", "annotations.csv")
SEGMENT_S = 120   # 片段长度，刚好容得下三个完整的 60 秒窗口
SEED = 42         # 固定乱数种子，重跑结果一致


def videos():
    return sorted(glob.glob(os.path.join(ROOT, "video", "*.mp4")))


def cut():
    os.makedirs(RAW_DIR, exist_ok=True)
    for video in videos():
        stem = os.path.splitext(os.path.basename(video))[0]
        index_path = os.path.join(RAW_DIR, f"{stem}_index.csv")
        # 有 index 档就代表这支已经切完了
        if os.path.exists(index_path):
            print(f"{stem}: already cut, skipping")
            continue
        pattern = os.path.join(RAW_DIR, f"{stem}_%04d.mp4")
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", video,
               "-an", "-c:v", "copy", "-map", "0:v:0", "-f", "segment",
               "-segment_time", str(SEGMENT_S), "-reset_timestamps", "1",
               "-segment_list", index_path + ".tmp",
               "-segment_list_type", "csv", pattern]
        print(f"{stem}: cutting ...")
        subprocess.run(cmd, check=True)
        os.replace(index_path + ".tmp", index_path)
        with open(index_path, newline="") as fh:
            n = sum(1 for _ in csv.reader(fh))
        print(f"{stem}: {n} clips")


def blind():
    """打乱顺序、改成无意义的 id，让标注者看不出片段来自哪支影片、哪个时段。

    第一次执行建立对照表与标注模板；之後再执行是追加模式，
    已经盲化过的片段（原始档已被搬走）一律不动。
    """
    os.makedirs(BLIND_DIR, exist_ok=True)
    appending = os.path.exists(MAP_PATH)

    # 已经在对照表里的 id，追加时要避开
    ids = set()
    if appending:
        with open(MAP_PATH, newline="") as fh:
            ids = {row["clip_id"] for row in csv.DictReader(fh)}

    # 只收原始片段档还在 clips_raw 的，盲化过的早已被搬走，所以不会重复
    entries = []
    for index_path in sorted(glob.glob(os.path.join(RAW_DIR, "*_index.csv"))):
        stem = os.path.basename(index_path).replace("_index.csv", "")
        with open(index_path, newline="") as fh:
            for row in csv.reader(fh):
                if len(row) >= 3 and os.path.exists(os.path.join(RAW_DIR, row[0])):
                    entries.append({"video": stem, "file": row[0],
                                    "start_s": float(row[1]),
                                    "end_s": float(row[2])})
    if not entries:
        raise SystemExit("no new clips to blind (run cut first)" if appending
                         else "no clip indexes found, run cut first")

    # 打乱顺序：照时间顺序看会产生 anchoring bias，前一段标 Calm
    # 会让人倾向把下一段也标 Calm。追加时种子加上已有数量，避免与第一批同序
    rng = random.Random(SEED + len(ids))
    rng.shuffle(entries)
    for e in entries:
        while True:
            blind_id = "c" + "".join(rng.choice("0123456789abcdef")
                                     for _ in range(6))
            if blind_id not in ids:
                ids.add(blind_id)
                e["id"] = blind_id
                break

    # 搬移而不是复制，避免几十 GB 的片段在硬碟上存两份
    for e in entries:
        src = os.path.join(RAW_DIR, e["file"])
        dst = os.path.join(BLIND_DIR, e["id"] + ".mp4")
        os.replace(src, dst)

    # 追加模式用 "a"，旧的对照与已填的答案原封不动
    mode = "a" if appending else "w"
    with open(MAP_PATH, mode, newline="") as fh:
        writer = csv.writer(fh)
        if not appending:
            writer.writerow(["clip_id", "video", "start_s", "end_s"])
        for e in entries:
            writer.writerow([e["id"], e["video"],
                             round(e["start_s"], 3), round(e["end_s"], 3)])

    with open(TEMPLATE_PATH, mode, newline="") as fh:
        writer = csv.writer(fh)
        if not appending:
            writer.writerow(["clip_id", "label", "social", "scanning",
                             "stillness", "confidence", "note"])
        for e in sorted(entries, key=lambda x: x["id"]):
            writer.writerow([e["id"], "", "", "", "", "", ""])

    print(f"{'appended' if appending else 'blinded'} {len(entries)} clips -> {BLIND_DIR}")
    print(f"map (do not open while annotating) -> {MAP_PATH}")
    print(f"template -> {TEMPLATE_PATH}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["cut", "blind"])
    args = parser.parse_args()
    cut() if args.command == "cut" else blind()


if __name__ == "__main__":
    main()
