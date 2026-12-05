"""把手机上传的录影统一成 pipeline 吃的格式，以及研究者端从 R2 拉档。

    python -m src.ingest pull [--store r2]     下载还没拉过的录影，统一格式後放进 video/
    python -m src.ingest normalize <档案> [...]  只做格式统一，输出到 video/

为什麽一定要统一格式：extract.py 用「帧序号 ÷ fps」推算时间，而 MediaRecorder
录出来的档案多半是变动帧率，直接跑时间会算错。统一成固定 30 fps、H.264、
无音轨、旋转已套用的 mp4 之後，pipeline 才能照常处理。

normalize() 与 verify() 也给 src/cloud_job.py 用，云端与本机走同一段程式。
"""

import argparse
import json
import os
import re
import subprocess

from . import cues
from .store import open_store

ROOT = cues.ROOT
KEY_RE = re.compile(r"^(beta|trips)/([A-Za-z0-9_-]{1,32})/(\d{8}-\d{6})_trip(\d+)\.(webm|mp4)$")
TARGET_FPS = 30


def parse_key(key):
    """beta/P04/20261109-110537_trip1.mp4 -> (person, stem)。
    trips/u_abc123/20261130-160000_trip4.webm -> (person, stem)。

    stem 就是 pipeline 里这支影片的名字，沿用既有档案的命名
    <prefix>_<P>_<YYYYMMDD-HHMMSS>_trip<N>。
    """
    m = KEY_RE.match(key)
    if not m:
        raise ValueError(f"not a recording key: {key!r}")
    prefix, person, stamp, trip, _ = m.groups()
    return person, f"{prefix}_{person}_{stamp}_trip{trip}"


def normalize(src, dst, preset="medium"):
    """转成固定 30 fps、H.264、yuv420p、无音轨的 mp4。ffmpeg 会自动套用 rotation。"""
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", src,
           "-an", "-vf", f"fps={TARGET_FPS}", "-c:v", "libx264",
           "-preset", preset, "-crf", "18", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", dst]
    subprocess.run(cmd, check=True)


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json",
         "-show_streams", "-show_format", path],
        check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def verify(path, expected_duration=None):
    """检查统一後的档案，回传警告清单（空清单代表全部通过）。"""
    info = probe(path)
    video = [s for s in info["streams"] if s["codec_type"] == "video"]
    audio = [s for s in info["streams"] if s["codec_type"] == "audio"]
    warnings = []
    if audio:
        warnings.append("audio track present")
    if not video:
        return warnings + ["no video stream"]
    v = video[0]
    rate = f"{TARGET_FPS}/1"
    if v.get("r_frame_rate") != rate or v.get("avg_frame_rate") != rate:
        warnings.append(f"frame rate {v.get('r_frame_rate')} / "
                        f"{v.get('avg_frame_rate')}, expected {rate}")
    w, h = int(v["width"]), int(v["height"])
    if h <= w:
        warnings.append(f"not portrait ({w}x{h})")
    if min(w, h) < 720:
        warnings.append(f"resolution below 720p ({w}x{h})")
    duration = float(info["format"]["duration"])
    if expected_duration and abs(duration - float(expected_duration)) > 2.0:
        warnings.append(f"duration {duration:.1f}s differs from metadata "
                        f"{float(expected_duration):.1f}s")
    return warnings


def pull(store_spec):
    """下载 R2 上还没处理过的录影，统一格式，登记到 participants.csv。"""
    store = open_store(store_spec)
    raw_dir = os.path.join(ROOT, "video", "raw")
    participants = os.path.join(ROOT, "data", "participants.csv")
    known = set()
    if os.path.exists(participants):
        with open(participants, encoding="utf-8") as fh:
            known = {line.split(",")[0].strip() for line in fh.readlines()[1:]}

    for key in store.list("beta/"):
        if not KEY_RE.match(key):
            continue
        person, stem = parse_key(key)
        dst = os.path.join(ROOT, "video", f"{stem}.mp4")
        if os.path.exists(dst):
            continue
        raw = os.path.join(raw_dir, key.replace("/", "_"))
        print(f"{key}: downloading ...")
        store.get(key, raw)
        meta = json.loads(store.get_text(re.sub(r"\.(webm|mp4)$", ".json", key)) or "{}")
        normalize(raw, dst)
        for w in verify(dst, meta.get("duration_s")):
            print(f"  !! {w}")
        if stem not in known:
            new_file = not os.path.exists(participants)
            with open(participants, "a", encoding="utf-8", newline="") as fh:
                if new_file:
                    fh.write("video,person\n")
                fh.write(f"{stem},{person}\n")
        base = meta.get("baseline_end_s")
        print(f"  -> {dst}  (person {person}, baseline segment "
              f"{base if base is not None else 'unknown'} s)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["pull", "normalize"])
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--store", default=None,
                        help="'r2' or 'local:<folder>', default from FYP_STORE")
    args = parser.parse_args()
    if args.command == "pull":
        pull(args.store)
    else:
        for src in args.paths:
            stem = os.path.splitext(os.path.basename(src))[0]
            dst = os.path.join(ROOT, "video", f"{stem}.mp4")
            if os.path.abspath(dst) == os.path.abspath(src):
                dst = os.path.join(ROOT, "video", f"{stem}_cfr.mp4")
            normalize(src, dst)
            for w in verify(dst):
                print(f"!! {w}")
            print(f"-> {dst}")


if __name__ == "__main__":
    main()
