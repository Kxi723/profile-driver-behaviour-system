"""一键跑 Layer 2 到报告：features → (demo_labels) → labels join → classify → report。

    python -m src.pipeline --demo        用 DEMO 伪标注跑通，看最终产出长什麽样
    python -m src.pipeline               用 data/labels/annotations.csv 的人工标注

不包含 extract 与 clips cut/blind。那两步很慢（要读 20 GB 影片），而且已经跑过，
新影片进来时再单独跑。
"""

import argparse
import os
import subprocess
import sys

from . import cues

ROOT = cues.ROOT
DEMO_ANNOT = os.path.join("data", "labels", "annotations_DEMO.csv")


def run(*args):
    """用同一个 Python 执行一个模组，失败就整个停下来。"""
    print(f"\n=== python -m {' '.join(args)}")
    subprocess.run([sys.executable, "-m", *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true",
                        help="use generated DEMO pseudo labels instead of human labels")
    parser.add_argument("--v11", action="store_true",
                        help="use v1.1 dual binary protocol and dedicated features")
    parser.add_argument("--person", default="all",
                        help="participant code for the report, or 'all'")
    parser.add_argument("--no-lstm", action="store_true")
    args = parser.parse_args()

    run("src.features")
    if args.demo:
        run("src.demo_labels")
        run("src.labels", "join", "--annotations", DEMO_ANNOT)
        run("src.classify", *(["--no-lstm"] if args.no_lstm else []))
    elif args.v11:
        run("src.labels", "audit", "--v11")
        run("src.labels", "join", "--v11")
        run("src.classify", "--v11", *(["--no-lstm"] if args.no_lstm else []))
    else:
        run("src.labels", "audit")
        run("src.labels", "join")
        run("src.classify", *(["--no-lstm"] if args.no_lstm else []))
    run("src.report", "--person", args.person)


if __name__ == "__main__":
    main()
