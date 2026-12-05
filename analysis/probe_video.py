"""P0 可行性检验第 1 步。读出 Test_data.mp4 的规格，并抽出几张样本帧。

用法
    python analysis/probe_video.py
"""

import os

import cv2

VIDEO = os.path.join(os.path.dirname(__file__), "..", "video", "Test_data.mp4")
OUT_DIR = os.path.join(os.path.dirname(__file__), "frames")

os.makedirs(OUT_DIR, exist_ok=True)

capture = cv2.VideoCapture(VIDEO)
if not capture.isOpened():
    raise SystemExit("could not open video")

fps = capture.get(cv2.CAP_PROP_FPS)
frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
duration = frame_count / fps if fps else 0

print(f"resolution  {width} x {height}")
print(f"fps         {fps:.2f}")
print(f"frames      {frame_count}")
print(f"duration    {duration:.1f} s  ({duration/60:.1f} min)")

# 整支影片均匀抽 8 张，另外在开头附近多抽一张，用来确认有没有基线段
positions = [5.0] + [duration * p for p in (0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.98)]
for seconds in positions:
    capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    ok, frame = capture.read()
    if not ok:
        print(f"read failed at {seconds:.0f}s")
        continue
    # 缩小一点，方便快速翻看
    scale = 960 / width
    small = cv2.resize(frame, (960, int(height * scale)))
    path = os.path.join(OUT_DIR, f"frame_{int(seconds):05d}s.jpg")
    cv2.imwrite(path, small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"saved {path}")

capture.release()
