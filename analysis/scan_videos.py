"""P0 可行性检验第 3 步。对 test_data_2 到 5 做整支影片的脸部扫描。

每 10 帧取一次（约 6 Hz）扫完整支，只跑脸部通道，确保 2 到 4 秒的
刻意事件（唱歌、急速摇头）不会掉在抽样的空隙里。pose 则每 100 帧抽查一次。

每支影片输出到 analysis/scan/<name>/
    series.csv        每个取样点的 ear、mar、yaw、pitch、roll、jawOpen
    timeline.png      整支影片的 EAR / MAR+jawOpen / yaw 曲线
    sample_*.jpg      分散在前中後的三张画面，用来确认取景
    events.txt        摇头与嘴部活动的滚动窗口候选事件，附时间码
    event_*.jpg       每个候选事件尖峰那一刻的画面
"""

import csv
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACE_MODEL = os.path.join("C:\\Code\\fyp-sem1", "face_landmarker.task")
POSE_MODEL = os.path.join("C:\\Code\\fyp-sem1", "pose_landmarker_lite.task")
VIDEOS = ["test_data_2.mp4", "test_data_3.mp4",
          "test_data_4.mp4", "test_data_5.mp4"]

FRAME_STEP = 10          # 每 10 帧取一次，60 fps 约等於 6 Hz
POSE_STEP = 100          # pose 只抽查，每 100 帧一次
ROLL_WIN_S = 3.0         # 事件侦测的滚动窗口长度，单位秒

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_CORNERS = (61, 291)
MOUTH_VERTICAL = [(37, 84), (0, 17), (267, 314)]
PNP_LANDMARKS = [1, 199, 33, 263, 61, 291]
MODEL_POINTS = np.array([
    [0.0, 0.0, 0.0], [0.0, -63.6, -12.5], [-43.3, 32.7, -26.0],
    [43.3, 32.7, -26.0], [-28.9, -28.9, -24.1], [28.9, -28.9, -24.1],
], dtype=np.float64)


def to_pixels(landmarks, width, height):
    return np.array([[lm.x * width, lm.y * height] for lm in landmarks])


def ear_of(points, idx):
    p1, p2, p3, p4, p5, p6 = points[idx]
    return (np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / \
        (2.0 * np.linalg.norm(p1 - p4))


def mar_of(points):
    horizontal = np.linalg.norm(points[MOUTH_CORNERS[0]] - points[MOUTH_CORNERS[1]])
    vertical = np.mean([np.linalg.norm(points[a] - points[b])
                        for a, b in MOUTH_VERTICAL])
    return vertical / horizontal


def head_pose(landmarks, width, height, camera_matrix):
    image_points = np.array(
        [[landmarks[i].x * width, landmarks[i].y * height] for i in PNP_LANDMARKS],
        dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(MODEL_POINTS, image_points, camera_matrix,
                                  np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    rmat, _ = cv2.Rodrigues(rvec)
    angles = cv2.decomposeProjectionMatrix(np.hstack((rmat, tvec)))[6]
    pitch, yaw, roll = [float(a) for a in angles.flatten()]
    if pitch > 90:
        pitch -= 180
    elif pitch < -90:
        pitch += 180
    return pitch, yaw, roll


def fmt(seconds):
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


def top_events(times, score, min_gap_s, count=8):
    """回传分数最高的几个尖峰位置，彼此至少相隔 min_gap_s 秒，避免挤在同一处。"""
    order = np.argsort(score)[::-1]
    picked = []
    for i in order:
        if np.isnan(score[i]):
            continue
        if all(abs(times[i] - times[j]) >= min_gap_s for j in picked):
            picked.append(i)
        if len(picked) == count:
            break
    return sorted(picked, key=lambda i: times[i])


def scan(video_name):
    video_path = os.path.join(ROOT, "video", video_name)
    out_dir = os.path.join(ROOT, "analysis", "scan",
                           os.path.splitext(video_name)[0])
    os.makedirs(out_dir, exist_ok=True)

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        print(f"!! could not open {video_name}")
        return
    fps = capture.get(cv2.CAP_PROP_FPS) or 60.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps
    camera_matrix = np.array([
        [float(width), 0, width / 2.0],
        [0, float(width), height / 2.0],
        [0, 0, 1]], dtype=np.float64)
    print(f"== {video_name}: {width}x{height} {fps:.2f}fps "
          f"{duration/60:.1f}min {frame_count} frames")

    face_detector = mp_vision.FaceLandmarker.create_from_options(
        mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL),
            running_mode=mp_vision.RunningMode.VIDEO,
            output_face_blendshapes=True,
            num_faces=1))
    pose_detector = mp_vision.PoseLandmarker.create_from_options(
        mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1))

    rows = []
    pose_hits, pose_tries = 0, 0
    sample_at = {int(frame_count * p) // FRAME_STEP * FRAME_STEP
                 for p in (0.1, 0.5, 0.9)}
    timestamp_ms = 0
    frame_index = 0
    while True:
        if frame_index % FRAME_STEP == 0 or frame_index in sample_at:
            ok, frame = capture.read()
        else:
            ok = capture.grab()   # 只解码、跳过色彩转换，省时间
            frame = None
        if not ok:
            break
        if frame is not None and frame_index % FRAME_STEP == 0:
            t = frame_index / fps
            timestamp_ms += 33
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = face_detector.detect_for_video(mp_image, timestamp_ms)
            row = {"time_s": round(t, 2), "face": 0, "ear": np.nan,
                   "mar": np.nan, "pitch": np.nan, "yaw": np.nan,
                   "roll": np.nan, "jaw_open": np.nan}
            if result.face_landmarks:
                lm = result.face_landmarks[0]
                points = to_pixels(lm, width, height)
                row["face"] = 1
                row["ear"] = (ear_of(points, RIGHT_EYE)
                              + ear_of(points, LEFT_EYE)) / 2
                row["mar"] = mar_of(points)
                hp = head_pose(lm, width, height, camera_matrix)
                if hp:
                    row["pitch"], row["yaw"], row["roll"] = hp
                if result.face_blendshapes:
                    shapes = {c.category_name: c.score
                              for c in result.face_blendshapes[0]}
                    row["jaw_open"] = shapes.get("jawOpen", np.nan)
            rows.append(row)

            if frame_index % POSE_STEP == 0:
                pose_tries += 1
                if pose_detector.detect_for_video(mp_image, timestamp_ms).pose_landmarks:
                    pose_hits += 1

            if frame_index in sample_at:
                scale = 720 / width
                small = cv2.resize(frame, None, fx=scale, fy=scale)
                cv2.imwrite(os.path.join(out_dir, f"sample_{int(t)}s.jpg"),
                            small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        frame_index += 1
    capture.release()
    face_detector.close()
    pose_detector.close()

    keys = list(rows[0].keys())
    with open(os.path.join(out_dir, "series.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    arr = {k: np.array([r[k] for r in rows], dtype=float) for k in keys}
    t = arr["time_s"]
    sample_hz = 1.0 / np.median(np.diff(t))
    win = max(3, int(ROLL_WIN_S * sample_hz))

    def rolling(x, func):
        out = np.full(len(x), np.nan)
        half = win // 2
        for i in range(half, len(x) - half):
            seg = x[i - half:i + half + 1]
            if np.mean(np.isnan(seg)) < 0.5:
                out[i] = func(seg)
        return out

    yaw_range = rolling(arr["yaw"], lambda s: np.nanmax(s) - np.nanmin(s))
    yaw_speed = rolling(arr["yaw"],
                        lambda s: np.nanmean(np.abs(np.diff(s))) * sample_hz)
    mar_std = rolling(arr["mar"], np.nanstd)
    jaw_act = rolling(arr["jaw_open"], np.nanstd)
    mouth_score = mar_std + 2.0 * jaw_act
    shake_score = yaw_range + yaw_speed  # 急速摇头时幅度与速度会同时冲高

    lines = [f"video                {video_name}",
             f"duration             {duration/60:.1f} min",
             f"samples              {len(rows)} at {sample_hz:.1f} Hz",
             f"face detection rate  {100*np.nanmean(arr['face']):.1f} %",
             f"pose spot check      {pose_hits}/{pose_tries} "
             f"({100*pose_hits/max(1,pose_tries):.0f} %)",
             f"yaw baseline (median){np.nanmedian(arr['yaw']):7.1f} deg",
             f"yaw p5 / p95         {np.nanpercentile(arr['yaw'],5):.1f} / "
             f"{np.nanpercentile(arr['yaw'],95):.1f} deg",
             f"EAR median           {np.nanmedian(arr['ear']):.3f}",
             f"MAR median           {np.nanmedian(arr['mar']):.3f}",
             ""]

    capture = cv2.VideoCapture(video_path)
    for label, score, min_gap in [("HEAD SHAKE candidates (yaw range + speed)",
                                   shake_score, 8.0),
                                  ("MOUTH ACTIVITY candidates (MAR std + jawOpen std)",
                                   mouth_score, 8.0)]:
        lines.append(label)
        for rank, i in enumerate(top_events(t, score, min_gap)):
            lines.append(f"  {fmt(t[i])}  score {score[i]:6.2f}  "
                         f"yaw_range {yaw_range[i]:5.1f}  mar_std {mar_std[i]:.3f}  "
                         f"jaw_std {jaw_act[i]:.3f}")
            capture.set(cv2.CAP_PROP_POS_MSEC, t[i] * 1000)
            ok, frame = capture.read()
            if ok:
                scale = 600 / frame.shape[1]
                small = cv2.resize(frame, None, fx=scale, fy=scale)
                tag = "shake" if "SHAKE" in label else "mouth"
                cv2.imwrite(os.path.join(out_dir,
                            f"event_{tag}_{rank}_{int(t[i])}s.jpg"),
                            small, [cv2.IMWRITE_JPEG_QUALITY, 85])
        lines.append("")
    capture.release()

    report = "\n".join(lines)
    with open(os.path.join(out_dir, "events.txt"), "w") as handle:
        handle.write(report + "\n")
    print(report)

    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    axes[0].plot(t / 60, arr["ear"], lw=0.4)
    axes[0].set_ylabel("EAR")
    axes[1].plot(t / 60, arr["mar"], lw=0.4, color="#d03b3b")
    axes[1].plot(t / 60, arr["jaw_open"], lw=0.4, color="#4a9d5f", label="jawOpen")
    axes[1].legend(fontsize=8)
    axes[1].set_ylabel("MAR / jawOpen")
    axes[2].plot(t / 60, arr["yaw"], lw=0.4, color="#7a4a9d")
    axes[2].set_ylabel("yaw (deg)")
    axes[3].plot(t / 60, shake_score, lw=0.5, color="#7a4a9d", label="shake score")
    axes[3].plot(t / 60, mouth_score * 100, lw=0.5, color="#d03b3b",
                 label="mouth score x100")
    axes[3].legend(fontsize=8)
    axes[3].set_ylabel("event scores")
    axes[3].set_xlabel("time (min)")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(video_name)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "timeline.png"), dpi=120)
    plt.close(fig)


def main():
    if len(sys.argv) > 1:
        targets = sys.argv[1:]
    else:
        targets = VIDEOS
    for name in targets:
        done_marker = os.path.join(ROOT, "analysis", "scan",
                                   os.path.splitext(name)[0], "events.txt")
        if os.path.exists(done_marker):
            print(f"== {name}: already scanned, skipping")
            continue
        scan(name)
    print("ALL DONE")


if __name__ == "__main__":
    main()
