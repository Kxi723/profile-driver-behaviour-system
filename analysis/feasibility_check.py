"""P0 可行性检验第 2 步。对 Test_data.mp4 抽段跑 MediaPipe face + pose，
回答「这支影片到底撑不撑得起 Layer 1 的五类 cue」。

检查项目
    face / pose 的检出率
    戴眼镜反光会不会毁掉 EAR（眨眼的低谷看不看得出来）
    MAR 的动态范围（嘴巴开合量不量得到）
    头部 yaw 的范围与正负号（左右分不分得出来）
    方向盘附近的上半身关键点可见度
    blendshape 有没有输出（jawOpen 与 MAR 交叉验证）

输出到 analysis/feasibility/
    stats.txt                汇总数字
    series_seg<i>.png        每一段的 EAR、MAR、yaw 时序图
    extreme_*.jpg            yaw / MAR / EAR 最极端那几帧的标注图
    eyecrop_*.jpg            眼睛区域的裁切图，用来看反光
    frames.csv               逐帧完整资料表
"""

import csv
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VIDEO = os.path.join(ROOT, "video", "Test_data.mp4")
FACE_MODEL = os.path.join("C:\\Code\\fyp-sem1", "face_landmarker.task")
POSE_MODEL = os.path.join("C:\\Code\\fyp-sem1", "pose_landmarker_lite.task")
OUT = os.path.join(ROOT, "analysis", "feasibility")
os.makedirs(OUT, exist_ok=True)

SEGMENT_STARTS = [30, 170, 310, 450, 590, 730, 870, 1010]   # 各段起点，单位秒
SEGMENT_LEN = 15.0                                          # 每段长度，单位秒
FRAME_STEP = 2                                              # 隔一帧取一帧，60fps 变 30fps

RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_CORNERS = (61, 291)
MOUTH_VERTICAL = [(37, 84), (0, 17), (267, 314)]

PNP_LANDMARKS = [1, 199, 33, 263, 61, 291]
MODEL_POINTS = np.array([
    [0.0, 0.0, 0.0],
    [0.0, -63.6, -12.5],
    [-43.3, 32.7, -26.0],
    [43.3, 32.7, -26.0],
    [-28.9, -28.9, -24.1],
    [28.9, -28.9, -24.1],
], dtype=np.float64)

UPPER_BODY = list(range(23))
VIS_THRESHOLD = 0.5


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


def eye_crop(frame, points):
    xs = [points[i][0] for i in RIGHT_EYE + LEFT_EYE]
    ys = [points[i][1] for i in RIGHT_EYE + LEFT_EYE]
    x0, x1 = int(min(xs)) - 40, int(max(xs)) + 40
    y0, y1 = int(min(ys)) - 40, int(max(ys)) + 40
    h, w = frame.shape[:2]
    return frame[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]


def main():
    capture = cv2.VideoCapture(VIDEO)
    if not capture.isOpened():
        raise SystemExit("could not open video")
    fps = capture.get(cv2.CAP_PROP_FPS) or 60.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    camera_matrix = np.array([
        [float(width), 0, width / 2.0],
        [0, float(width), height / 2.0],
        [0, 0, 1]], dtype=np.float64)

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
    extremes = {}   # 名称 -> (数值, 该帧影像, landmark 点)，用来存最极端的画面

    def consider(name, value, frame, points, bigger):
        current = extremes.get(name)
        if current is None or (value > current[0]) == bigger and value != current[0]:
            if current is None or ((value > current[0]) if bigger else (value < current[0])):
                extremes[name] = (value, frame.copy(), points.copy())

    timestamp_ms = 0
    for seg_index, start in enumerate(SEGMENT_STARTS):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
        n_frames = int(SEGMENT_LEN * fps)
        for k in range(0, n_frames, FRAME_STEP):
            ok, frame = capture.read()
            if not ok:
                break
            # 抽帧时中间那些帧只解码跳过，不做後续处理
            for _ in range(FRAME_STEP - 1):
                capture.grab()

            t = start + k / fps
            timestamp_ms += 33   # VIDEO 模式只要求时间戳递增，不是真实时间
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            face_result = face_detector.detect_for_video(mp_image, timestamp_ms)
            pose_result = pose_detector.detect_for_video(mp_image, timestamp_ms)

            row = {"segment": seg_index, "time_s": round(t, 2),
                   "face": 0, "ear": np.nan, "mar": np.nan,
                   "pitch": np.nan, "yaw": np.nan, "roll": np.nan,
                   "jaw_open": np.nan, "smile": np.nan,
                   "pose": 0, "visible_upper": 0}

            if face_result.face_landmarks:
                lm = face_result.face_landmarks[0]
                points = to_pixels(lm, width, height)
                row["face"] = 1
                row["ear"] = (ear_of(points, RIGHT_EYE) + ear_of(points, LEFT_EYE)) / 2
                row["mar"] = mar_of(points)
                hp = head_pose(lm, width, height, camera_matrix)
                if hp:
                    row["pitch"], row["yaw"], row["roll"] = hp
                    consider("yaw_max", row["yaw"], frame, points, True)
                    consider("yaw_min", row["yaw"], frame, points, False)
                consider("mar_max", row["mar"], frame, points, True)
                consider("ear_min", row["ear"], frame, points, False)
                if face_result.face_blendshapes:
                    shapes = {c.category_name: c.score
                              for c in face_result.face_blendshapes[0]}
                    row["jaw_open"] = shapes.get("jawOpen", np.nan)
                    row["smile"] = (shapes.get("mouthSmileLeft", 0)
                                    + shapes.get("mouthSmileRight", 0)) / 2

            if pose_result.pose_landmarks:
                body = pose_result.pose_landmarks[0]
                row["pose"] = 1
                row["visible_upper"] = sum(
                    1 for i in UPPER_BODY if body[i].visibility >= VIS_THRESHOLD)

            rows.append(row)
        print(f"segment {seg_index} at {start}s done, total rows {len(rows)}")

    capture.release()
    face_detector.close()
    pose_detector.close()

    # ---- 存出资料表 ---------------------------------------------------------
    keys = list(rows[0].keys())
    with open(os.path.join(OUT, "frames.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    # ---- 存出最极端的那几帧，供人工核对 ----------------------------------------
    for name, (value, frame, points) in extremes.items():
        for x, y in points[::8]:
            cv2.circle(frame, (int(x), int(y)), 1, (0, 255, 0), -1)
        cv2.putText(frame, f"{name} = {value:.2f}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 3)
        scale = 720 / frame.shape[1]
        small = cv2.resize(frame, None, fx=scale, fy=scale)
        cv2.imwrite(os.path.join(OUT, f"extreme_{name}.jpg"), small,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        crop = eye_crop(frame, points)
        cv2.imwrite(os.path.join(OUT, f"eyecrop_{name}.jpg"), crop,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])

    # ---- 每段画一张时序图 ----------------------------------------------------
    arr = {k: np.array([r[k] for r in rows], dtype=float) for k in keys}
    for seg_index in range(len(SEGMENT_STARTS)):
        mask = arr["segment"] == seg_index
        t = arr["time_s"][mask]
        fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
        axes[0].plot(t, arr["ear"][mask], lw=0.8)
        axes[0].set_ylabel("EAR")
        axes[1].plot(t, arr["mar"][mask], lw=0.8, color="#d03b3b")
        axes[1].plot(t, arr["jaw_open"][mask], lw=0.8, color="#4a9d5f",
                     label="jawOpen")
        axes[1].legend(fontsize=8)
        axes[1].set_ylabel("MAR / jawOpen")
        axes[2].plot(t, arr["yaw"][mask], lw=0.8, color="#7a4a9d")
        axes[2].set_ylabel("yaw (deg)")
        axes[2].set_xlabel("time (s)")
        for ax in axes:
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"series_seg{seg_index}.png"), dpi=130)
        plt.close(fig)

    # ---- 汇总统计 -----------------------------------------------------------
    def pct(x):
        return 100.0 * np.nanmean(x)

    lines = []
    lines.append(f"frames analysed          {len(rows)}")
    lines.append(f"face detection rate      {pct(arr['face']):.1f} %")
    lines.append(f"pose detection rate      {pct(arr['pose']):.1f} %")
    lines.append(f"visible upper landmarks  mean {np.nanmean(arr['visible_upper'][arr['pose']==1]):.1f} / 23")
    for key in ["ear", "mar", "yaw", "pitch", "roll", "jaw_open", "smile"]:
        v = arr[key]
        lines.append(f"{key:9s} mean {np.nanmean(v):7.3f}   sd {np.nanstd(v):6.3f}"
                     f"   p5 {np.nanpercentile(v, 5):7.3f}   p95 {np.nanpercentile(v, 95):7.3f}")
    ear = arr["ear"]
    lines.append(f"EAR frames < 0.20 (blink candidates)  {np.nansum(ear < 0.20):.0f}")
    mar_corr = np.corrcoef(arr["mar"][~np.isnan(arr["mar"]) & ~np.isnan(arr["jaw_open"])],
                           arr["jaw_open"][~np.isnan(arr["mar"]) & ~np.isnan(arr["jaw_open"])])[0, 1]
    lines.append(f"corr(MAR, jawOpen)       {mar_corr:.3f}")
    report = "\n".join(lines)
    with open(os.path.join(OUT, "stats.txt"), "w") as handle:
        handle.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
