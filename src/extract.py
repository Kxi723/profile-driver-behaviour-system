"""Layer 1 逐帧提取。以约 10 Hz 取样整支影片，把所有 cue 加上 52 个
blendshape 分数缓存到 data/interim/<stem>_frames.csv。

可以中断续跑。CSV 是一行一行写入并 flush 的，所以中途停掉（时间用完、
当机、Ctrl C）都不会丢资料。下次执行会读出缓存里最後一个 frame index，
直接跳过去接着跑。整支跑完印 COMPLETE，没跑完印 PROGRESS <百分比>。

用法
    python -m src.extract --video video/Test_data.mp4 [--budget 480]

为什麽取 10 Hz：锁定的 Layer 2 特征（MAR 方差、mirror check、头部动作、
表情变化度、身体能量）变化频率都在 5 Hz 以下。10 Hz 对眨眼只能部分解析，
但 blink rate 不是锁定的特征，EAR 存下来只是为了资料完整。
"""

import argparse
import csv
import os
import time
import cv2
import numpy as np
import mediapipe as mp
from . import cues

ROOT = cues.ROOT
TARGET_HZ = 10.0     # 目标取样频率，理由见档头

# 固定栏位。52 个 blendshape 栏接在後面，栏名要等第一次看到脸才知道
BASE_COLUMNS = ["frame", "time_s", "face", "ear", "mar", "expr", "pitch", "yaw", "roll", "pose", "vis_upper", "body_move"]


def out_path_for(video_path):
    stem = os.path.splitext(os.path.basename(video_path))[0]
    return os.path.join(ROOT, "data", "interim", f"{stem}_frames.csv")


def read_resume_state(path):
    """从既有缓存读出 (表头, 最後一个 frame index)。没有缓存就回传 (None, -1)。"""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return None, -1
    with open(path, newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        last = -1
        for row in reader:
            if row:
                last = int(row[0])
    return header, last


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--budget", type=float, default=480.0,
                        help="seconds of wall clock before a clean exit")
    args = parser.parse_args()

    video_path = os.path.join(ROOT, args.video) \
        if not os.path.isabs(args.video) else args.video
    out_path = out_path_for(video_path)

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise SystemExit(f"could not open {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 60.0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(fps / TARGET_HZ))   # 每几帧取一帧，60 fps 大约就是每 6 帧
    cam = cues.camera_matrix(width, height)

    # 续跑：从缓存里最後一帧的下一个取样点接下去
    header, last_frame = read_resume_state(out_path)
    start_frame = 0 if last_frame < 0 else last_frame + step
    if start_frame >= frame_count:
        print("COMPLETE")
        return

    face_detector, pose_detector = cues.make_detectors()
    blend_names = None if header is None else header[len(BASE_COLUMNS):]

    handle = open(out_path, "a", newline="")
    writer = csv.writer(handle)

    if start_frame > 0:
        capture.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    previous_face_points = None
    previous_body_points = None
    pending = []
    timestamp_ms = 0
    frame_index = start_frame
    started = time.monotonic()
    written = 0

    while True:
        if frame_index % step == 0:
            ok, frame = capture.read()      # 要用的帧才做解码与色彩转换
        else:
            ok = capture.grab()             # 其余的只解码跳过，省时间
            frame = None
        if not ok:
            break

        if frame is not None:
            # MediaPipe 的 VIDEO 模式只要求时间戳递增，给固定增量即可，
            # 这个数字不是影片的真实时间，真实时间在 time_s 栏
            timestamp_ms += 33
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            face_result = face_detector.detect_for_video(mp_image, timestamp_ms)
            pose_result = pose_detector.detect_for_video(mp_image, timestamp_ms)

            face = 0
            ear = mar = expr = pitch = yaw = roll = np.nan
            blend_scores = None
            if face_result.face_landmarks:
                lm = face_result.face_landmarks[0]
                points = cues.to_pixels(lm, width, height)
                face = 1
                ear = (cues.ear_of(points, cues.RIGHT_EYE)
                       + cues.ear_of(points, cues.LEFT_EYE)) / 2
                mar = cues.mar_of(points)
                expr = cues.expressiveness_of(points, previous_face_points)
                previous_face_points = points
                hp = cues.head_pose_of(lm, width, height, cam)
                if hp:
                    pitch, yaw, roll = hp
                if face_result.face_blendshapes:
                    shapes = face_result.face_blendshapes[0]
                    if blend_names is None:
                        blend_names = [c.category_name for c in shapes]
                    blend_scores = [round(c.score, 4) for c in shapes]
            else:
                previous_face_points = None

            pose = 0
            vis_upper = 0
            body_move = np.nan
            if pose_result.pose_landmarks:
                body = pose_result.pose_landmarks[0]
                pose = 1
                vis_upper = sum(1 for i in cues.UPPER_BODY
                                if body[i].visibility >= cues.VIS_THRESHOLD)
                body_points = cues.shoulder_normalised(body, width, height)
                body_move = cues.body_movement_of(body_points, previous_body_points)
                previous_body_points = body_points
            else:
                previous_body_points = None

            # 第一次拿到 blendshape 栏名，才能写出表头，并把暂存的行补齐栏位
            if header is None and blend_names is not None:
                header = BASE_COLUMNS + blend_names
                writer.writerow(header)
                for pending_row in pending:
                    writer.writerow(pending_row
                                    + [""] * (len(header) - len(BASE_COLUMNS)))
                    written += 1
                pending.clear()

            def r(x, nd=4):
                # NaN 写成空字串，其余四舍五入，CSV 才不会又肥又难读
                return "" if isinstance(x, float) and np.isnan(x) else round(x, nd)
            row = [frame_index, round(frame_index / fps, 3), face,
                   r(ear), r(mar), r(expr, 5), r(pitch, 2), r(yaw, 2),
                   r(roll, 2), pose, vis_upper, r(body_move, 5)]
            if header is None:
                pending.append(row)   # 还没看到脸，不知道 blendshape 有几栏，先暂存
            else:
                if blend_scores is None:
                    blend_scores = [""] * (len(header) - len(BASE_COLUMNS))
                writer.writerow(row + blend_scores)
                written += 1
                if written % 200 == 0:
                    handle.flush()

            # 超过时间预算就干净收尾，资料已经写进档案，下次直接续跑
            if time.monotonic() - started > args.budget:
                break

        frame_index += 1

    handle.flush()
    handle.close()
    capture.release()
    face_detector.close()
    pose_detector.close()

    # 差不到一个 step 就算跑完（最後一段不一定刚好对齐取样点）
    if frame_index >= frame_count - step:
        print(f"COMPLETE  rows this run {written}")
    else:
        print(f"PROGRESS {100.0 * frame_index / frame_count:.1f}%  "
              f"rows this run {written}")


if __name__ == "__main__":
    main()
