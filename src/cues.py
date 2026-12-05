"""Layer 1 单帧 cue 计算。

所有几何公式都集中在这一支，报告要引用公式时只要指向这个档案。内容是从 Part 1 的两支 feasibility demo 合并过来的
（fyp-sem1 的facial_measures_demo.py 与 head_demo.py），公式本身没有改动：

    EAR             Soukupova and Cech (2016) 的六点 eye aspect ratio，改套在 MediaPipe 的 468 点 mesh 上
    MAR             三组上下唇距离的平均，除以左右嘴角的距离
    head pose       用六点刚性脸模型跑 solvePnP，再用decomposeProjectionMatrix 取出角度（相对角度，镜头未标定）
    expressiveness  相邻取样帧之间 41 个表情 blendshape 分数的平均绝对变化（2026-11-14 起，
                    取代原本的关键点位移。关键点位移会把转头也算成表情，与头部转速相关 0.47；
                    blendshape 已由 MediaPipe 扣掉头部姿态。旧算法 expressiveness_of 保留作对照）
    body movement   相邻取样帧之间，经肩宽归一化的上半身关键点平均位移
"""

import os
import cv2
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# 资料根目录。平常就是专案资料夹；云端 job（src/cloud_job.py）会用环境变数
# FYP_ROOT 指到一个隔离的工作区，这样处理单趟录影时不会碰到研究用的 data/
CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ.get("FYP_ROOT") or CODE_ROOT
FACE_MODEL = os.path.join(ROOT, "models", "face_landmarker.task")
POSE_MODEL = os.path.join(ROOT, "models", "pose_landmarker_lite.task")

# 以下都是 MediaPipe 478 点 mesh 的 landmark 编号
RIGHT_EYE = [33, 160, 158, 133, 153, 144]           # 司机的右眼六点，对应 EAR 公式的 p1..p6
LEFT_EYE = [362, 385, 387, 263, 373, 380]           # 司机的左眼六点，同上
MOUTH_CORNERS = (61, 291)                           # 左右嘴角，MAR 的分母
MOUTH_VERTICAL = [(37, 84), (0, 17), (267, 314)]    # 三组上下唇对应点，MAR 的分子
INTER_OCULAR = (33, 263)                            # 两眼外眼角，当作尺度基准
PNP_LANDMARKS = [1, 199, 33, 263, 61, 291]          # solvePnP 用的六个点：鼻尖、下巴、左右外眼角、左右嘴角
# 上面六个点在标准 3D 脸模型上的座标（毫米），顺序必须与 PNP_LANDMARKS 一致
MODEL_POINTS = np.array([
    [0.0, 0.0, 0.0],
    [0.0, -63.6, -12.5],
    [-43.3, 32.7, -26.0],
    [43.3, 32.7, -26.0],
    [-28.9, -28.9, -24.1],
    [28.9, -28.9, -24.1],
], dtype=np.float64)

UPPER_BODY = list(range(23))                        # pose 的前 23 个点就是上半身（脸、肩、肘、腕）
VIS_THRESHOLD = 0.5                                 # 低於这个 visibility 视为被挡住，方向盘常挡到手腕


def make_detectors():
    face = mp_vision.FaceLandmarker.create_from_options(mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL),
        running_mode=mp_vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        num_faces=1))

    pose = mp_vision.PoseLandmarker.create_from_options(mp_vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=POSE_MODEL),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1))
    return face, pose


def camera_matrix(width, height):
    """镜头没有标定资料，用影像宽度当焦距的近似值，主点取画面中心。"""
    return np.array([
        [float(width), 0, width / 2.0],
        [0, float(width), height / 2.0],
        [0, 0, 1]], dtype=np.float64)


def to_pixels(landmarks, width, height):
    return np.array([[lm.x * width, lm.y * height] for lm in landmarks])


def ear_of(points, idx):
    """EAR = (|p2-p6| + |p3-p5|) / (2|p1-p4|)。睁眼约 0.27 到 0.29，眨眼掉到 0.05 至 0.15。"""
    p1, p2, p3, p4, p5, p6 = points[idx]
    return float((np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (2.0 * np.linalg.norm(p1 - p4)))


def mar_of(points):
    """MAR = 上下唇距离平均 / 嘴角距离。斜视角会把嘴宽压扁，绝对值偏高，只能看相对变化。"""
    horizontal = np.linalg.norm(points[MOUTH_CORNERS[0]] - points[MOUTH_CORNERS[1]])
    vertical = np.mean([np.linalg.norm(points[a] - points[b]) for a, b in MOUTH_VERTICAL])
    return float(vertical / horizontal)


def head_pose_of(landmarks, width, height, cam):
    """回传 (pitch, yaw, roll)，单位是度。正 yaw = 向司机右侧转头。"""
    image_points = np.array(
        [[landmarks[i].x * width, landmarks[i].y * height] for i in PNP_LANDMARKS],
        dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(MODEL_POINTS, image_points, cam, np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    rmat, _ = cv2.Rodrigues(rvec)
    angles = cv2.decomposeProjectionMatrix(np.hstack((rmat, tvec)))[6]
    pitch, yaw, roll = [float(a) for a in angles.flatten()]
    # decomposeProjectionMatrix 会把 pitch 翻到 ±180 附近，这里绕回 ±90 以内
    if pitch > 90:
        pitch -= 180
    elif pitch < -90:
        pitch += 180
    return pitch, yaw, roll


def expressiveness_of(points, previous_points):
    """脸部关键点的平均位移，除以两眼间距。没有前一帧时回传 NaN。"""
    if previous_points is None:
        return np.nan
    scale = np.linalg.norm(points[INTER_OCULAR[0]] - points[INTER_OCULAR[1]])
    if scale < 1e-6:
        return np.nan
    return float(np.mean(np.linalg.norm(points - previous_points, axis=1)) / scale)


def shoulder_normalised(landmarks, width, height):
    """把上半身关键点换算到「两肩中点为原点、肩宽为单位」的座标系。

    这样处理之後，人离镜头远近、手机摆多高都不会影响数值。
    看不见的点填 NaN，两肩本身看不见就整帧作废回传 None。
    """
    left, right = landmarks[11], landmarks[12]
    if left.visibility < VIS_THRESHOLD or right.visibility < VIS_THRESHOLD:
        return None
    origin = np.array([(left.x + right.x) / 2 * width, (left.y + right.y) / 2 * height])
    scale = np.linalg.norm(
        np.array([left.x * width, left.y * height])
        - np.array([right.x * width, right.y * height]))
    if scale < 1e-6:
        return None
    points = []
    for idx in UPPER_BODY:
        lm = landmarks[idx]
        if lm.visibility < VIS_THRESHOLD:
            points.append([np.nan, np.nan])
        else:
            points.append([(lm.x * width - origin[0]) / scale, (lm.y * height - origin[1]) / scale])
    return np.array(points)


def body_movement_of(points, previous_points):
    """相邻两帧之间，上半身关键点的平均位移（已经过肩宽归一化）。"""
    if points is None or previous_points is None:
        return np.nan
    delta = np.linalg.norm(points - previous_points, axis=1)
    if np.all(np.isnan(delta)):
        return np.nan
    return float(np.nanmean(delta))


# 表情变化度用的 blendshape：52 个扣掉 _neutral、8 个 eyeLook*（视线方向，属於扫视）
# 与 2 个 eyeBlink*（眨眼是生理反应，EAR 已经在量），剩 41 个脸部肌肉动作
BLENDSHAPE_NAMES = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft",
    "browOuterUpRight", "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight",
    "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft",
    "mouthFrownRight", "mouthFunnel", "mouthLeft", "mouthLowerDownLeft",
    "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight", "mouthPucker",
    "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower",
    "mouthShrugUpper", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft",
    "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft",
    "noseSneerRight"]
EXPR_BLENDSHAPES = [n for n in BLENDSHAPE_NAMES
                    if n != "_neutral" and not n.startswith(("eyeLook", "eyeBlink"))]


def blendshape_expressiveness(frame):
    """逐帧表情变化度：与前一个取样帧相比，41 个 blendshape 分数的平均绝对变化。

    frame 是 extract.py 写出的逐帧表（每列一个取样帧）。前一帧或这一帧没有脸时为 NaN。
    blendshape 已经扣掉头部姿态，所以转头不会被算成表情。
    """
    return frame[EXPR_BLENDSHAPES].diff().abs().mean(axis=1, skipna=False)
