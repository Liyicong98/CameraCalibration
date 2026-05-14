# -*- coding: utf-8 -*-
"""
双目相机 + 眼在手外 eye-to-hand 手眼标定

数据结构：
D:\天大\handeye\data\shouyan_wai
    sample_0000
        left.png
        right.png
        pose.yaml
    sample_0001
        left.png
        right.png
        pose.yaml
    ...
    sample_0021
        left.png
        right.png
        pose.yaml

pose.yaml 格式：
frame_id: base_link
child_frame_id: LinkG
position:
  x: ...
  y: ...
  z: ...
orientation_xyzw:
  x: ...
  y: ...
  z: ...
  w: ...
T_base_ee:
  translation:
  - ...
  - ...
  - ...
  quaternion_xyzw:
  - x
  - y
  - z
  - w

输出：
calib_result/stereo_eye_to_hand_result.yaml

最重要结果：
T_base_cam_left  ：机器人基座到左相机外参，^B T_Cleft
T_base_cam_right ：机器人基座到右相机外参，^B T_Cright
"""

import os
import glob
import math
from pathlib import Path

import cv2
import yaml
import numpy as np


# =========================
# 你需要确认/修改的参数
# =========================

DATASET_ROOT = r"D:\天大\handeye\data\shouyan_wai"

# 棋盘格内角点数量，不是格子数量
# 你之前代码里是 (10, 7)，这里保持一致
CHESSBOARD_SIZE = (11, 8)  # cols, rows

# 棋盘格边长，单位 mm
SQUARE_SIZE_MM = 10.0

# pose.yaml 里的 position 看起来是 m，例如 z=0.793
# 如果你的机器人导出单位本来就是 mm，把这里改成 "mm"
ROBOT_POSE_UNIT = "m"  # "m" or "mm"

# 手眼标定方法
HAND_EYE_METHOD_NAME = "PARK"
HAND_EYE_METHOD = cv2.CALIB_HAND_EYE_PARK

# 至少有效样本数
MIN_VALID_SAMPLES = 8


# =========================
# 基础工具函数
# =========================

def imread_unicode(path):
    """兼容中文路径读取图片"""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    """兼容中文路径保存图片"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix
    ok, data = cv2.imencode(ext, img)
    if not ok:
        return False
    data.tofile(str(path))
    return True


def quat_xyzw_to_R(q):
    """四元数 [x, y, z, w] 转旋转矩阵"""
    q = np.asarray(q, dtype=np.float64).reshape(4)
    q = q / np.linalg.norm(q)

    x, y, z, w = q

    R = np.array([
        [1 - 2 * y * y - 2 * z * z,     2 * x * y - 2 * z * w,     2 * x * z + 2 * y * w],
        [    2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z,     2 * y * z - 2 * x * w],
        [    2 * x * z - 2 * y * w,     2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
    ], dtype=np.float64)

    return R


def make_T(R, t):
    """R,t 组成 4x4 齐次矩阵"""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.asarray(R, dtype=np.float64).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=np.float64).reshape(3)
    return T


def invert_T(T):
    """4x4 齐次矩阵求逆"""
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    R = T[:3, :3]
    t = T[:3, 3:4]

    T_inv = np.eye(4, dtype=np.float64)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3:4] = -R.T @ t
    return T_inv


def decompose_T(T):
    """4x4 齐次矩阵拆成 R,t"""
    T = np.asarray(T, dtype=np.float64).reshape(4, 4)
    return T[:3, :3].copy(), T[:3, 3:4].copy()


def mat_to_list(x):
    return np.asarray(x, dtype=np.float64).tolist()


def rotation_angle_deg(R):
    """旋转矩阵转旋转角度，单位 degree"""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    cos_theta = (np.trace(R) - 1.0) / 2.0
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return math.degrees(math.acos(cos_theta))


# =========================
# 读取机器人 pose
# =========================

def load_pose_yaml(pose_path):
    """
    读取 pose.yaml

    返回：
        T_base_ee = ^B T_EE

    注意：
        脚本内部统一使用 mm。
        如果 yaml 里是 m，会乘 1000。
    """
    with open(pose_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if "T_base_ee" in data:
        t = data["T_base_ee"]["translation"]
        q = data["T_base_ee"]["quaternion_xyzw"]
    else:
        t = [
            data["position"]["x"],
            data["position"]["y"],
            data["position"]["z"],
        ]
        q = [
            data["orientation_xyzw"]["x"],
            data["orientation_xyzw"]["y"],
            data["orientation_xyzw"]["z"],
            data["orientation_xyzw"]["w"],
        ]

    t = np.asarray(t, dtype=np.float64).reshape(3, 1)

    if ROBOT_POSE_UNIT == "m":
        t = t * 1000.0
    elif ROBOT_POSE_UNIT == "mm":
        pass
    else:
        raise ValueError("ROBOT_POSE_UNIT 只能是 'm' 或 'mm'")

    R = quat_xyzw_to_R(q)

    return make_T(R, t)


# =========================
# 棋盘格相关
# =========================

def create_chessboard_objpoints():
    """
    生成棋盘格 3D 点。
    单位 mm。
    """
    cols, rows = CHESSBOARD_SIZE

    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = (
        np.mgrid[0:cols, 0:rows]
        .T
        .reshape(-1, 2)
        .astype(np.float32)
        * SQUARE_SIZE_MM
    )

    return objp


def find_corners(gray):
    """
    检测棋盘格角点。
    优先使用 findChessboardCornersSB，失败后使用传统方法。
    """
    pattern_size = CHESSBOARD_SIZE

    if hasattr(cv2, "findChessboardCornersSB"):
        try:
            ret, corners = cv2.findChessboardCornersSB(
                gray,
                pattern_size,
                flags=cv2.CALIB_CB_NORMALIZE_IMAGE
            )
            if ret and corners is not None:
                return True, corners.astype(np.float32)
        except cv2.error:
            pass

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    ret, corners = cv2.findChessboardCorners(gray, pattern_size, flags)

    if not ret or corners is None:
        return False, None

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        50,
        1e-4
    )

    corners = cv2.cornerSubPix(
        gray,
        corners,
        winSize=(11, 11),
        zeroZone=(-1, -1),
        criteria=criteria
    )

    return True, corners.astype(np.float32)


def draw_axes(img, K, dist, rvec, tvec, axis_length_mm):
    """
    在左图上画棋盘格坐标轴。
    """
    out = img.copy()

    if hasattr(cv2, "drawFrameAxes"):
        cv2.drawFrameAxes(out, K, dist, rvec, tvec, axis_length_mm)
        return out

    axis_3d = np.float32([
        [0, 0, 0],
        [axis_length_mm, 0, 0],
        [0, axis_length_mm, 0],
        [0, 0, axis_length_mm],
    ])

    pts_2d, _ = cv2.projectPoints(axis_3d, rvec, tvec, K, dist)
    pts_2d = pts_2d.reshape(-1, 2).astype(int)

    o = tuple(pts_2d[0])
    x = tuple(pts_2d[1])
    y = tuple(pts_2d[2])
    z = tuple(pts_2d[3])

    cv2.line(out, o, x, (0, 0, 255), 2)
    cv2.line(out, o, y, (0, 255, 0), 2)
    cv2.line(out, o, z, (255, 0, 0), 2)
    cv2.circle(out, o, 4, (0, 255, 255), -1)

    return out


# =========================
# 数据采集
# =========================

def collect_samples():
    """
    读取 sample_xxxx 数据。

    关键点：
    只有 left/right/pose 都存在，
    且左右角点都检测成功，
    才把该样本加入标定。
    这样可以避免 robot pose 和 image pose 错位。
    """
    objp = create_chessboard_objpoints()

    objpoints = []
    imgpoints_left = []
    imgpoints_right = []
    samples = []

    sample_dirs = sorted([
        d for d in glob.glob(os.path.join(DATASET_ROOT, "sample_*"))
        if os.path.isdir(d)
    ])

    if len(sample_dirs) == 0:
        raise RuntimeError(f"没有找到 sample_* 文件夹：{DATASET_ROOT}")

    image_size = None

    print("------ Collect samples ------")
    print("dataset:", DATASET_ROOT)
    print("sample dirs:", len(sample_dirs))

    for sample_dir in sample_dirs:
        name = os.path.basename(sample_dir)

        left_path = os.path.join(sample_dir, "left.png")
        right_path = os.path.join(sample_dir, "right.png")
        pose_path = os.path.join(sample_dir, "pose.yaml")

        if not os.path.exists(left_path):
            print(f"[SKIP] {name}: 缺少 left.png")
            continue

        if not os.path.exists(right_path):
            print(f"[SKIP] {name}: 缺少 right.png")
            continue

        if not os.path.exists(pose_path):
            print(f"[SKIP] {name}: 缺少 pose.yaml")
            continue

        img_left = imread_unicode(left_path)
        img_right = imread_unicode(right_path)

        if img_left is None or img_right is None:
            print(f"[SKIP] {name}: 图像读取失败")
            continue

        gray_left = cv2.cvtColor(img_left, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(img_right, cv2.COLOR_BGR2GRAY)

        if gray_left.shape != gray_right.shape:
            print(f"[SKIP] {name}: 左右图尺寸不一致")
            continue

        current_size = gray_left.shape[::-1]  # width, height

        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            print(f"[SKIP] {name}: 图像尺寸和前面样本不一致")
            continue

        ret_left, corners_left = find_corners(gray_left)
        ret_right, corners_right = find_corners(gray_right)

        if not ret_left or not ret_right:
            print(f"[SKIP] {name}: 棋盘格检测失败 left={ret_left}, right={ret_right}")
            continue

        try:
            T_base_ee = load_pose_yaml(pose_path)
        except Exception as e:
            print(f"[SKIP] {name}: pose.yaml 读取失败：{e}")
            continue

        objpoints.append(objp.copy())
        imgpoints_left.append(corners_left)
        imgpoints_right.append(corners_right)

        samples.append({
            "name": name,
            "dir": sample_dir,
            "left_path": left_path,
            "right_path": right_path,
            "pose_path": pose_path,
            "corners_left": corners_left,
            "corners_right": corners_right,
            "T_base_ee": T_base_ee,
        })

        print(f"[OK] {name}")

    print("valid samples:", len(samples))

    if len(samples) < MIN_VALID_SAMPLES:
        raise RuntimeError(
            f"有效样本太少：{len(samples)}，至少需要 {MIN_VALID_SAMPLES} 组。"
            f"请检查 CHESSBOARD_SIZE={CHESSBOARD_SIZE} 是否正确。"
        )

    return samples, objpoints, imgpoints_left, imgpoints_right, image_size, objp


# =========================
# 重投影误差
# =========================

def compute_reprojection_rms(objpoints, imgpoints, rvecs, tvecs, K, dist):
    total_err2 = 0.0
    total_n = 0

    for objp, imgp, rvec, tvec in zip(objpoints, imgpoints, rvecs, tvecs):
        proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
        proj = proj.reshape(-1, 2)
        imgp = imgp.reshape(-1, 2)

        err = imgp - proj
        total_err2 += np.sum(err * err)
        total_n += len(objp)

    return math.sqrt(total_err2 / total_n)


# =========================
# 手眼标定
# =========================

def estimate_target_pose_left(samples, objp, K_left, dist_left, output_dir):
    """
    用左相机估计每一帧棋盘格在左相机下的位姿：

        T_cam_left_target = ^Cleft T_Target

    OpenCV solvePnP 返回的就是 target 到 camera 的变换。
    """
    R_target2cam = []
    t_target2cam = []
    valid_samples = []

    # axes_dir = Path(output_dir) / "axes_left"
    axes_dir = Path(output_dir) / f"axes_left_{HAND_EYE_METHOD_NAME}"
    axes_dir.mkdir(parents=True, exist_ok=True)

    axis_length_mm = SQUARE_SIZE_MM * 2.0

    print("------ solvePnP for target pose in left camera ------")

    for sample in samples:
        ok, rvec, tvec = cv2.solvePnP(
            objp,
            sample["corners_left"],
            K_left,
            dist_left,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not ok:
            print(f"[SKIP] {sample['name']}: solvePnP failed")
            continue

        R, _ = cv2.Rodrigues(rvec)
        R = R.astype(np.float64)
        tvec = tvec.reshape(3, 1).astype(np.float64)

        T_cam_target = make_T(R, tvec)

        sample = dict(sample)
        sample["T_cam_left_target"] = T_cam_target
        sample["rvec_target2cam_left"] = rvec
        sample["tvec_target2cam_left"] = tvec

        valid_samples.append(sample)
        R_target2cam.append(R)
        t_target2cam.append(tvec)

        img = imread_unicode(sample["left_path"])
        if img is not None:
            img_axes = draw_axes(img, K_left, dist_left, rvec, tvec, axis_length_mm)
            save_path = axes_dir / f"{sample['name']}_axes.png"
            imwrite_unicode(str(save_path), img_axes)

    print("valid hand-eye samples:", len(valid_samples))
    print("axes images saved to:", axes_dir)

    if len(valid_samples) < MIN_VALID_SAMPLES:
        raise RuntimeError(f"solvePnP 后有效样本太少：{len(valid_samples)}")

    return valid_samples, R_target2cam, t_target2cam


def calibrate_eye_to_hand(samples, R_target2cam, t_target2cam):
    """
    眼在手外手眼标定。

    实际关系：

        ^B T_EE_i * ^EE T_Target = ^B T_Cam * ^Cam T_Target_i

    其中：
        ^B T_EE_i      来自机器人 pose.yaml
        ^Cam T_Target_i 来自 solvePnP
        ^B T_Cam       是我们要求的结果
        ^EE T_Target   是标定板相对末端的固定安装位姿

    OpenCV calibrateHandEye 默认输入：
        R_gripper2base: ^base T_gripper
        R_target2cam:   ^camera T_target
        输出:
        R_cam2gripper:  ^gripper T_camera

    对 eye-to-hand，可输入：

        inverse(^B T_EE_i) = ^EE T_B

    这样 OpenCV 输出就对应：

        ^B T_Cam

    也就是 T_base_cam_left。
    """
    R_gripper2base = []
    t_gripper2base = []

    for sample in samples:
        T_base_ee = sample["T_base_ee"]
        T_ee_base = invert_T(T_base_ee)

        R_ee_base, t_ee_base = decompose_T(T_ee_base)

        R_gripper2base.append(R_ee_base)
        t_gripper2base.append(t_ee_base)

    R_base_cam, t_base_cam = cv2.calibrateHandEye(
        R_gripper2base,
        t_gripper2base,
        R_target2cam,
        t_target2cam,
        method=HAND_EYE_METHOD
    )

    T_base_cam = make_T(R_base_cam, t_base_cam)

    return T_base_cam


def evaluate_handeye(samples, T_base_cam):
    """
    评估手眼一致性。

    对每一组样本计算：

        ^EE T_Target_i = inverse(^B T_EE_i) * ^B T_Cam * ^Cam T_Target_i

    理论上 ^EE T_Target_i 应该恒定。
    """
    T_ee_target_list = []

    for sample in samples:
        T_base_ee = sample["T_base_ee"]
        T_cam_target = sample["T_cam_left_target"]

        T_ee_target = invert_T(T_base_ee) @ T_base_cam @ T_cam_target
        T_ee_target_list.append(T_ee_target)

    T_ref = T_ee_target_list[0]

    trans_errs = []
    rot_errs = []

    for T in T_ee_target_list:
        dT = invert_T(T_ref) @ T

        trans_err = np.linalg.norm(dT[:3, 3])
        rot_err = rotation_angle_deg(dT[:3, :3])

        trans_errs.append(float(trans_err))
        rot_errs.append(float(rot_err))

    result = {
        "translation_error_mm_mean_vs_first": float(np.mean(trans_errs)),
        "translation_error_mm_max_vs_first": float(np.max(trans_errs)),
        "rotation_error_deg_mean_vs_first": float(np.mean(rot_errs)),
        "rotation_error_deg_max_vs_first": float(np.max(rot_errs)),
        "T_ee_target_first_sample": mat_to_list(T_ref),
    }

    return result


# =========================
# 主流程
# =========================

def main():
    output_dir = os.path.join(DATASET_ROOT, "calib_result")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    samples, objpoints, imgpoints_left, imgpoints_right, image_size, objp = collect_samples()

    print("\n------ Calibrate left camera ------")

    ret_left, K_left, dist_left, rvecs_left, tvecs_left = cv2.calibrateCamera(
        objpoints,
        imgpoints_left,
        image_size,
        None,
        None
    )

    left_rms = compute_reprojection_rms(
        objpoints,
        imgpoints_left,
        rvecs_left,
        tvecs_left,
        K_left,
        dist_left
    )

    print("Left camera RMS:", ret_left)
    print("Left camera computed RMS:", left_rms)
    print("K_left:\n", K_left)
    print("dist_left:\n", dist_left.ravel())

    print("\n------ Calibrate right camera ------")

    ret_right, K_right, dist_right, rvecs_right, tvecs_right = cv2.calibrateCamera(
        objpoints,
        imgpoints_right,
        image_size,
        None,
        None
    )

    right_rms = compute_reprojection_rms(
        objpoints,
        imgpoints_right,
        rvecs_right,
        tvecs_right,
        K_right,
        dist_right
    )

    print("Right camera RMS:", ret_right)
    print("Right camera computed RMS:", right_rms)
    print("K_right:\n", K_right)
    print("dist_right:\n", dist_right.ravel())

    print("\n------ Stereo calibration ------")

    stereo_criteria = (
        cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS,
        100,
        1e-6
    )

    stereo_flags = cv2.CALIB_FIX_INTRINSIC

    (
        ret_stereo,
        K_left2,
        dist_left2,
        K_right2,
        dist_right2,
        R_left_to_right,
        T_left_to_right,
        E,
        F
    ) = cv2.stereoCalibrate(
        objpoints,
        imgpoints_left,
        imgpoints_right,
        K_left,
        dist_left,
        K_right,
        dist_right,
        image_size,
        criteria=stereo_criteria,
        flags=stereo_flags
    )

    print("Stereo RMS:", ret_stereo)
    print("R_left_to_right:\n", R_left_to_right)
    print("T_left_to_right mm:\n", T_left_to_right.ravel())

    print("\n------ Estimate target pose from left camera ------")

    handeye_samples, R_target2cam, t_target2cam = estimate_target_pose_left(
        samples,
        objp,
        K_left,
        dist_left,
        output_dir
    )

    print("\n------ Eye-to-hand calibration ------")

    T_base_cam_left = calibrate_eye_to_hand(
        handeye_samples,
        R_target2cam,
        t_target2cam
    )

    print("T_base_cam_left = ^B T_Cleft, unit mm:")
    print(T_base_cam_left)
    print("t_base_cam_left mm:")
    print(T_base_cam_left[:3, 3].reshape(3))

    print("\n------ Compute right camera pose in robot base ------")

    # OpenCV stereoCalibrate 通常满足：
    # X_right = R_left_to_right * X_left + T_left_to_right
    # 即：
    # T_right_left = ^Cright T_Cleft
    #
    # 所以：
    # T_left_right = inverse(T_right_left) = ^Cleft T_Cright
    # T_base_cam_right = ^B T_Cleft * ^Cleft T_Cright
    T_right_left = make_T(R_left_to_right, T_left_to_right)
    T_left_right = invert_T(T_right_left)

    T_base_cam_right = T_base_cam_left @ T_left_right

    print("T_base_cam_right = ^B T_Cright, unit mm:")
    print(T_base_cam_right)
    print("t_base_cam_right mm:")
    print(T_base_cam_right[:3, 3].reshape(3))

    print("\n------ Evaluate hand-eye consistency ------")

    consistency = evaluate_handeye(handeye_samples, T_base_cam_left)

    for k, v in consistency.items():
        if k != "T_ee_target_first_sample":
            print(k, ":", v)

    result = {
        "description": "Stereo camera eye-to-hand calibration result. Unit: mm.",
        "config": {
            "dataset_root": DATASET_ROOT,
            "chessboard_inner_corners_cols_rows": list(CHESSBOARD_SIZE),
            "square_size_mm": SQUARE_SIZE_MM,
            "robot_pose_unit_in_yaml": ROBOT_POSE_UNIT,
            "image_size_width_height": list(image_size),
            "valid_stereo_samples": len(samples),
            "valid_handeye_samples": len(handeye_samples),
        },
        "left_camera": {
            "calibrateCamera_rms_px": float(ret_left),
            "computed_reprojection_rms_px": float(left_rms),
            "camera_matrix": mat_to_list(K_left),
            "dist_coeffs": mat_to_list(dist_left),
        },
        "right_camera": {
            "calibrateCamera_rms_px": float(ret_right),
            "computed_reprojection_rms_px": float(right_rms),
            "camera_matrix": mat_to_list(K_right),
            "dist_coeffs": mat_to_list(dist_right),
        },
        "stereo": {
            "stereo_rms_px": float(ret_stereo),
            "note": "OpenCV convention: X_right = R_left_to_right * X_left + T_left_to_right",
            "R_left_to_right": mat_to_list(R_left_to_right),
            "T_left_to_right_mm": mat_to_list(T_left_to_right),
            "T_right_left": mat_to_list(T_right_left),
            "T_left_right": mat_to_list(T_left_right),
            "essential_matrix": mat_to_list(E),
            "fundamental_matrix": mat_to_list(F),
        },
        "hand_eye_eye_to_hand": {
            "camera_used": "left",
            "result_semantic": "T_base_cam_left means ^Base T_CameraLeft. It transforms points from left camera frame to robot base frame.",
            "T_base_cam_left": mat_to_list(T_base_cam_left),
            "R_base_cam_left": mat_to_list(T_base_cam_left[:3, :3]),
            "t_base_cam_left_mm": mat_to_list(T_base_cam_left[:3, 3:4]),
            "T_base_cam_right": mat_to_list(T_base_cam_right),
            "R_base_cam_right": mat_to_list(T_base_cam_right[:3, :3]),
            "t_base_cam_right_mm": mat_to_list(T_base_cam_right[:3, 3:4]),
            "consistency_check": consistency,
        },
        "samples_used": [s["name"] for s in handeye_samples],
    }

    # result_path = os.path.join(output_dir, "stereo_eye_to_hand_result.yaml")
    result_path = os.path.join(output_dir, f"stereo_eye_to_hand_result_{HAND_EYE_METHOD_NAME}.yaml")

    with open(result_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(result, f, allow_unicode=True, sort_keys=False)

    print("\n------ Done ------")
    print("Result saved to:")
    print(result_path)
    print("\nAxes visualization saved to:")
    # print(os.path.join(output_dir, "axes_left"))
    print(os.path.join(output_dir, f"axes_left_{HAND_EYE_METHOD_NAME}"))


if __name__ == "__main__":
    main()