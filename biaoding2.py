# -*- coding:utf-8 -*-
import os
import json
import cv2
import numpy as np
import argparse


class StereoCameraCharucoCalibration(object):
    def __init__(self, squares_x, squares_y, square_length_mm, marker_length_mm):
        """
        squares_x: 棋盘横向格子数
        squares_y: 棋盘纵向格子数
        square_length_mm: 黑白格边长，单位 mm
        marker_length_mm: aruco marker 边长，单位 mm
        """
        self.squares_x = squares_x
        self.squares_y = squares_y
        self.square_length = square_length_mm / 1000.0   # mm -> m
        self.marker_length = marker_length_mm / 1000.0   # mm -> m

        self.criteria_stereo = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            100,
            1e-5
        )

        # 你的板子是 DICT_4X4
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

        # OpenCV 新版 / 旧版兼容写法
        if hasattr(cv2.aruco, "CharucoBoard"):
            self.board = cv2.aruco.CharucoBoard(
                (self.squares_x, self.squares_y),
                self.square_length,
                self.marker_length,
                self.aruco_dict
            )
        else:
            self.board = cv2.aruco.CharucoBoard_create(
                self.squares_x,
                self.squares_y,
                self.square_length,
                self.marker_length,
                self.aruco_dict
            )

        # detector parameters
        if hasattr(cv2.aruco, "DetectorParameters"):
            self.detector_params = cv2.aruco.DetectorParameters()
        else:
            self.detector_params = cv2.aruco.DetectorParameters_create()

    def detect_charuco(self, img):
        """
        检测单张图中的 charuco 角点
        返回:
            ok, charuco_corners, charuco_ids, gray_shape
        """
        if img is None:
            return False, None, None, None

        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()

        # 兼容不同 OpenCV 版本
        if hasattr(cv2.aruco, "ArucoDetector"):
            detector = cv2.aruco.ArucoDetector(self.aruco_dict, self.detector_params)
            marker_corners, marker_ids, _ = detector.detectMarkers(gray)
        else:
            marker_corners, marker_ids, _ = cv2.aruco.detectMarkers(
                gray, self.aruco_dict, parameters=self.detector_params
            )

        if marker_ids is None or len(marker_ids) == 0:
            return False, None, None, gray.shape[::-1]

        ret, charuco_corners, charuco_ids = cv2.aruco.interpolateCornersCharuco(
            marker_corners, marker_ids, gray, self.board
        )

        if charuco_ids is None or charuco_corners is None:
            return False, None, None, gray.shape[::-1]

        # 至少 6 个角点更稳
        if len(charuco_ids) < 6:
            return False, None, None, gray.shape[::-1]

        return True, charuco_corners, charuco_ids, gray.shape[::-1]

    def stereo_calibration(self, file_L, file_R):
        """
        双目标定：
        1. 左右各自做 Charuco 单目标定
        2. 用左右共同角点做 stereoCalibrate
        """
        if len(file_L) == 0 or len(file_R) == 0:
            raise ValueError("左右图像列表为空，请检查图片路径。")

        if len(file_L) != len(file_R):
            print(f"[WARN] 左右图数量不同: left={len(file_L)}, right={len(file_R)}，将按最小数量配对。")

        n = min(len(file_L), len(file_R))

        all_charuco_corners_L = []
        all_charuco_ids_L = []
        all_charuco_corners_R = []
        all_charuco_ids_R = []

        paired_corners_L = []
        paired_ids_L = []
        paired_corners_R = []
        paired_ids_R = []

        image_size = None
        valid_count = 0

        print("开始检测 ChArUco 角点...")

        for i in range(n):
            imgL = cv2.imread(file_L[i])
            imgR = cv2.imread(file_R[i])

            okL, cornersL, idsL, sizeL = self.detect_charuco(imgL)
            okR, cornersR, idsR, sizeR = self.detect_charuco(imgR)

            if image_size is None and sizeL is not None:
                image_size = sizeL

            if not okL or not okR:
                print(f"[Skip] 第 {i+1} 组图像未同时检测到足够 ChArUco 角点")
                continue

            all_charuco_corners_L.append(cornersL)
            all_charuco_ids_L.append(idsL)
            all_charuco_corners_R.append(cornersR)
            all_charuco_ids_R.append(idsR)

            paired_corners_L.append(cornersL)
            paired_ids_L.append(idsL)
            paired_corners_R.append(cornersR)
            paired_ids_R.append(idsR)

            valid_count += 1
            print(f"[OK] 第 {i+1} 组图像有效，左角点={len(idsL)}，右角点={len(idsR)}")

        if valid_count < 5:
            raise ValueError(f"有效双目图像太少，仅 {valid_count} 组，建议至少 10~15 组。")

        print(f"\n有效双目图像组数: {valid_count}")

        print("\n开始左相机单目标定...")
        retL, K1, D1, _, _ = cv2.aruco.calibrateCameraCharuco(
            all_charuco_corners_L,
            all_charuco_ids_L,
            self.board,
            image_size,
            None,
            None
        )
        print(f"左相机重投影误差: {retL}")

        print("\n开始右相机单目标定...")
        retR, K2, D2, _, _ = cv2.aruco.calibrateCameraCharuco(
            all_charuco_corners_R,
            all_charuco_ids_R,
            self.board,
            image_size,
            None,
            None
        )
        print(f"右相机重投影误差: {retR}")

        # 为 stereoCalibrate 构造对应的 object points / image points
        objpoints = []
        imgpointsL = []
        imgpointsR = []

        chessboard_corners_3d = self.board.getChessboardCorners()

        print("\n开始构造双目标定对应点...")
        used_stereo_pairs = 0

        for cornersL, idsL, cornersR, idsR in zip(
            paired_corners_L, paired_ids_L, paired_corners_R, paired_ids_R
        ):
            idsL_flat = idsL.flatten()
            idsR_flat = idsR.flatten()

            common_ids = np.intersect1d(idsL_flat, idsR_flat)

            if len(common_ids) < 6:
                continue

            objp = []
            imgL_pts = []
            imgR_pts = []

            for cid in common_ids:
                idxL = np.where(idsL_flat == cid)[0][0]
                idxR = np.where(idsR_flat == cid)[0][0]

                objp.append(chessboard_corners_3d[cid])
                imgL_pts.append(cornersL[idxL][0])
                imgR_pts.append(cornersR[idxR][0])

            objp = np.asarray(objp, dtype=np.float32)
            imgL_pts = np.asarray(imgL_pts, dtype=np.float32).reshape(-1, 1, 2)
            imgR_pts = np.asarray(imgR_pts, dtype=np.float32).reshape(-1, 1, 2)

            objpoints.append(objp)
            imgpointsL.append(imgL_pts)
            imgpointsR.append(imgR_pts)

            used_stereo_pairs += 1

        if used_stereo_pairs < 5:
            raise ValueError(f"可用于双目标定的公共角点图像组太少，仅 {used_stereo_pairs} 组。")

        print(f"可用于 stereoCalibrate 的图像组数: {used_stereo_pairs}")

        flags = cv2.CALIB_FIX_INTRINSIC

        print("\n开始双目标定...")
        retS, K1, D1, K2, D2, R, T, E, F = cv2.stereoCalibrate(
            objpoints,
            imgpointsL,
            imgpointsR,
            K1,
            D1,
            K2,
            D2,
            image_size,
            criteria=self.criteria_stereo,
            flags=flags
        )
        print(f"双目标定重投影误差: {retS}")

        return image_size, K1, D1, K2, D2, R, T, E, F

    def getRectifyTransform(self, width, height, K1, D1, K2, D2, R, T):
        R_l, R_r, P_l, P_r, Q, roi_left, roi_right = cv2.stereoRectify(
            K1, D1, K2, D2,
            (width, height),
            R, T,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0
        )

        map_lx, map_ly = cv2.initUndistortRectifyMap(
            K1, D1, R_l, P_l, (width, height), cv2.CV_32FC1
        )
        map_rx, map_ry = cv2.initUndistortRectifyMap(
            K2, D2, R_r, P_r, (width, height), cv2.CV_32FC1
        )

        return map_lx, map_ly, map_rx, map_ry, Q

    def get_rectify_img(self, imgL, imgR, map_lx, map_ly, map_rx, map_ry):
        rec_img_L = cv2.remap(imgL, map_lx, map_ly, cv2.INTER_LINEAR)
        rec_img_R = cv2.remap(imgR, map_rx, map_ry, cv2.INTER_LINEAR)
        return rec_img_L, rec_img_R

    def draw_line(self, rec_img_L, rec_img_R):
        width = max(rec_img_L.shape[1], rec_img_R.shape[1])
        height = max(rec_img_L.shape[0], rec_img_R.shape[0])

        if len(rec_img_L.shape) == 2:
            rec_img_L = cv2.cvtColor(rec_img_L, cv2.COLOR_GRAY2BGR)
        if len(rec_img_R.shape) == 2:
            rec_img_R = cv2.cvtColor(rec_img_R, cv2.COLOR_GRAY2BGR)

        output = np.zeros((height, width * 2, 3), dtype=np.uint8)
        output[0:rec_img_L.shape[0], 0:rec_img_L.shape[1]] = rec_img_L
        output[0:rec_img_R.shape[0], rec_img_L.shape[1]:rec_img_L.shape[1] + rec_img_R.shape[1]] = rec_img_R

        line_interval = 50
        for k in range(height // line_interval):
            y = line_interval * (k + 1)
            cv2.line(output, (0, y), (2 * width, y), (0, 255, 0), 1, cv2.LINE_AA)

        return output


def get_parser():
    parser = argparse.ArgumentParser(description='ChArUco stereo calibration')
    parser.add_argument('--squares_x', type=int, default=10, help='charuco board squares x')
    parser.add_argument('--squares_y', type=int, default=7, help='charuco board squares y')
    parser.add_argument('--square_length', type=float, default=39.76, help='checker size in mm')
    parser.add_argument('--marker_length', type=float, default=42.71, help='marker size in mm')
    parser.add_argument('--image_dir', type=str, default='data/calibration/', help='images root path')
    parser.add_argument('--save_dir', type=str, default='data/config/', help='path to save file')
    parser.add_argument('--file_name', type=str, default='camera_params', help='camera params save file')
    parser.add_argument('--preview_index', type=int, default=0, help='which image pair to preview rectify result')
    return parser


def get_file(path):
    img_path = []
    for root, dirs, files in os.walk(path):
        for file in sorted(files):
            lower = file.lower()
            if lower.endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                img_path.append(os.path.join(root, file))
    return sorted(img_path)


if __name__ == "__main__":
    args = get_parser().parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    file_L = get_file(os.path.join(args.image_dir, 'left'))
    file_R = get_file(os.path.join(args.image_dir, 'right'))

    print("file_L:", len(file_L))
    print("file_R:", len(file_R))

    if len(file_L) == 0 or len(file_R) == 0:
        raise ValueError("未找到左右图像，请检查 data/calibration/left 和 data/calibration/right")

    calibration = StereoCameraCharucoCalibration(
        args.squares_x,
        args.squares_y,
        args.square_length,
        args.marker_length
    )

    image_size, left_K, left_D, right_K, right_D, R, T, E, F = calibration.stereo_calibration(file_L, file_R)

    width, height = image_size
    map_lx, map_ly, map_rx, map_ry, Q = calibration.getRectifyTransform(
        width, height, left_K, left_D, right_K, right_D, R, T
    )

    preview_index = min(args.preview_index, len(file_L) - 1, len(file_R) - 1)
    imgL = cv2.imread(file_L[preview_index])
    imgR = cv2.imread(file_R[preview_index])

    rec_img_L, rec_img_R = calibration.get_rectify_img(imgL, imgR, map_lx, map_ly, map_rx, map_ry)
    img_show = calibration.draw_line(rec_img_L, rec_img_R)

    preview_path = os.path.join(args.save_dir, "rectify_preview.jpg")
    cv2.imwrite(preview_path, img_show)
    print(f"校正效果预览已保存: {preview_path}")

    params_dict = {
        'size': [width, height],
        'K1': left_K.tolist(),
        'D1': left_D.tolist(),
        'K2': right_K.tolist(),
        'D2': right_D.tolist(),
        'map_lx': map_lx.tolist(),
        'map_ly': map_ly.tolist(),
        'map_rx': map_rx.tolist(),
        'map_ry': map_ry.tolist(),
        'R': R.tolist(),
        'T': T.tolist(),
        'E': E.tolist(),
        'F': F.tolist(),
        'Q': Q.tolist(),
        'board': {
            'type': 'charuco',
            'squares_x': args.squares_x,
            'squares_y': args.squares_y,
            'square_length_mm': args.square_length,
            'marker_length_mm': args.marker_length,
            'dictionary': 'DICT_4X4_50'
        }
    }

    file_path = os.path.join(args.save_dir, args.file_name + ".json")
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(params_dict, f, indent=2)

    print(f"参数已保存到: {file_path}")
    print("ALL Make Done!")