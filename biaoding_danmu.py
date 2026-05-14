# -*- coding:utf-8 -*-
import os
import cv2
import json
import numpy as np


class Mono_Camera_Calibration(object):
    def __init__(self, width, height, lattice):
        self.width = width
        self.height = height
        self.lattice = lattice

        self.criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30,
            0.001
        )

    def mono_calibration(self, files):
        objp = np.zeros((self.width * self.height, 3), np.float32)
        objp[:, :2] = np.mgrid[
            0:self.width,
            0:self.height
        ].T.reshape(-1, 2)

        objp *= self.lattice

        objpoints = []
        imgpoints = []

        image_size = None

        for img_path in files:
            img = cv2.imread(img_path)

            if img is None:
                print("[跳过]", img_path)
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            if image_size is None:
                image_size = gray.shape[::-1]

            ret, corners = cv2.findChessboardCorners(
                gray,
                (self.width, self.height),
                cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FILTER_QUADS
            )

            if ret:
                print("[成功]", img_path)

                cv2.cornerSubPix(
                    gray,
                    corners,
                    (11, 11),
                    (-1, -1),
                    self.criteria
                )

                objpoints.append(objp)
                imgpoints.append(corners)

                vis = img.copy()
                cv2.drawChessboardCorners(
                    vis,
                    (self.width, self.height),
                    corners,
                    ret
                )

                cv2.imshow("corners", vis)
                cv2.waitKey(200)

            else:
                print("[失败]", img_path)

        cv2.destroyAllWindows()

        if len(objpoints) < 5:
            raise RuntimeError("有效图片太少，至少需要10张以上")

        ret, K, D, rvecs, tvecs = cv2.calibrateCamera(
            objpoints,
            imgpoints,
            image_size,
            None,
            None
        )

        # 重投影误差
        total_error = 0
        for i in range(len(objpoints)):
            imgpoints2, _ = cv2.projectPoints(
                objpoints[i],
                rvecs[i],
                tvecs[i],
                K,
                D
            )

            error = cv2.norm(
                imgpoints[i],
                imgpoints2,
                cv2.NORM_L2
            ) / len(imgpoints2)

            total_error += error

        mean_error = total_error / len(objpoints)

        return K, D, rvecs, tvecs, ret, mean_error, image_size

    def get_undistort_map(self, width, height, K, D):
        new_K, roi = cv2.getOptimalNewCameraMatrix(
            K, D, (width, height), 1, (width, height)
        )

        map_x, map_y = cv2.initUndistortRectifyMap(
            K, D, None, new_K, (width, height), cv2.CV_32FC1
        )

        return new_K, map_x, map_y, roi

    def undistort_img(self, img, map_x, map_y):
        return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR)


def get_files(path):
    files = []
    for root, _, fs in os.walk(path):
        for f in fs:
            if f.lower().endswith((".jpg", ".png", ".jpeg", ".bmp")):
                files.append(os.path.join(root, f))
    files.sort()
    return files


if __name__ == "__main__":

    # =========================
    # ✅ 这里直接改参数
    # =========================

    CHESSBOARD_WIDTH = 11   # 内角点
    CHESSBOARD_HEIGHT = 8
    SQUARE_SIZE = 30        # mm

    IMAGE_DIR = "./data/calibration1/mono/"
    SAVE_DIR = "./data/config1/"
    SAVE_NAME = "mono_camera_params.json"

    # =========================

    os.makedirs(SAVE_DIR, exist_ok=True)

    files = get_files(IMAGE_DIR)
    print("图片数量:", len(files))

    if len(files) == 0:
        raise RuntimeError("没有图片")

    img = cv2.imread(files[0])
    h, w = img.shape[:2]

    calib = Mono_Camera_Calibration(
        CHESSBOARD_WIDTH,
        CHESSBOARD_HEIGHT,
        SQUARE_SIZE
    )

    K, D, rvecs, tvecs, rms, mean_error, image_size = calib.mono_calibration(files)

    new_K, map_x, map_y, roi = calib.get_undistort_map(w, h, K, D)

    # 测试去畸变
    undist = calib.undistort_img(img, map_x, map_y)

    cv2.imshow("original", img)
    cv2.imshow("undistorted", undist)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # =========================
    # 保存参数
    # =========================

    params = {
        "size": [w, h],
        "K": K.tolist(),
        "D": D.tolist(),
        "new_K": new_K.tolist(),
        "map_x": map_x.tolist(),
        "map_y": map_y.tolist(),
        "roi": list(roi),
        "rms": float(rms),
        "mean_error": float(mean_error),
        "rvecs": [r.tolist() for r in rvecs],
        "tvecs": [t.tolist() for t in tvecs]
    }

    save_path = os.path.join(SAVE_DIR, SAVE_NAME)

    with open(save_path, "w") as f:
        json.dump(params, f, indent=1)

    print("\n===== 标定完成 =====")
    print("K =\n", K)
    print("D =\n", D)
    print("RMS =", rms)
    print("Mean Error =", mean_error)
    print("保存路径:", save_path)