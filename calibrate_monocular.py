import cv2
import numpy as np
import glob
import os

# 请根据你的棋盘实际内角点数量修改
chessboard_size = (11, 8)
# 请根据你的棋盘方格实际大小修改（单位：毫米）
square_size = 30

# 这里修改为你的棋盘照片目录
image_pattern = r'C:\Users\Monica\OneDrive\Desktop\danmu\*.jpg'
# 保存相机参数文件路径
output_file = r'C:\Users\Monica\OneDrive\Desktop\danmu\camera_calib.npz'
# 是否显示检测到的棋盘角点窗口（无 GUI 环境请保留 False）
show_images = False

# 生成棋盘格世界坐标点
objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2) * square_size

objpoints = []  # 3D 点
imgpoints = []  # 2D 点


def save_camera_parameters(path, camera_matrix, dist_coeffs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, camera_matrix=camera_matrix, dist_coeffs=dist_coeffs)
    print(f"Saved camera parameters to: {path}")


if __name__ == '__main__':
    image_files = sorted(glob.glob(image_pattern))

    if len(image_files) == 0:
        raise FileNotFoundError(f"No images found for pattern: {image_pattern}")

    print(f"Found {len(image_files)} images for calibration")

    for idx, image_file in enumerate(image_files, start=1):
        img = cv2.imread(image_file)
        if img is None:
            print(f"Warning: cannot read image {image_file}")
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)

        if not ret:
            print(f"Warning: chessboard not found in {image_file}")
            continue

        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        objpoints.append(objp.copy())
        imgpoints.append(corners_refined)

        if show_images:
            cv2.drawChessboardCorners(img, chessboard_size, corners_refined, ret)
            cv2.imshow(f"Chessboard {idx}", img)
            cv2.waitKey(500)
            cv2.destroyWindow(f"Chessboard {idx}")

    if show_images:
        cv2.destroyAllWindows()

    if len(objpoints) < 3:
        raise RuntimeError("Insufficient valid chessboard detections for calibration")

    image_size = gray.shape[::-1]
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, image_size, None, None)

    if not ret:
        raise RuntimeError("Camera calibration failed")

    total_error = 0
    for i in range(len(objpoints)):
        projected, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
        error = cv2.norm(imgpoints[i], projected, cv2.NORM_L2) / len(projected)
        total_error += error

    mean_error = total_error / len(objpoints)

    print("Camera matrix:\n", camera_matrix)
    print("Distortion coefficients:\n", dist_coeffs.ravel())
    print(f"Mean reprojection error: {mean_error:.6f}")

    save_camera_parameters(output_file, camera_matrix, dist_coeffs)
