#关于角点增强
# 提高角点检测精度
# criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
# corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
#这里角点增强部分代码是必须要加的，如果不加的话误差会有好几厘米的误差，所以是必须要有的

import cv2
import numpy as np
import matplotlib
import glob
import pandas as pd
matplotlib.use('TkAgg')
import os
import transforms3d
# from scipy.spatial.transform import Rotation as R1


# 将机械臂末端的姿态向量转换为旋转矩阵和位移向量
def pose_vectors_to_end2base_transforms(pose_vectors):
    R_end2bases = []
    t_end2bases = []
    for pose_vector in pose_vectors:
        R_end2base = euler_to_rotation_matrix(pose_vector[3], pose_vector[4], pose_vector[5])
        t_end2base = pose_vector[:3]  # 位移向量
        R_end2bases.append(R_end2base)
        t_end2bases.append(t_end2base)
    return R_end2bases, t_end2bases

# def pose_vectors_to_end2base_transforms(pose_vectors):
#     R_end2bases = []
#     t_end2bases = []
#     # for pose_vector in pose_vectors:
#     R_end2base = euler_to_rotation_matrix(pose_vectors[3], pose_vectors[4], pose_vectors[5])
#     t_end2base = pose_vectors[:3]  # 位移向量
#     R_end2bases.append(R_end2base)
#     t_end2bases.append(t_end2base)
#
#     return R_end2bases, t_end2bases

# 欧拉角转换为旋转矩阵
def euler_to_rotation_matrix(rx, ry, rz, unit='deg'):
    if unit == 'deg':
        rx, ry, rz = np.radians([rx, ry, rz])
    Rx = transforms3d.axangles.axangle2mat([1, 0, 0], rx)
    Ry = transforms3d.axangles.axangle2mat([0, 1, 0], ry)
    Rz = transforms3d.axangles.axangle2mat([0, 0, 1], rz)
    return np.dot(Rz, np.dot(Ry, Rx))


# 设置棋盘格规格（内角点的数量）- 根据您的标定板调整
chessboard_size = (11, 8)  # 示例：11x8 内角点
# 3D 世界坐标的点准备（标定板的真实物理尺寸）
square_size = 30  # 每个格子的边长（毫米）- 根据实际标定板调整
# 生成棋盘格标定板在物体坐标系中的三维坐标点
objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:chessboard_size[0],0:chessboard_size[1]].T.reshape(-1, 2) * square_size

# 储存所有图片的3D点和2D点
objpoints = []  # 3D 点 (真实世界空间坐标)
imgpoints = []  # 2D 点 (图像平面中的点)

robot_poses_R = []  # 旋转矩阵  R_basetoworld
robot_poses_t = []  # 平移向量  T_basetoworld

camera_poses_R = []  # 相机的旋转矩阵  R_boardtocamera
camera_poses_t = []  # 相机的平移向量  T_boardtocamera



def draw_axes(img, camera_matrix, dist_coeffs, rvec, tvec, axis_length=0.15, origin=[0, 0, 0]):
    """
    在图像中绘制标定板的中心点和 X、Y、Z 轴。
    :param img: 要绘制的图像
    :param camera_matrix: 相机内参矩阵
    :param dist_coeffs: 畸变系数
    :param rvec: 相机相对于标定板的旋转向量
    :param tvec: 相机相对于标定板的平移向量
    :param axis_length: 坐标轴的长度（单位：米）
    :return: 绘制了坐标轴的图像
    """
    # 定义坐标轴的3D点
    axis_points_3d = np.float32([origin, [axis_length, origin[1], origin[2]],
                                 [origin[0], axis_length, origin[2]], [origin[0], origin[1], axis_length]]).reshape(-1,3)

    # 使用 cv2.projectPoints 将 3D 坐标投影到 2D 图像平面
    axis_points_2d, _ = cv2.projectPoints(
        axis_points_3d, rvec, tvec, camera_matrix, dist_coeffs)

    # 提取 2D 点并转换为整数类型
    origin_pt = tuple(map(int, axis_points_2d[0].ravel()))  # 原点
    x_axis = tuple(map(int, axis_points_2d[1].ravel()))  # X 轴
    y_axis = tuple(map(int, axis_points_2d[2].ravel()))  # Y 轴
    z_axis = tuple(map(int, axis_points_2d[3].ravel()))  # Z 轴

    # 绘制中心点（原点）
    cv2.circle(img, origin_pt, 5, (0, 0, 255), -1)  # 红色圆圈表示原点

    # 绘制 X 轴 (蓝色)
    cv2.line(img, origin_pt, x_axis, (255, 0, 0), 2)
    # 绘制 Y 轴 (绿色)
    cv2.line(img, origin_pt, y_axis, (0, 255, 0), 2)
    # 绘制 Z 轴 (红色)
    cv2.line(img, origin_pt, z_axis, (0, 0, 255), 2)

    return img


print('------Perform camera calibration------')

# 假设图片存储在一个文件夹中
# image_folder = "D:\\pythonproject\\dobot_nova5\\data\\images"  # 替换为实际图片文件夹路径
# # image_files = sorted([f for f in os.listdir(image_folder) if f.endswith('.jpg') or f.endswith('.png')])image_files = glob.glob(r'C:\Users\Monica\OneDrive\Desktop\danmu\*.jpg')
# image_files = sorted([f for f in os.listdir(image_folder) if f.endswith('.jpg') or f.endswith('.bmp')])
image_files = glob.glob(r'd:\天大\handeye\captured_images\*.jpg')  # 修改为您的图像文件夹路径

# file_path = 'D:\pythonproject\dobot_nova5\data\pose2.xlsx'
# if not os.path.exists(file_path):
#     raise FileNotFoundError(f"文件未找到: {file_path}")
#
# pose_df = pd.read_excel(file_path)
# pose_vectors = pose_df.values
# pose_vectors = []
# pose_vectors1 = [-115.1176, -586.754 ,  709.3461 ,-112.2573   ,-1.3915 , 179.3927]
# pose_vectors2 = [-157.7125 ,-551.5638 , 717.2368 ,-112.0441 , -18.0087 ,-178.1991]
# pose_vectors3 = [-132.9652 ,-548.0869 , 738.558 , -114.1168,  -40.1204 ,-166.7877]
# pose_vectors4 = [ -44.1654, -618.2169 , 698.1174 ,-117.452 ,   28.4488 , 171.0748]
# pose_vectors5 = [ -54.2562 ,-622.5588 , 693.92 ,  -116.014  ,  12.7801 , 177.7329]
# pose_vectors6 = [-107.9844, -600.8645 , 745.5281 ,-111.1238 , -15.0525 ,-171.5014]
# pose_vectors7 = [-125.0529, -661.6399 , 678.5452, -116.9999 , -14.5823, -170.4683]
# pose_vectors8 = [-142.4129, -661.3999 , 678.7051 ,-108.3144 , -29.1277 ,-177.0452]
# pose_vectors9 = [ -75.508,  -676.0192 , 674.4977, -130.1017,   -1.7866,  176.2169]
# pose_vectors10 = [-110.09,   -678.0192 , 566.1777,  -90.6681,  -15.0462,  177.633 ]
# pose_vectors11 = [-121.2101, -675.4544 , 523.5378,  -67.4773,  -23.3896,  160.7728]
# pose_vectors12 = [-131.81,   -644.3616 , 562.0978,  -73.6237,  -49.7761 , 166.3519]
# pose_vectors.append(pose_vectors1)
# pose_vectors.append(pose_vectors2)
# pose_vectors.append(pose_vectors3)
# pose_vectors.append(pose_vectors4)
# pose_vectors.append(pose_vectors5)
# pose_vectors.append(pose_vectors6)
# pose_vectors.append(pose_vectors7)
# pose_vectors.append(pose_vectors8)
# pose_vectors.append(pose_vectors9)
# pose_vectors.append(pose_vectors10)
# pose_vectors.append(pose_vectors11)
# pose_vectors.append(pose_vectors12)

file_path = r'd:\天大\handeye\data\pose.xlsx'  # 修改为您的机器人姿态数据 Excel 文件路径
if not os.path.exists(file_path):
    raise FileNotFoundError(f"文件未找到: {file_path}")

pose_df = pd.read_excel(file_path)
pose_vectors = pose_df.values

for i, img_file in enumerate(image_files):
    # 读取图片
    # img_path = os.path.join(image_folder, img_file)
    img = cv2.imread(img_file)
    print('i:',i)

    if img is None:
        print(f"Error: Could not read image ")
        continue

    # 转换为灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 找到棋盘格的角点
    ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)

    # 如果找到角点，添加到点集
    if ret:
        print(f"Found chessboard in {img_file}")
        objpoints.append(objp.copy())

        # 提高角点检测精度
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners_refined)

        # 在图像上绘制角点
        img_draw = img.copy()
        cv2.drawChessboardCorners(img_draw, chessboard_size, corners_refined, ret)

        # 显示带角点的图像
        cv2.imshow(f"Chessboard Corners {i + 1}", img_draw)
        cv2.waitKey(500)  # 显示0.5秒
    else:
        print(f"Warning: Chessboard not found in {img_file}")

# 关闭所有OpenCV窗口
cv2.destroyAllWindows()

# 检查是否有足够的点进行标定
if len(objpoints) < 3:
    print("Error: Insufficient images with detected chessboards for calibration")
    exit()

# 进行相机标定
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
    objpoints, imgpoints, gray.shape[::-1], None, None)

# 计算标定的误差
total_error = 0
errors = []
for i in range(len(objpoints)):
    # 将三维物体点转换为相机坐标系下的二维图像点
    projected_imgpoints, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)

    # 计算误差
    error = cv2.norm(imgpoints[i], projected_imgpoints, cv2.NORM_L2) / len(projected_imgpoints)
    errors.append(error)
    total_error += error

# 计算平均误差
mean_error = total_error / len(objpoints)

# 打印每幅图像的误差
for i, error in enumerate(errors):
    print(f"图像 {i + 1} 的误差: {error}")

# 打印平均误差
print(f"所有图像的平均误差: {mean_error}")

# 打印相机内参和畸变系数
print("Camera Matrix:\n", mtx)
print("Distortion Coefficients:\n", dist)
print('Camera calibration done')

print('------Perform hand-eye calibration------')

# 重新遍历图片进行手眼标定
for i, img_file in enumerate(image_files):
    # 读取图片
    # img_path = os.path.join(image_folder, img_file)
    img = cv2.imread(img_file)

    if img is None:
        print(f"Error: Could not read image")
        continue

    # 转换为灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 找到棋盘格的角点
    ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)

    # 如果找到角点
    if ret:
        # 提高角点检测精度
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)

        # 使用 solvePnP 获取旋转向量和平移向量
        ret, rvec, tvec = cv2.solvePnP(objp, corners_refined, mtx, dist)

        # 将 rvec 转换为旋转矩阵
        R, _ = cv2.Rodrigues(rvec)
        camera_tvec_matrix = tvec.ravel()



        # 检查是否有对应的机器人姿态数据
        if i < len(pose_vectors):
            # # 获取机器人姿态数据
            # robot_pose = targetPos[i]
            # position = robot_pose[:3]  # 位置 [x, y, z]
            # orientation = robot_pose[3:]  # 四元数 [qx, qy, qz, qw]
            # # 将四元数转换为旋转矩阵
            # # robot_rotation_matrix = quaternion_to_rotation_matrix(orientation)
            # rotation = R1.from_quat(orientation)
            # robot_rotation_matrix = rotation.as_matrix()
            # # 平移向量
            # robot_tvec_matrix = np.array(position)
            # vectors = pose_vectors[i]
            # robot_rotation_matrix, robot_tvec_matrix = pose_vectors_to_end2base_transforms(vectors)

            # 加入到手眼标定数据
            # robot_poses_R.append(robot_rotation_matrix)
            # robot_poses_t.append(robot_tvec_matrix)
            camera_poses_R.append(R)
            camera_poses_t.append(camera_tvec_matrix)

            # 在图像上绘制坐标系
            img_axes = img.copy()
            img_axes = draw_axes(img_axes, mtx, dist, rvec, tvec, 0.2 * 7)

            # 显示带坐标系的图像
            cv2.imshow(f"Hand-Eye Calibration {i + 1}", img_axes)
            # cv2.waitKey(3000)  # 显示0.5秒
            cv2.waitKey(1000)

            print(f"Added data for image {i + 1}")
        else:
            print(f"Warning: No robot pose available for image {i + 1}")
    else:
        print(f"Warning: Chessboard not found in {img_file}")

# 关闭所有OpenCV窗口
cv2.destroyAllWindows()



robot_poses_R, robot_poses_t = pose_vectors_to_end2base_transforms(pose_vectors)
# R_end2bases, t_end2bases = pose_vectors_to_end2base_transforms(pose_vectors)
# print('R_end2bases',robot_poses_R)
# print('t_end2bases',robot_poses_t)

# 在调用 calibrateHandEye 之前添加以下代码

# 确保所有数据都是正确的格式
def ensure_correct_format(poses_R, poses_t):
    # 确保旋转矩阵是 3×3 的 NumPy 数组
    poses_R_corrected = []
    for R in poses_R:
        if not isinstance(R, np.ndarray):
            R = np.array(R, dtype=np.float32)
        if R.shape != (3, 3):
            R = R.reshape(3, 3)
        poses_R_corrected.append(R.astype(np.float32))

    # 确保平移向量是 3×1 的 NumPy 数组
    poses_t_corrected = []
    for t in poses_t:
        if not isinstance(t, np.ndarray):
            t = np.array(t, dtype=np.float32)
        if len(t.shape) == 1:
            t = t.reshape(3, 1)
        poses_t_corrected.append(t.astype(np.float32))

    return poses_R_corrected, poses_t_corrected


# 转换数据格式
robot_poses_R, robot_poses_t = ensure_correct_format(robot_poses_R, robot_poses_t)
# camera_poses_R, camera_poses_t = ensure_correct_format(camera_poses_R, camera_poses_t)


# 检查是否有足够的数据进行手眼标定
if len(robot_poses_R) < 3:
    print("Error: Insufficient data for hand-eye calibration")
    exit()

print(f"Using {len(robot_poses_R)} poses for hand-eye calibration")

# 进行手眼标定
print("开始手眼标定...")
R_cam2end, t_cam2end = cv2.calibrateHandEye(
    robot_poses_R,
    robot_poses_t,
    camera_poses_R,
    camera_poses_t,
    method=cv2.CALIB_HAND_EYE_TSAI
)

print("相机到基座的旋转矩阵R_cam2base：\n", R_cam2end)
print("相机到基座的平移向量t_cam2base：\n", t_cam2end)



# # 验证标定结果
# print("\n验证标定结果:")
# for i in range(len(robot_poses_R)):
#     # 理论变换: gripper2base = cam2gripper * target2cam * base2target
#     # 实际计算: gripper2base = cam2gripper * (camera_pose)^{-1}
#     # 这里简化验证，计算重投影误差

#     # 计算理论末端位置
#     gripper_pose = R_cam2gripper @ camera_poses_R[i] + t_cam2gripper

#     # 计算位置误差
#     position_error = np.linalg.norm(robot_poses_t[i] - gripper_pose)
#     print(f"姿态 {i+1} 位置误差: {position_error:.6f} meters")

# print("\n手眼标定完成!")


