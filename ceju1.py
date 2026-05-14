import cv2
import numpy as np
import time
import math
import json

combined_image = None


def measure_chessboard_corners(imageL, imageR, threeD, Q):
    # 只要求画面里有局部 5×4 个内角点，不需要完整 11×8 棋盘
    chessboard_size = (5, 4)

    grayL = cv2.cvtColor(imageL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(imageR, cv2.COLOR_BGR2GRAY)

    flags = (
        cv2.CALIB_CB_NORMALIZE_IMAGE |
        cv2.CALIB_CB_EXHAUSTIVE |
        cv2.CALIB_CB_ACCURACY
    )

    retL, cornersL = cv2.findChessboardCornersSB(grayL, chessboard_size, flags)
    retR, cornersR = cv2.findChessboardCornersSB(grayR, chessboard_size, flags)

    print(f"Partial chessboard detection: Left={retL}, Right={retR}")

    if not (retL and retR):
        return

    imageL_with_corners = cv2.drawChessboardCorners(
        imageL.copy(),
        chessboard_size,
        cornersL,
        retL
    )

    points3D = []
    points2D = []

    for cornerL in cornersL:
        xL, yL = cornerL.ravel()
        x = int(round(xL))
        y = int(round(yL))

        if 0 <= x < threeD.shape[1] and 0 <= y < threeD.shape[0]:
            point3D = threeD[y, x]

            if np.isfinite(point3D).all() and abs(point3D[2]) < 100000:
                points3D.append(point3D)
                points2D.append((x, y))

    if len(points3D) < 2:
        print("有效 3D 点太少，无法测距")
        return

    scale_factor = 4

    imageL_with_corners_resized = cv2.resize(
        imageL_with_corners,
        None,
        fx=scale_factor,
        fy=scale_factor,
        interpolation=cv2.INTER_LINEAR
    )

    points2D_resized = [
        (int(x * scale_factor), int(y * scale_factor))
        for x, y in points2D
    ]

    for i in range(len(points3D) - 1):
        point1 = points3D[i]
        point2 = points3D[i + 1]

        distance = np.linalg.norm(point1 - point2)

        cv2.putText(
            imageL_with_corners_resized,
            f"{distance:.2f} mm",
            points2D_resized[i],
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )

        cv2.line(
            imageL_with_corners_resized,
            points2D_resized[i],
            points2D_resized[i + 1],
            (0, 255, 0),
            2
        )

    cv2.imshow("Partial Chessboard Corners", imageL_with_corners_resized)


def onmouse_pick_points(event, x, y, flags, param):
    global combined_image

    if event == cv2.EVENT_LBUTTONDOWN:
        threeD = param

        X, Y, Z = threeD[y, x]

        if not np.isfinite([X, Y, Z]).all() or abs(Z) > 100000:
            print("该点深度无效，请换一个纹理更清楚的位置")
            return

        print('\n像素坐标 x = %d, y = %d' % (x, y))
        print(
            "世界坐标 xyz 是：",
            X / 1000.0,
            Y / 1000.0,
            Z / 1000.0,
            "m"
        )

        distance = math.sqrt(X ** 2 + Y ** 2 + Z ** 2) / 1000.0
        print("距离是：", distance, "m")

        if combined_image is not None:
            cv2.putText(
                combined_image,
                f"Depth: {distance:.2f} m",
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )

            cv2.circle(
                combined_image,
                (x, y),
                5,
                (255, 255, 255),
                -1
            )

            cv2.imshow("depth", combined_image)


# 参数设置
capNum = 1
buffer_size = 1

# 读取 JSON 文件
file_path = "./data/config1/camera_params.json"

with open(file_path, "r") as f:
    params_dict = json.load(f)

left_camera_matrix = np.array(params_dict['K1'])
right_camera_matrix = np.array(params_dict['K2'])
left_distortion = np.array(params_dict['D1'])
right_distortion = np.array(params_dict['D2'])
R = np.array(params_dict['R'])
T = np.array(params_dict['T'])
size = tuple(params_dict['size'])

print("left_camera_matrix shape:", left_camera_matrix.shape)
print("right_camera_matrix shape:", right_camera_matrix.shape)
print("left_distortion shape:", left_distortion.shape)
print("right_distortion shape:", right_distortion.shape)
print("R shape:", R.shape)
print("T shape:", T.shape)
print("size:", size)

# 立体校正
R1, R2, P1, P2, Q, validPixROI1, validPixROI2 = cv2.stereoRectify(
    left_camera_matrix,
    left_distortion,
    right_camera_matrix,
    right_distortion,
    size,
    R,
    T
)

left_map1, left_map2 = cv2.initUndistortRectifyMap(
    left_camera_matrix,
    left_distortion,
    R1,
    P1,
    size,
    cv2.CV_16SC2
)

right_map1, right_map2 = cv2.initUndistortRectifyMap(
    right_camera_matrix,
    right_distortion,
    R2,
    P2,
    size,
    cv2.CV_16SC2
)

print("Q matrix:", Q)

# 打开相机
capture = cv2.VideoCapture(capNum + cv2.CAP_DSHOW)

WIN_NAME = 'Deep disp'
cv2.namedWindow(WIN_NAME, cv2.WINDOW_AUTOSIZE)

imageWidth, imageHeight = size

print("Setting camera resolution to:", imageWidth * 2, "x", imageHeight)

capture.set(cv2.CAP_PROP_FRAME_WIDTH, imageWidth * 2)
capture.set(cv2.CAP_PROP_FRAME_HEIGHT, imageHeight)

actual_width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
actual_height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)

print("Actual resolution set:", actual_width, "x", actual_height)

if actual_width != imageWidth * 2 or actual_height != imageHeight:
    print(
        f"错误：实际分辨率 {actual_width}x{actual_height} "
        f"与设置的 {imageWidth * 2}x{imageHeight} 不符"
    )
    capture.release()
    exit()

if not capture.isOpened():
    print("Error: Could not open video capture.")
    exit()

frame_buffer = []

while True:
    t1 = time.time()

    ret, frame = capture.read()

    if not ret:
        print("无法获取相机画面")
        continue

    print("Frame shape:", frame.shape)

    if frame.shape[1] != imageWidth * 2 or frame.shape[0] != imageHeight:
        print(
            f"错误：帧尺寸 {frame.shape[1]}x{frame.shape[0]} "
            f"不符合预期 {imageWidth * 2}x{imageHeight}"
        )
        continue

    frame1 = frame[0:imageHeight, 0:imageWidth]
    frame2 = frame[0:imageHeight, imageWidth:imageWidth * 2]

    imgL = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    imgR = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    imgL = clahe.apply(imgL)
    imgR = clahe.apply(imgR)

    img1_rectified = cv2.remap(
        imgL,
        left_map1,
        left_map2,
        cv2.INTER_LINEAR
    )

    img2_rectified = cv2.remap(
        imgR,
        right_map1,
        right_map2,
        cv2.INTER_LINEAR
    )

    imageL = cv2.cvtColor(img1_rectified, cv2.COLOR_GRAY2BGR)
    imageR = cv2.cvtColor(img2_rectified, cv2.COLOR_GRAY2BGR)

    blockSize = 3
    img_channels = 3

    stereo = cv2.StereoSGBM_create(
        minDisparity=1,
        numDisparities=64,
        blockSize=blockSize,
        P1=8 * img_channels * blockSize * blockSize,
        P2=32 * img_channels * blockSize * blockSize,
        disp12MaxDiff=-1,
        preFilterCap=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=100,
        mode=cv2.STEREO_SGBM_MODE_HH
    )

    disparity = stereo.compute(img1_rectified, img2_rectified)

    frame_buffer.append(disparity)

    if len(frame_buffer) > buffer_size:
        frame_buffer.pop(0)

    avg_disparity = np.mean(frame_buffer, axis=0)
    avg_disparity = avg_disparity.astype(np.float32)

    disp = cv2.normalize(
        avg_disparity,
        None,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
        dtype=cv2.CV_8U
    )

    dis_color = cv2.normalize(
        avg_disparity,
        None,
        alpha=0,
        beta=255,
        norm_type=cv2.NORM_MINMAX,
        dtype=cv2.CV_8U
    )

    dis_color = cv2.applyColorMap(dis_color, cv2.COLORMAP_JET)

    threeD = cv2.reprojectImageTo3D(
        avg_disparity,
        Q,
        handleMissingValues=True
    )

    threeD = threeD * 16

    combined_image = cv2.addWeighted(
        frame1,
        0.3,
        dis_color,
        0.7,
        0
    )

    cv2.imshow("depth", combined_image)
    cv2.setMouseCallback("depth", onmouse_pick_points, threeD)

    print(
        f"FPS: {1 / (time.time() - t1)}, "
        f"avg_disparity shape: {avg_disparity.shape}"
    )

    cv2.imshow("left", frame1)
    cv2.imshow(WIN_NAME, disp)

    # 局部棋盘测距，不再要求完整棋盘
    measure_chessboard_corners(imageL, imageR, threeD, Q)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

capture.release()
cv2.destroyAllWindows()