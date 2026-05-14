import cv2
import os
import time
from datetime import datetime
from cameras.realsense_camera import RealSenseCamera, get_device_ids

# 创建保存图像的目录
save_dir = "captured_images"
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# device_ids = get_device_ids()
# print('device_ids:', device_ids)
# print(f"Found {len(device_ids)} devices: ", device_ids)
device_ids = "135222070693"
# rs = RealSenseCamera(flip=True, device_id=device_ids[0])
rs = RealSenseCamera(flip=False, device_id=device_ids)



# 获取已存在的图片数量作为起始计数
existing_files = [f for f in os.listdir(save_dir) if f.endswith('.png')]
if existing_files:


    # 提取数字部分并找到最大值
    numbers = []
    for f in existing_files:
        try:
            # 假设文件名格式为 "数字.png"
            num = int(f.split('.')[0])
            numbers.append(num)
        except ValueError:
            continue
    image_count = max(numbers) + 1 if numbers else 0
else:
    image_count = 0

print("按 's' 键保存当前图像，按 'q' 键退出程序")

while True:
    image, depth = rs.read()
    image = image[:, :, ::-1]  # 转换BGR到RGB（如果相机输出是BGR，OpenCV显示需要RGB）

    # 显示图像
    cv2.imshow("demo", image)

    # 等待键盘输入
    key = cv2.waitKey(1) & 0xFF

    # 按 's' 键保存图像
    if key == ord('s'):
        # 生成文件名（使用两位数格式）
        filename = f"{image_count:02d}.png"
        filepath = os.path.join(save_dir, filename)

        # 保存图像
        cv2.imwrite(filepath, image)
        print(f"图像已保存: {filepath}")

        # 在图像上显示保存成功的提示（短暂显示）
        save_msg = f"Saved: {filename}"
        cv2.putText(image, save_msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)
        cv2.imshow("demo", image)
        cv2.waitKey(500)  # 显示提示500毫秒

        image_count += 1  # 计数器递增

    # 按 'q' 键退出程序
    elif key == ord('q'):
        print("程序退出")
        break

# 释放资源
cv2.destroyAllWindows()