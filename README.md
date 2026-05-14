# 标定指南
1. 拍摄标定图像，20张左右即可。
2. 按照文件夹格式要求，将标定图像放入data文件夹中。
3. 使用标定.py文件进行标定。标定后的文件会写入data/config/calibration.yaml文件中。
4. 标定完成后使用双目测距.py可以调用参数查看测距准确性。

# 文件夹格式
├─code
├─data
│  ├─calibration
│  │  ├─left
│  │  └─right
│  ├─config
code 存放py文件
data/calibration存放标定图像,left和right分别存放左右相机标定图像
data/config存放配置文件,以json格式存储标定参数