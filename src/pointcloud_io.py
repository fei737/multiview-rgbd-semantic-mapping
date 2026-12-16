import numpy as np


def write_ply(path, points, colors):
    """
    将点云写入 PLY 文件。
    points: (N, 3) 的 numpy 数组，表示点的坐标。
    colors: (N, 3) 的 numpy 数组，表示点的颜色，颜色使用当前的 [0,1] RGB。
    """
    assert points.shape[1] == 3
    assert colors.shape[1] == 3
    assert points.shape[0] == colors.shape[0]
    assert colors.min() >= 0 and colors.max() <= 1

    # 将颜色从 [0,1] 范围转换到 [0,255] 范围
    colors_uint8 = np.rint(colors * 255).astype(np.uint8)

    with open(path, 'w') as f:
        # 写入 PLY 文件头
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {points.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")

        # 写入点和颜色数据,坐标保留浮点数，单位保持为米，颜色写整数。
        for point, color in zip(points, colors_uint8):
            f.write(f"{point[0]} {point[1]} {point[2]} {int(color[0])} {int(color[1])} {int(color[2])}\n")