import json

import torch
import numpy as np
import cv2
from pathlib import Path

from geometry import backproject
from pointcloud_io import write_ply
# 读取同一个样本的三张图。
# datasets/NYUDepthv2/RGB/0.jpg
# datasets/NYUDepthv2/Depth/0.png
# datasets/NYUDepthv2/metric_depth/0.png
repo_root = Path(__file__).resolve().parents[2]
dataset_dir = repo_root / "datasets" / "NYUDepthv2"

img = cv2.imread(str(dataset_dir / "RGB" / "0.jpg"),cv2.IMREAD_UNCHANGED,)
depth = cv2.imread(str(dataset_dir / "Depth" / "0.png"), cv2.IMREAD_UNCHANGED)
metric_depth = cv2.imread(str(dataset_dir / "metric_depth" / "0.png"), cv2.IMREAD_UNCHANGED)
print("img shape:", img.shape,"img dtype:", img.dtype)
print("depth shape:", depth.shape,"depth dtype:", depth.dtype)
print("metric_depth shape:", metric_depth.shape,"metric_depth dtype:", metric_depth.dtype)

# 打印三张图的 shape、dtype，以及两张深度图各自的最小值、最大值。
max_depth = depth.max()
min_depth = depth.min()
max_metric_depth = metric_depth.max()
min_metric_depth = metric_depth.min()
print("depth max:", max_depth, "depth min:", min_depth)
print("metric_depth max:", max_metric_depth, "metric_depth min:", min_metric_depth)

# 将几何深度转换成米。
depth_meter = metric_depth.astype(np.float32) / 1000.0

# 随后复用你熟悉的有效深度条件，打印：
# - 有效像素数量与比例。
# - 有效深度的最小值、最大值，单位为米。
valid_mask = (depth_meter > 0) & np.isfinite(depth_meter)
valid_pixels = np.sum(valid_mask)
valid_ratio = valid_pixels / (depth.shape[0] * depth.shape[1])
print("有效像素数量:", valid_pixels, "有效比例:", valid_ratio)

valid_depth_min = np.min(depth_meter[valid_mask])
valid_depth_max = np.max(depth_meter[valid_mask])
print("有效深度最小值:", valid_depth_min, "有效深度最大值:", valid_depth_max)

depth_z = torch.from_numpy(depth_meter)
print("depth_z shape:", depth_z.shape, "depth_z dtype:", depth_z.dtype)
fx = 518.8579011745019
fy = 519.4696111212749
cx = 325.58244941119034
cy = 253.73616633400465
K  = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32)

print("K shape:", K.shape, "K dtype:", K.dtype)
points_camera, pixel_uv = backproject(depth_z, K)
print("points_camera shape:", points_camera.shape, "points_camera dtype:", points_camera.dtype)
print("pixel_uv shape:", pixel_uv.shape, "pixel_uv dtype:", pixel_uv.dtype)

print("pixel_uv first row:", pixel_uv[0])
print("pixel_uv last row:", pixel_uv[-1])
max_z_error = 0.0

for i in range(pixel_uv.shape[0]):
    u, v = pixel_uv[i].tolist()

    # 第 i 个三维点的 Z 坐标。
    z_from_point = points_camera[i, 2]

    # 这个点来源像素的深度。
    z_from_depth = depth_z[v, u]

    # 当前点的绝对误差，转成 Python 数值。
    error = torch.abs(z_from_point - z_from_depth).item()

    # 保留到目前为止的最大误差。
    max_z_error = max(max_z_error, error)

print("Z 坐标最大误差（米）:", max_z_error) 
    # if not (0 <= u < depth.shape[1]) or not (0 <= v < depth.shape[0]):
    #     print(f"Pixel {i} out of bounds: u={u}, v={v}")

rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
print("RGB image shape:", rgb.shape, "RGB image dtype:", rgb.dtype)
# 先把 pixel_uv 转成 NumPy 数组，分别取出两列
pixel_uv_np = pixel_uv.numpy()
u_coords = pixel_uv_np[:, 0]
v_coords = pixel_uv_np[:, 1]
print("First pixel coordinates (u,v):", u_coords, v_coords)
# 然后由你使用 rgb[v, u] 提取所有点的颜色，保存为 point_colors
point_colors = rgb[v_coords.astype(int), u_coords.astype(int)]
print("First point color:", point_colors.shape,"point_colors dtype:", point_colors.dtype)

point_colors = np.float32(point_colors)/255.0
print("First point color normalized:", point_colors)

print("point_colors[0]", point_colors[0], "rgb[0,0] / 255.0", rgb[0,0] / 255.0)

# 1. 定义输出文件夹，位置以仓库根目录为基准。
output_dir = repo_root / "outputs" / "semantic_mapping" / "sample_0000"

# 2. 创建文件夹。
# parents=True：上级文件夹不存在时，也一起创建。
# exist_ok=True：文件夹已经存在时，不报错。
output_dir.mkdir(parents=True, exist_ok=True)

# 3. 定义具体的输出文件路径。
ply_path = output_dir / "rgb_cloud.ply"

# 4. 调用函数写文件。
# write_ply 内部的 open(..., "w") 会创建文件；
# 如果同名文件已经存在，会覆盖原来的内容。
write_ply(
    ply_path,
    points_camera.numpy(),
    point_colors,
)
# 5. 检查写入后的文件是否存在。
if ply_path.is_file():
    print("点云已保存到:", ply_path)
    print("文件大小（字节）:", ply_path.stat().st_size)

# 用灰度方式读取类别图，用 json.load 读取 JSON，再将其中的 palette_rgb 转成 NumPy 数组
class_img = cv2.imread(str(output_dir / "prediction_ids.png"),cv2.IMREAD_GRAYSCALE)
if class_img is None:
    raise RuntimeError("类别图读取失败，请检查 prediction_ids.png 的路径")
with open(output_dir / "metadata.json", "r", encoding="utf-8") as f:
    metadata = json.load(f)
    metadata["palette_rgb"] = np.array(metadata["palette_rgb"], dtype=np.float32)
    print("palette_rgb shape:", metadata["palette_rgb"].shape, "class_img shape:", class_img.shape)
    # 给每个三维点取得预测类别和颜色
    # 用类别图的 [v_coords, u_coords] 取得 point_labels。
    # 用 point_labels 索引调色板，取得语义颜色。
    # 将颜色转成 float32 并除以 255.0。
    point_labels = class_img[v_coords.astype(int), u_coords.astype(int)]
    semantic_colors = metadata["palette_rgb"][point_labels] / 255.0
    print("point_labels shape:", point_labels.shape, "semantic_colors shape:", semantic_colors.shape)

    ply1_path = output_dir / "semantic_colors.ply"

    # 4. 调用函数写文件。
    # write_ply 内部的 open(..., "w") 会创建文件；
    # 如果同名文件已经存在，会覆盖原来的内容。
    write_ply(
        ply1_path,
        points_camera.numpy(),
        semantic_colors,
    )
    # 5. 检查写入后的文件是否存在。
    if ply1_path.is_file():
        print("点云已保存到:", ply1_path)
        print("文件大小（字节）:", ply1_path.stat().st_size)
