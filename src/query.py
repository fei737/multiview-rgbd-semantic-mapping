import torch
from geometry import backproject, camera_to_world , voxel_indices

def query_semantic_map(semantic_map, depth_z, K, R_wc, t_wc, voxel_size):
# 根据 depth_z.shape 创建这两个数组。
    height, width = depth_z.shape
    prediction = -(torch.ones((height, width), dtype=torch.int64))
    covered = torch.zeros((height, width), dtype=torch.bool)
# 调用 backproject，得到有效点和来源像素。
    valid_points,pixel_uv = backproject(depth_z, K)
# 转到世界坐标，再计算体素编号。
    world_points = camera_to_world(valid_points, R_wc, t_wc)
    voxel_idx = voxel_indices(world_points, voxel_size)
# 遍历这些点：将体素编号转为字典键，取出对应的 u、v。
    for key, uv in zip(voxel_idx, pixel_uv):
        key = tuple(key.tolist())
        u, v = uv.tolist()
        
# 如果键存在，把地图类别写入 prediction[v,u]，同时把 covered[v,u] 设置为 True。不存在就保留初始值。
        if key in semantic_map:
            prediction[v, u] = semantic_map[key]
            covered[v, u] = True
# 返回两个数组。
    valid = (depth_z > 0) & torch.isfinite(depth_z)
    depth_valid = depth_z[valid]
    covered_rate = (valid & covered).sum().item() / valid.sum().item()
    print(f"Covered rate: {covered_rate}, valid depth points: {valid.sum().item()}, covered points: {covered[valid].sum().item()}")

    # 再统计“得到确定类别的比例”
    certain_rate = (valid & (prediction >= 0)).sum().item() / valid.sum().item()
    print(f"Certain rate: {certain_rate}")

    return prediction,covered