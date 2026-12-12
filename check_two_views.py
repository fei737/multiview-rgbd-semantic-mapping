import torch
from geometry import backproject, camera_to_world, voxel_indices
from fusion import majority_vote,average_probabilities

def add_frame_observations(observations, depth_z, pred, K, R_wc, t_wc, voxel_size):
    points_camera, pixel_uv = backproject(depth_z, K)
    points_world = camera_to_world(points_camera, R_wc, t_wc)
    voxel_idx = voxel_indices(points_world,voxel_size)
    # 像素循环结束后，再向全局字典提交投票。
    # 遍历 frame_observations.items()，对每个体素：
    # 1. 调用 majority_vote，得到这一帧的判断。
    # 2. 如果全局字典还没有这个体素，就创建空列表。
    # 3. 如果判断不是 -1，才向全局列表追加一次。

    frame_observations = {}
    # 2. 用 pred[v, u] 读取类别。注意图像索引是先行、后列。
    for i in range(pixel_uv.shape[0]):
        u,v = pixel_uv[i].tolist()
        category = pred[v, u].item()
        key = tuple(voxel_idx[i].tolist())

        if key not in frame_observations:
            frame_observations[key] = []
        frame_observations[key].append(category)

    for key , labels in frame_observations.items():
        frame_vote = majority_vote(labels)
        if key not in observations:
            observations[key] = []
        if frame_vote != -1:
            observations[key].append(frame_vote)

def add_frame_probabilities(prob_observations, depth_z, prob_map, K, R_wc, t_wc, voxel_size):
# 1. 复用反投影、世界坐标变换和体素编号计算。
    points_camera, pixel_uv = backproject(depth_z, K)
    points_world = camera_to_world(points_camera, R_wc, t_wc)
    voxel_idx = voxel_indices(points_world,voxel_size)
# 2. 在像素循环中，将 prob_map[:,v,u] 收集到当前帧的体素字典。
    frame_prob_observations = {}
    for i in range(pixel_uv.shape[0]):
        u,v = pixel_uv[i].tolist()
        prob = prob_map[:,v,u]
        key = tuple(voxel_idx[i].tolist())

        if key not in frame_prob_observations:
            frame_prob_observations[key] = []
        frame_prob_observations[key].append(prob)

# 3. 像素循环结束后，对每个体素，用 torch.stack 把概率向量列表堆成 (M,C)，再调用 average_probabilities。
    for key, probs in frame_prob_observations.items():
        probs_stack = torch.stack(probs, dim=0)  # (M, C)
        avg_prob = average_probabilities(probs_stack)  # (C,)
        if key not in prob_observations:
            prob_observations[key] = []
        prob_observations[key].append(avg_prob)

if __name__ == "__main__":

    K = torch.tensor([
        [2.0, 0.0, 1.0],
        [0.0, 2.0, 0.5],
        [0.0, 0.0, 1.0],
    ])
    # 使用 NYU 类别编号：0 表示墙，2 表示柜子。
    pred_A = torch.tensor([[0, 0, 0]])
    pred_B = torch.tensor([[2, 0, 0]])
    pred_C = torch.tensor([[0, 0, 2]])

# 新练习模拟一面平墙上的一行采样。两台相机朝向相同，B 比 A 向右移动了 1 米：
    depth_A = torch.tensor([[2.0, 2.0, 2.0]], dtype=torch.float32)
    depth_B = torch.tensor([[2.0, 2.0, 2.0]], dtype=torch.float32)
    depth_C = torch.tensor([[2.0, 2.0, 2.0]], dtype=torch.float32)
    t_wc_A = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
    t_wc_B = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)
    t_wc_C = torch.tensor([-1.0, 0.0, 0.0], dtype=torch.float32)
    R_wc_A = torch.eye(3, dtype=torch.float32)#单位矩阵
    R_wc_B = torch.eye(3, dtype=torch.float32)
    R_wc_C = torch.eye(3, dtype=torch.float32)

    voxel_size=0.1

    observations = {}
    add_frame_observations(observations, depth_A, pred_A, K, R_wc_A, t_wc_A, voxel_size)
    add_frame_observations(observations, depth_B, pred_B, K, R_wc_B, t_wc_B, voxel_size)
    add_frame_observations(observations, depth_C, pred_C, K, R_wc_C, t_wc_C, voxel_size)
# 创建一个空字典 fused_labels，保存最终类别。
    fused_labels = {}
# 遍历 observations.items()，每次取得一个世界坐标 key 和对应的类别列表 labels。
    for key, labels in observations.items():
        
        
# 把 labels 传给 majority_vote，将返回值存到 fused_labels[key]。
        fused_label = majority_vote(labels)     
        fused_labels[key] = fused_label

# 打印“世界坐标、原始类别列表、融合结果”。        
    for key, fused_label in fused_labels.items():
        print(f"Voxel Index: {key}, Original Labels: {observations[key]}, Fused Label: {fused_label}")



    print(observations)
    # print("pixel_uv_A:", pixel_uv_A)
    # print("pixel_uv_B:", pixel_uv_B)
    # print("Points in Voxel Index (View A):")
    # print(points_world_A)
    # print("Points inVoxel Index (View B):")
    # print(points_world_B)

    print("体素数量:", len(observations))
    print("观测总数:", sum(len(labels) for labels in observations.values()))