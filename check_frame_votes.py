import torch
from check_two_views import add_frame_observations
from fusion import majority_vote

if __name__ == "__main__":
    K = torch.tensor([[100,0,0], [0,100,0], [0,0,1]])
    voxel_size = 0.1
    R_wc = torch.eye(3, dtype=torch.float32)

    depth_A = torch.tensor([[2.0, 2.0, 0.0]], dtype=torch.float32)
    depth_B = torch.tensor([[2.0, 0.0, 0.0]], dtype=torch.float32)
    depth_C = torch.tensor([[2.0, 0.0, 0.0]], dtype=torch.float32)
    t_wc_A = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
    t_wc_B = torch.tensor([0.01, 0.0, 0.0], dtype=torch.float32)
    t_wc_C = torch.tensor([0.02, 0.0, 0.0], dtype=torch.float32)
    pred_A = torch.tensor([[0, 2, 2]])
    pred_B = torch.tensor([[0, 0, 0]])
    pred_C = torch.tensor([[0, 0, 0]])

    observations = {}
    add_frame_observations(observations, depth_A, pred_A, K, R_wc, t_wc_A, voxel_size)
    print("处理后 A", observations)
    add_frame_observations(observations, depth_B, pred_B, K, R_wc, t_wc_B, voxel_size)
    print("处理后 B", observations)
    add_frame_observations(observations, depth_C, pred_C, K, R_wc, t_wc_C, voxel_size)
    print("处理后 C", observations)
    print("最终结果", majority_vote(observations[(0,0,20)]))