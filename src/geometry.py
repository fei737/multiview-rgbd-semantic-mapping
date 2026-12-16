import torch
#生成世界坐标
def backproject(depth_z, K):
    """
    Backproject depth map to 3D point cloud.

    Args:
        depth_z (torch.Tensor): Depth map of shape (B, H, W).
        K (torch.Tensor): Camera intrinsic matrix of shape (B, 3, 3).

    Returns:
        torch.Tensor: 3D point cloud of shape (B, 3, H*W).
    """
#   为深度图生成每个像素的 u、v 坐标。
    H, W = depth_z.shape
    device = depth_z.device


    # Create a mesh grid of pixel coordinates
    u = torch.arange(W, device=device).view((1,W)).expand((H,W))
    v = torch.arange(H, device=device).view((H,1)).expand((H,W))
    z = depth_z

#   筛掉深度小于等于零，以及 NaN、Inf 的像素。
    valid_mask = (z > 0) & torch.isfinite(z)
    u = u[valid_mask]
    v = v[valid_mask]
    z = z[valid_mask]
    
#   取出内参，计算每个有效像素的 X、Y、Z。
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    X = (u - cx) * z / fx
    Y = (v - cy) * z / fy
    Z = z

#   分别把三维坐标与像素坐标整理成两个数组。
    points_camera = torch.stack((X, Y, Z), dim=1)  
    pixel_uv = torch.stack((u, v), dim=1)  


    return points_camera, pixel_uv
# 注意索引关系：u 是列，`v` 是行，因此读取深度用 depth_z[v, u].

def camera_to_world(points_camera, R_wc, t_wc):
    """
    Transform points from camera coordinates to world coordinates.

    Args:
        points_camera (torch.Tensor): 3D points in camera coordinates of shape (N, 3).
        R_wc (torch.Tensor): Rotation matrix from camera to world of shape (3, 3).
        t_wc (torch.Tensor): Translation vector from camera to world of shape (3,).
        points_world (torch.Tensor): 3D points in world coordinates of shape (N, 3).
    """
    points_world = torch.matmul(R_wc, points_camera.t()).t() + t_wc

    return points_world

def voxel_indices(points_world, voxel_size):
# 检查格子边长是否大于零。
    if voxel_size <= 0:
        raise ValueError("voxel_size must be greater than zero.")
# 将每个坐标除以格子边长。
    voxel_coords = points_world / voxel_size
# 向下取整，再转换为整数类型。
    voxel_idx = torch.floor(voxel_coords).long()

    return voxel_idx

if __name__ == "__main__":

    # depth_z = torch.tensor([
    #     [2.0, 2.0, 0.0],
    #     [2.0, 4.0, 2.0],
    # ])

    # K = torch.tensor([
    #     [2.0, 0.0, 1.0],
    #     [0.0, 2.0, 0.5],
    #     [0.0, 0.0, 1.0],
    # ])

    # R_wc = torch.tensor([[0,-1,0],[1,0,0],[0,0,1]], dtype=torch.float32)
    # t_wc = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float32)

    voxel_size = 0.1
    points_world = torch.tensor([
        [0.16, 0.08, 2.06],
        [0.15, 0.05, 0.05],
        [-0.01, 0.03, 2.04]])

    # points_camera, pixel_uv = backproject(depth_z, K)
    # points_world = camera_to_world(points_camera, R_wc, t_wc)
    voxel_idx = voxel_indices(points_world, voxel_size)

    print(points_world)
    print(voxel_indices)