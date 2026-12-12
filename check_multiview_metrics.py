import torch
from metrics import class_iou

gt_A = torch.tensor([[0,0,2,255]],dtype = torch.int64)
pred_A = torch.tensor([[0,-1,-1,-1]],dtype = torch.int64)
mask_A = torch.tensor([[1,1,1,0]],dtype = torch.bool)

gt_B = torch.tensor([[0,0,0,0,0,0,0,0]],dtype = torch.int64)
pred_B = torch.tensor([[0,0,0,0,0,0,0,0]],dtype = torch.int64)
mask_B = torch.tensor([[1,1,1,1,1,1,1,1]],dtype = torch.bool)
# 所有视角循环之前，创建两个累计列表。
total_intersections = [0] * 3
total_unions = [0] * 3

# 遍历两个视角。每个视角内部再遍历类别 0、1、2，调用 class_iou，把返回的交集数、并集数加到对应类别的位置。
for view in range(2):
    if view == 0:
        query_gt = gt_A
        majority_prediction = pred_A
        probability_prediction = pred_A
        eval_valid = mask_A
    else:
        query_gt = gt_B
        majority_prediction = pred_B
        probability_prediction = pred_B
        eval_valid = mask_B



    # 计算当前视角的 IoU。
    for class_id in range(3):
        intersection, union, iou = class_iou(majority_prediction, query_gt, eval_valid, class_id)
        total_intersections[class_id] += intersection
        total_unions[class_id] += union
# 所有视角处理结束后，按累计计数计算逐类 IoU。并集为零时保留 nan，最后用 torch.nanmean 计算 mIoU。
total_ious = []
for i in range(3):
    if total_unions[i] > 0:
        total_iou = total_intersections[i] / total_unions[i]
    else:
        total_iou = float('nan')
    total_ious.append(total_iou)
    print(f"Class {i} total IoU: {total_iou:.4f}")

mIoU = torch.nanmean(torch.tensor(total_ious)).item()
print(f"mIoU: {mIoU:.4f}")