from pathlib import Path
import cv2

import numpy as np
import torch
from metrics import class_iou
from query import query_semantic_map
from check_two_views import add_frame_observations, add_frame_probabilities, majority_vote

# 读取预测、真值和几何深度。
repo_root = Path(__file__).resolve().parents[2]
dataset_dir = repo_root / "datasets" / "NYUDepthv2"

prediction_path = Path(repo_root / "outputs" / "semantic_mapping" / "sample_0000" / "prediction_ids.png")
ground_truth_path = Path(dataset_dir / "Label" / "0.png")
depth_path = Path(dataset_dir / "metric_depth" / "0.png")

# 两张类别图使用 cv2.IMREAD_GRAYSCALE 读取，深度使用 cv2.IMREAD_UNCHANGED。它们的形状都应为 (480,640)
prediction_img = cv2.imread(str(prediction_path), cv2.IMREAD_GRAYSCALE)
ground_truth_img = cv2.imread(str(ground_truth_path), cv2.IMREAD_GRAYSCALE)
depth_img = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
print("prediction_img shape:", prediction_img.shape,"ground_truth_img shape:", ground_truth_img.shape, "depth_img shape:", depth_img.shape)

# 将原始真值 1～40 映射为 0～39，其他值设为忽略标签 255。
ground_truth_int64 = ground_truth_img.astype(np.int64)
ground_truth_converted = np.full(ground_truth_int64.shape, 255, dtype=np.int64)
ground_truth_valid = (ground_truth_int64 >= 1) & (ground_truth_int64 <= 40)
ground_truth_converted[ground_truth_valid] = ground_truth_int64[ground_truth_valid] - 1

prediction_tensor = torch.as_tensor(prediction_img, dtype=torch.int64)
ground_truth_tensor = torch.as_tensor(ground_truth_converted, dtype=torch.int64)
depth_meter = depth_img.astype(np.float32) / 1000.0
depth_tensor = torch.from_numpy(depth_meter)
eval_valid = (
	(depth_tensor > 0)
	& (ground_truth_tensor >= 0)
	& (ground_truth_tensor <= 39)
)
print("有效评估像素数:",eval_valid.sum().item())
print("预测正确像素数:",((prediction_tensor == ground_truth_tensor) & eval_valid).sum().item())
print("像素准确率:",((prediction_tensor == ground_truth_tensor) & eval_valid).sum().item() / eval_valid.sum().item())

ious = []
for class_id in range(40):
	intersection, union, iOU = class_iou(prediction_tensor, ground_truth_tensor, eval_valid, class_id)
	ious.append(iOU)
	print(f"类别 {class_id}: 交集 {intersection}, 并集 {union}, IoU {iOU:.4f}")
miou = torch.nanmean(torch.tensor(ious, dtype=torch.float32)).item()
print(f"mIoU: {miou:.4f}")

R_wc = torch.eye(3, dtype=torch.float32)
t_wc = torch.zeros(3, dtype=torch.float32)
voxel_size = 0.05
observations = {}
fx = 518.8579011745019
fy = 519.4696111212749
cx = 325.58244941119034
cy = 253.73616633400465
K  = torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32)
prob_observations = {}
add_frame_observations(observations, depth_tensor, prediction_tensor, K, R_wc, t_wc, voxel_size)

# 体素总数，即字典键的数量。
# 帧票总数，即所有列表长度之和。
# 空列表对应的体素数量。
# 单个体素最多收到几张帧票。
print("体素总数:", len(observations))
total_votes = sum(len(labels) for labels in observations.values())
empty_voxels = sum(len(labels) == 0 for labels in observations.values())
max_votes = max(len(labels) for labels in observations.values())
print("帧票总数:", total_votes)	
print("空列表体素数量:", empty_voxels)
print("单个体素最多帧票数:", max_votes)

repo_root = Path(__file__).resolve().parents[2]
total_prediction = repo_root / "outputs" / "semantic_mapping" / "sample_0000" / "probabilities.npy"

with open(total_prediction, 'rb') as f:
	probabilities = np.load(f)
	probability_tensor = torch.from_numpy(probabilities)
	print("probability_tensor shape:", probability_tensor.shape, "dtype:", probability_tensor.dtype)
	
	print("各类别预测概率之和:", torch.sum(probability_tensor, dim=0))
	print(torch.equal(probability_tensor.argmax(dim=0),prediction_tensor))

	add_frame_probabilities(prob_observations, depth_tensor, probability_tensor, K, R_wc, t_wc, voxel_size)

	print("体素总数:", len(prob_observations))
	sum_error = (probability_tensor.sum(dim=0) - 1).abs().max().item()
	print("最大概率和误差:", sum_error)
	total_votes = sum(len(labels) for labels in prob_observations.values())
	empty_voxels = sum(len(labels) == 0 for labels in prob_observations.values())
	max_votes = max(len(labels) for labels in prob_observations.values())
	print("帧票总数:", total_votes)	
	print("空列表体素数量:", empty_voxels)
	print("单个体素最多帧票数:", max_votes)

	majority_map = {}
	for voxel, labels in observations.items():
		majority_map[voxel] = majority_vote(labels)

	print("体素数:", len(majority_map),"未确定类别的体素数:", sum(label == -1 for label in majority_map.values()))
	probability_map = {}
	for voxel, prob_lists in prob_observations.items():
		if prob_lists:
			average_probabilities = torch.mean(torch.stack(prob_lists), dim=0)
			probability_map[voxel] = torch.argmax(average_probabilities).item()
	print("体素数:", len(probability_map),"未确定类别的体素数:", sum(label == -1 for label in probability_map.values()))


	majority_prediction,majority_covered = query_semantic_map(majority_map,depth_tensor, K, R_wc, t_wc, voxel_size)
	probability_prediction,probability_covered = query_semantic_map(probability_map,depth_tensor, K, R_wc, t_wc, voxel_size)

	# 用统一的有效像素掩码和固定的 0～39 类别集合计算三种结果的 mIoU。
	# 预测为 -1 不匹配任何类别，因此不会成为交集或预测类别部分的并集；
	# 对应像素的 GT 类别仍会进入该 GT 类别的并集。
	for method_name, method_prediction in (
		("原始预测", prediction_tensor),
		("多数投票", majority_prediction),
		("概率融合", probability_prediction),
	):
		method_ious = []
		for class_id in range(40):
			_, _, class_iou_value = class_iou(
				method_prediction, ground_truth_tensor, eval_valid, class_id
			)
			method_ious.append(class_iou_value)
		method_iou_tensor = torch.as_tensor(method_ious, dtype=torch.float32)
		computable_classes = torch.isfinite(method_iou_tensor).sum().item()
		method_miou = torch.nanmean(method_iou_tensor).item()
		print(f"{method_name} mIoU: {method_miou:.4f}, 可计算 IoU 的类别数: {computable_classes}")

	depth_valid = (depth_tensor >0) &torch.isfinite(depth_tensor)
	print("majority_prediction shape:", majority_prediction.shape, "majority_covered shape:", majority_covered.shape)
	print("probability_prediction shape:", probability_prediction.shape, "probability_covered shape:", probability_covered.shape)
	print("majority_prediction valid points:", (depth_valid & (majority_prediction >= 0)).sum().item())
	print("probability_prediction valid points:", (depth_valid & (probability_prediction >= 0)).sum().item())
	print("有效深度范围内的覆盖像素数、覆盖率:", (depth_valid & majority_covered).sum().item(), (depth_valid & majority_covered).sum().item() / depth_valid.sum().item())
	print("有效深度范围内的覆盖像素数、覆盖率:", (depth_valid & probability_covered).sum().item(), (depth_valid & probability_covered).sum().item() / depth_valid.sum().item())
	print("有效深度范围内，预测类别为 -1 的像素数:", (depth_valid & (majority_prediction == -1)).sum().item(), (depth_valid & (probability_prediction == -1)).sum().item())


original_correct = eval_valid & (prediction_tensor == ground_truth_tensor)
# 对多数投票和概率融合，也分别比较查询后的预测与真值，得到各自的正确掩码。
majority_correct = eval_valid & (majority_prediction == ground_truth_tensor)
probability_correct = eval_valid & (probability_prediction == ground_truth_tensor)

# 改变的像素：聚合后的类别与原始预测不同（未覆盖/类别为 -1 也算改变）。
majority_changed_pixels = eval_valid & (majority_prediction != prediction_tensor)
probability_changed_pixels = eval_valid & (probability_prediction != prediction_tensor)
changed_pixels = majority_changed_pixels | probability_changed_pixels

# 纠正的像素：原始预测错误，且对应聚合方式预测正确。
majority_corrected_pixels = (~original_correct) & majority_correct
probability_corrected_pixels = (~original_correct) & probability_correct
corrected_pixels = majority_corrected_pixels | probability_corrected_pixels

# 破坏的像素：原始预测正确，且对应聚合方式预测错误。
majority_incorrected_pixels = original_correct & (~majority_correct)
probability_incorrected_pixels = original_correct & (~probability_correct)
incorrected_pixels = majority_incorrected_pixels | probability_incorrected_pixels

print("多数投票改变像素数:", majority_changed_pixels.sum().item())
print("概率融合改变像素数:", probability_changed_pixels.sum().item())
print("多数投票纠正像素数:", majority_corrected_pixels.sum().item())
print("概率融合纠正像素数:", probability_corrected_pixels.sum().item())
print("多数投票破坏像素数:", majority_incorrected_pixels.sum().item())
print("概率融合破坏像素数:", probability_incorrected_pixels.sum().item())
# 计算聚合后的像素准确率，并核对计数，原始预测正确数是 247027。每种方法应满足：
# 聚合后正确数-247027=纠正数-破坏数
# 准确率的分母仍是 285396。
print("原始预测正确数:", original_correct.sum().item())

majority_accuracy = majority_correct.sum().item() / eval_valid.sum().item()
probability_accuracy = probability_correct.sum().item() / eval_valid.sum().item()
print("多数投票像素准确率:", majority_accuracy)
print("概率融合像素准确率:", probability_accuracy)

# 聚合结果中的 -1 保留在 eval_valid 内，按错误预测计入 PA。
original_correct_count = original_correct.sum().item()
majority_correct_count = majority_correct.sum().item()
probability_correct_count = probability_correct.sum().item()
majority_net_change = majority_corrected_pixels.sum().item() - majority_incorrected_pixels.sum().item()
probability_net_change = probability_corrected_pixels.sum().item() - probability_incorrected_pixels.sum().item()
print("多数投票净正确像素变化:", majority_net_change)
print("概率融合净正确像素变化:", probability_net_change)
print("多数投票有效评估区域内 -1 像素数:", (eval_valid & (majority_prediction == -1)).sum().item())
print("概率融合有效评估区域内 -1 像素数:", (eval_valid & (probability_prediction == -1)).sum().item())
print("多数投票正确数变化核对:", majority_correct_count - original_correct_count, "应等于", majority_net_change)
print("概率融合正确数变化核对:", probability_correct_count - original_correct_count, "应等于", probability_net_change)

print("多数投票聚合后的正确总数:", majority_correct.sum().item() )
print("概率融合聚合后的正确总数:", probability_correct.sum().item() )











