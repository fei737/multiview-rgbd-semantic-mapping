import torch 
from check_two_views import  add_frame_probabilities,add_frame_observations
from fusion import average_probabilities,majority_vote
from query import query_semantic_map
from metrics import class_iou

if __name__ == "__main__":
    prob_map = torch.tensor([
    [[0.8, 0.6]],  # 墙
    [[0.0, 0.0]],  # 地板
    [[0.2, 0.4]],  # 柜子
], dtype=torch.float32)
    prob_map_B = torch.tensor([
    [[0.2, 0.2]],  # 墙
    [[0.0, 0.0]],  # 地板
    [[0.8, 0.8]],  # 柜子
], dtype=torch.float32)
    K = torch.tensor([[100,0,0], [0,100,0], [0,0,1]], dtype=torch.float32)
    voxel_size = 0.1
    R_wc = torch.eye(3, dtype=torch.float32)
    depth_A = torch.tensor([[2.0, 2.0,]], dtype=torch.float32)
    depth_B = torch.tensor([[2.0, 0.0,]], dtype=torch.float32)
    t_wc_A = torch.tensor([0.09, 0.0, 0.0], dtype=torch.float32)    
    t_wc_B = torch.tensor([0.11, 0.0, 0.0], dtype=torch.float32)  
    
    query_depth = torch.tensor([[2.0, 2.0, 2.0, 0.0]])
    query_K = torch.tensor([[20,0,0], [0,20,0], [0,0,1]], dtype=torch.float32)
    query_R_wc = torch.eye(3, dtype=torch.float32)
    query_t_wc = torch.tensor([0.05, 0.0, 0.0], dtype=torch.float32)
    query_voxel_size = 0.1

    query_gt = torch.tensor([[0, 0, 2, 255]], dtype=torch.int64)
    single_prediction = torch.tensor([[0, 2, 2, 0]], dtype=torch.int64)

    prob_observations = {}
    add_frame_probabilities(prob_observations, depth_A, prob_map, K, R_wc, t_wc_A, voxel_size)
    add_frame_probabilities(prob_observations, depth_B, prob_map_B, K, R_wc, t_wc_B, voxel_size)



# 在同一组输入上，对比两种融合方法。 保留现有概率融合代码，再接入你写好的多数投票函数。
    # 生成类别图
    pred_A = torch.argmax(prob_map, dim=0)
    pred_B = torch.argmax(prob_map_B, dim=0)
    print(f"Predicted label A: {pred_A}")
    print(f"Predicted label B: {pred_B}")

    # 新建类别观测字典
    class_observations = {}
    add_frame_observations(class_observations, depth_A, pred_A, K, R_wc, t_wc_A, voxel_size)
    add_frame_observations(class_observations, depth_B, pred_B, K, R_wc, t_wc_B, voxel_size)

    majority_map = {}
    probability_map = {}


# 循环内部由你完成：
# 1. 将 frame_probs 堆叠并求平均，选出概率融合的类别。
    for key, frame_probs in prob_observations.items():
        voxel_tensor = torch.stack(frame_probs, dim=0)
        avg_prob = average_probabilities(voxel_tensor)
        fused_label = torch.argmax(avg_prob).item()
        probability_map[key] = fused_label
        print(f"Voxel key: {key}, Fused label: {fused_label}")
# 2. 用同一个 key，从 class_observations[key] 取得帧票，执行多数投票。
        class_voxel_list = class_observations[key]
        majority_voted_label = majority_vote(class_voxel_list)
        majority_map[key] = majority_voted_label
        print(f"Voxel key: {key}, Majority-voted label: {majority_voted_label}")
# 3. 打印体素编号、帧票列表、平均概率和两种最终类别。
        print(f"Voxel key: {key}, Frame votes: {class_voxel_list}, Average probability: {avg_prob}, Fused label: {fused_label}, Majority-voted label: {majority_voted_label}")
# 替换掉原来两个分支各自“取第一个键”的计算。比较两种方法时，要靠相同的空间编号对应，不能靠字典中的排列位置.

    majority_prediction,majority_covered = query_semantic_map(majority_map, query_depth, query_K, query_R_wc, query_t_wc, query_voxel_size)
    probability_prediction,probability_covered = query_semantic_map(probability_map, query_depth, query_K, query_R_wc, query_t_wc, query_voxel_size)
    print(f"Queried prediction: {majority_prediction}")
    print(f"Queried covered: {majority_covered}")
    print(f"Queried prediction: {probability_prediction}")
    print(f"Queried covered: {probability_covered}")

#     深度有效：大于零且数值有限。
#     标签有效：类别编号大于等于零、小于三。
    eval_valid = (query_depth > 0) & torch.isfinite(query_depth) & (query_gt >= 0) & (query_gt < 3)
    majority_correct = (majority_prediction == query_gt) & eval_valid
    probability_correct = (probability_prediction == query_gt) & eval_valid
    majority_accuracy = majority_correct.sum().item() / eval_valid.sum().item()
    probability_accuracy = probability_correct.sum().item() / eval_valid.sum().item()


    majority_ious = []
    probability_ious = []
    majority_total_intersection = 0
    majority_total_union = 0
    probability_total_intersection = 0
    probability_total_union = 0
    # 把“真值为柜子”的像素看作集合 A，把“预测为柜子”的像素看作集合 B。IoU = 交集像素数 ÷ 并集像素数。例如概率融合把像素 1 判成柜子，而真值中的柜子在像素 2，所以这两个位置都要计入并集。
    for class_id in range(3):


# 下一步扩展到多个留出视角的二维评估。对于同一个类别，要先累加各视角的交集、并集，再计算总体 IoU：

# 先累加交集、并集，再计算的总体 IoU。

# 分别计算两个视角的 IoU，再直接求平均的结果。

        majority_intersection, majority_union, majority_iou = class_iou(majority_prediction, query_gt, eval_valid, class_id)
        probability_intersection, probability_union, probability_iou = class_iou(probability_prediction, query_gt, eval_valid, class_id)

        majority_total_intersection += majority_intersection
        majority_total_union += majority_union

        probability_total_intersection += probability_intersection
        probability_total_union += probability_union

        # 同时保留当前视角的 IoU。
        
        majority_ious.append(majority_iou)
        probability_ious.append(probability_iou)
        
        print("majority_intersection, majority_union, majority_iou",majority_intersection, majority_union, majority_iou)
        print("probability_intersection, probability_union, probability_iou",probability_intersection, probability_union, probability_iou)


    print(f"Majority voting IoUs: {majority_ious}")
    print(f"Probability fusion IoUs: {probability_ious}")
    Majority_voting = torch.nanmean(torch.tensor(majority_ious, dtype = torch.float32)).item()
    Probability_fusion = torch.nanmean(torch.tensor(probability_ious,dtype = torch.float32)).item()

    print(f"Majority voting accuracy: {majority_accuracy:.4f}")
    print(f"Probability fusion accuracy: {probability_accuracy:.4f}")
    print(f"Majority voting mean IoU: {Majority_voting:.4f}")
    print(f"Probability fusion mean IoU: {Probability_fusion:.4f}")


    

    # 使用现有的 query_gt 和 eval_valid，计算单帧预测的像素准确率。
    single_frame_correct = (single_prediction == query_gt) & eval_valid
    single_frame_accuracy = single_frame_correct.sum().item() / eval_valid.sum().item()
    # 复用 class_iou，计算类别 0、1、2 的 IoU，再计算 mIoU。
    single_ious = []
    for class_id in range(3):
        _, _, iOU = class_iou(single_prediction, query_gt, eval_valid, class_id)
        single_ious.append(iOU)
    miou = torch.nanmean(torch.tensor(single_ious, dtype=torch.float32)).item()
    # 打印三种方法的准确率和 mIoU，形成对照.
    print(f"Single-frame prediction accuracy: {single_frame_accuracy:.4f}")
    print(f"Majority voting accuracy: {majority_accuracy:.4f}")
    print(f"Probability fusion accuracy: {probability_accuracy:.4f}")
    print(f"Single-frame prediction mean IoU: {miou:.4f}")



