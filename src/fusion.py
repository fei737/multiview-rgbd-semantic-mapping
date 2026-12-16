import torch
def majority_vote(labels):
    """
    Perform majority voting on a list of labels.

    Args:
        labels (list): A list of labels (integers).

    Returns:
        int: The label that appears most frequently in the list.
        """
# 统计次数。 用字典记录“类别 → 票数”。例如 [0,2,0] 应得到 {0:2, 2:1}。
    if not labels:
        return -1  # Return -1 for empty list
    label_counts = {}
    for label in labels:
        label_counts[label] = label_counts.get(label, 0) + 1
# 找最高票数。 这个例子的最高票数是 2。
    max_count = max(label_counts.values())  #0:2       2
# 找所有达到最高票数的类别。 只有一个才返回它，否则返回 -1。空列表需要提前处理。
    majority_labels = [label for label, count in label_counts.items() if count == max_count]
    if len(majority_labels) == 1:
        return majority_labels[0]
    else:
        return -1  # 表示没有明确的多数类别 
def average_probabilities(probabilities):
# 检查输入是二维张量，并且至少有一行；不符合就抛出 ValueError。
    if not isinstance(probabilities, torch.Tensor):
        raise ValueError("Input must be a torch.Tensor")

    if len(probabilities.shape) != 2:
        raise ValueError("Input must be a 2D tensor")

    if probabilities.shape[0] == 0:
        raise ValueError("Input must have at least one row")

# 沿着“观测所在的维度”求平均，也就是第 0 维。
    average_probs = torch.mean(probabilities, dim=0)
# 返回完整概率向量，暂时不要在函数里选最终类别。
    return average_probs

# 用同一批概率，在代码里比较两种融合顺

if __name__ == "__main__":
    labels = [0, 2, 2]
    majority_label = majority_vote(labels)
    print(f"Majority label: {majority_label}")  # 输出: Majority label: 0

    probabilities = torch.tensor([
    [0.55, 0.00, 0.45],  # A 帧
    [0.55, 0.00, 0.45],  # B 帧
    [0.10, 0.00, 0.90],  # C 帧
])
    
    argmax = torch.argmax(probabilities, dim=1)
    argmax = argmax.tolist()  # 转换为列表
    print(f"Argmax: {argmax}")  # 输出: Argmax: tensor([0, 0, 2])  
    majority_label_from_argmax = majority_vote(argmax)
    print(f"Majority label from argmax: {majority_label_from_argmax}")
 
    average_probs = average_probabilities(probabilities)
    argmax_from_average = torch.argmax(average_probs)
    print(f"Argmax from average probabilities: {argmax_from_average}")  # 输出: Argmax from average probabilities: 2
    print(f"Average probabilities: {average_probs}")  # 输出: Average probabilities: tensor([0.40, 0.00, 0.65])
