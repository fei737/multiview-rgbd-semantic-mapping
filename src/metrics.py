

def class_iou(prediction, ground_truth, eval_valid, class_id):
    pred_class = (prediction == class_id) & eval_valid
    gt_class = (ground_truth == class_id) & eval_valid
    intersection = (pred_class & gt_class).sum().item()
    union = (pred_class | gt_class).sum().item()
    iOU = intersection / union if union > 0 else float("nan")
    return intersection, union, iOU