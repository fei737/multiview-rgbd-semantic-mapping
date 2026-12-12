"""DFormerV2-Base：对一个 NYU 验证样本做分割，保存建图所需输出。"""

import argparse
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def save_comparison(path, image, labels, prediction, class_names, colors):
    """上排依次为原图、真值、预测；下排给出类别编号和颜色。"""
    palette = np.zeros((256, 3), dtype=np.uint8)
    palette[:len(colors)] = colors[:, ::-1]  # RGB 调色板转为 OpenCV 的 BGR。
    height, width = labels.shape
    header = 36
    legend_rows = (len(class_names) + 4) // 5
    canvas = np.full((height + header + legend_rows * 26 + 12, width * 3, 3),
                     245, dtype=np.uint8)
    panels = [image, palette[labels], palette[prediction]]
    titles = ["RGB", "Ground truth (black = ignored)", "Prediction"]
    for column, (panel, title) in enumerate(zip(panels, titles)):
        x = column * width
        canvas[header:header + height, x:x + width] = panel
        cv2.putText(canvas, title, (x + 12, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (25, 25, 25), 1, cv2.LINE_AA)
    for index, name in enumerate(class_names):
        x = (index % 5) * (width * 3 // 5) + 12
        y = header + height + 8 + (index // 5) * 26
        cv2.rectangle(canvas, (x, y), (x + 18, y + 18),
                      tuple(int(v) for v in palette[index]), -1)
        cv2.putText(canvas, f"{index}: {name}", (x + 25, y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (25, 25, 25), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"无法保存图片: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=int, default=0, help="验证集样本序号")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--checkpoint", type=Path,
                        default=REPO_ROOT / "checkpoints/trained/DFormerv2_Base_NYU.pth")
    parser.add_argument("--output-dir", type=Path,
                        default=REPO_ROOT / "outputs/semantic_mapping")
    args = parser.parse_args()
    # 相对路径按启动位置解析；仓库配置中的路径则以仓库根目录为基准。
    args.checkpoint = args.checkpoint.resolve()
    args.output_dir = args.output_dir.resolve()
    os.chdir(REPO_ROOT)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(0)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用；请检查当前环境，或指定 --device cpu。")
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.cuda.reset_peak_memory_stats(device)

    from local_configs.NYUDepthv2.DFormerv2_B import C
    from models.builder import EncoderDecoder
    from utils.dataloader.dataloader import get_val_loader
    from utils.dataloader.RGBXDataset import RGBXDataset

    # 1. 复用 NYU 数据预处理；只读取一个样本，不启动数据加载进程。
    C.pad = False
    C.num_workers = 0
    C.backbone_checkpoint = False
    C.pretrained_model = None
    loader, _ = get_val_loader(SimpleNamespace(distributed=False), RGBXDataset,
                               C, val_batch_size=1)
    if not 0 <= args.index < len(loader.dataset):
        raise ValueError(f"--index 应在 0 到 {len(loader.dataset) - 1} 之间")
    sample = loader.dataset[args.index]
    labels = sample["label"].numpy()
    image = cv2.imread(sample["fn"])
    if image is None or image.shape[:2] != labels.shape:
        raise ValueError("原图读取失败或图像与标签尺寸不同")

    # 2. 保留默认归一化初始化，再严格加载完整分割权重。
    model = EncoderDecoder(cfg=C)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    state = {name.removeprefix("module."): value for name, value in state.items()}
    model.load_state_dict(state, strict=True)
    del checkpoint, state
    model = model.eval().to(device)
    rgb = sample["data"].unsqueeze(0).to(device)
    depth = sample["modal_x"].unsqueeze(0).to(device)
    print(f"样本: {sample['fn']}；设备: {device}", flush=True)
    with torch.inference_mode():
        logits = model(rgb, depth)
        expected = (1, C.num_classes, *labels.shape)
        if tuple(logits.shape) != expected or not torch.isfinite(logits).all():
            raise RuntimeError(f"模型输出异常: {tuple(logits.shape)}，预期 {expected}")
        probabilities = logits.softmax(dim=1)[0].cpu().numpy()
    prediction = probabilities.argmax(axis=0).astype(np.uint8)
    probability_error = float(np.abs(probabilities.sum(axis=0) - 1).max())
    if probability_error > 1e-5:
        raise RuntimeError(f"类别概率和异常: 最大误差 {probability_error}")

    # 3. 类别编号用于投票，完整概率用于概率融合；颜色只用于展示。
    output = args.output_dir / f"sample_{args.index:04d}"
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "probabilities.npy", probabilities)
    if not cv2.imwrite(str(output / "prediction_ids.png"), prediction):
        raise OSError("保存类别图失败")
    # 调色板第 0 项为黑色，留给忽略标签；类别 0 对应第 1 项。
    colors = np.asarray(RGBXDataset.get_class_colors()[1:C.num_classes + 1],
                        dtype=np.uint8)
    save_comparison(output / "comparison.png", image, labels, prediction,
                    C.class_names, colors)
    metadata = dict(
        model=C.backbone, checkpoint=str(args.checkpoint), sample_index=args.index,
        image=str(Path(sample["fn"]).resolve()), seed=0, device=str(device),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        classes=list(C.class_names), palette_rgb=colors.tolist(), ignore_label=255,
        probability_layout="CHW", probability_shape=list(probabilities.shape),
        probability_dtype=str(probabilities.dtype), inference="single_scale_no_flip",
    )
    (output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"权重严格加载成功；logits: {tuple(logits.shape)}")
    print(f"类别图: {prediction.shape}；概率: {probabilities.shape}")
    print(f"每像素概率和最大误差: {probability_error:.2e}")
    if device.type == "cuda":
        peak = torch.cuda.max_memory_reserved(device) / 1024**3
        print(f"本进程 PyTorch 峰值预留显存: {peak:.2f} GiB")
    print(f"结果目录: {output}")


if __name__ == "__main__":
    main()
