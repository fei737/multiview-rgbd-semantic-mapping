"""End-to-end multi-view 3D semantic mapping, hold-out evaluation, and Open3D export on Apple Hypersim."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from geometry import backproject, camera_to_world, voxel_indices
from hypersim_io import HypersimScene, verify_geometry_alignment
from metrics import class_iou


VOXEL_OFFSET = 1 << 20  # supports voxel indices in [-1048576, 1048575]


def pack_voxel_keys(v_idx: np.ndarray) -> np.ndarray:
    """Pack (N, 3) integer voxel indices into unique uint64 keys for fast vectorized grouping."""
    shifted = v_idx.astype(np.int64) + VOXEL_OFFSET
    if shifted.min() < 0 or shifted.max() >= (1 << 21):
        raise ValueError("Voxel index out of supported range for 21-bit packing.")
    return (
        (shifted[:, 0].astype(np.uint64) << 42)
        | (shifted[:, 1].astype(np.uint64) << 21)
        | shifted[:, 2].astype(np.uint64)
    )


def unpack_voxel_keys(keys: np.ndarray) -> np.ndarray:
    """Decode packed uint64 voxel keys back to (N, 3) int64 voxel indices."""
    mask = np.uint64((1 << 21) - 1)
    ix = ((keys >> np.uint64(42)) & mask).astype(np.int64) - VOXEL_OFFSET
    iy = ((keys >> np.uint64(21)) & mask).astype(np.int64) - VOXEL_OFFSET
    iz = (keys & mask).astype(np.int64) - VOXEL_OFFSET
    return np.stack([ix, iy, iz], axis=1)


def load_segmentation_model(model_type: str, checkpoint: Path, device: torch.device):
    """Load GRSRNet-B or DFormerv2-B with strict checkpoint verification."""
    from local_configs.NYUDepthv2.DFormerv2_B import C
    from models.builder import EncoderDecoder
    from utils.dataloader.RGBXDataset import RGBXDataset

    C.pad = False
    C.num_workers = 0
    C.backbone_checkpoint = False
    C.pretrained_model = None
    if model_type == "grsrnet_b":
        C.gl_ucm = "local_only"
        C.gl_ucm_stages = (1, 2, 3, 4)
        C.sgsr = dict(width=64, max_offset=1.0, guidance="joint")
    elif model_type == "dformerv2_b":
        C.gl_ucm = None
        C.sgsr = None
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    model = EncoderDecoder(cfg=C)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt.get("state_dict", ckpt))
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model = model.eval().to(device)
    colors = np.asarray(
        RGBXDataset.get_class_colors()[1 : C.num_classes + 1], dtype=np.uint8
    )
    return model, list(C.class_names), colors, C


@torch.inference_mode()
def infer_frame_probabilities(
    model, rgb: np.ndarray, depth_z: np.ndarray, cfg, device: torch.device
) -> np.ndarray:
    """Run RGB-D semantic segmentation at NYU resolution (480x640) and upsample probabilities to (H, W)."""
    H, W = rgb.shape[:2]
    # Resize to NYUDepthv2 native 4:3 resolution (640x480) for consistent receptive field.
    rgb_rs = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    rgb_norm = (rgb_rs - np.asarray(cfg.norm_mean, dtype=np.float32)) / np.asarray(
        cfg.norm_std, dtype=np.float32
    )

    # Match DFormer NYUDepthv2 depth preprocessing: per-frame min-max to [0, 1], 3-channel, normalize.
    d = depth_z.copy()
    valid = np.isfinite(d) & (d > 0)
    if valid.any():
        d_min = float(np.percentile(d[valid], 1))
        d_max = float(np.percentile(d[valid], 99))
        d_norm_01 = np.clip((d - d_min) / max(d_max - d_min, 1e-6), 0.0, 1.0)
        d_norm_01[~valid] = 0.0
    else:
        d_norm_01 = np.zeros_like(d, dtype=np.float32)
    d_rs = cv2.resize(d_norm_01, (640, 480), interpolation=cv2.INTER_LINEAR)
    d_3ch = np.stack([d_rs, d_rs, d_rs], axis=-1)
    d_norm = (d_3ch - 0.48) / 0.28

    rgb_t = torch.from_numpy(rgb_norm.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
    depth_t = torch.from_numpy(d_norm.transpose(2, 0, 1)).unsqueeze(0).float().to(device)

    logits = model(rgb_t, depth_t)
    logits_up = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
    probs = logits_up.softmax(dim=1)[0].cpu().numpy()  # (C, H, W)
    return probs


def aggregate_single_frame_voxels(
    frame: dict, probs: np.ndarray, voxel_size: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-frame voxel aggregation (majority vote + mean probability + mean RGB)."""
    num_classes = probs.shape[0]
    points_cam, pixel_uv = backproject(frame["depth_z"], frame["K"])
    points_world = camera_to_world(points_cam, frame["R_wc"], frame["t_wc"])
    v_idx = voxel_indices(points_world, voxel_size).numpy()
    keys = pack_voxel_keys(v_idx)

    u = pixel_uv[:, 0].numpy()
    v = pixel_uv[:, 1].numpy()
    probs_pts = probs[:, v, u].T  # (N, C)
    pred_pts = probs_pts.argmax(axis=1)  # (N,)
    rgb_pts = frame["rgb"][v, u].astype(np.float32) / 255.0  # (N, 3)

    uniq_keys, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    M = len(uniq_keys)

    # 1. Per-frame majority vote (ties -> -1)
    cls_counts = np.zeros((M, num_classes), dtype=np.int32)
    np.add.at(cls_counts, (inv, pred_pts), 1)
    max_c = cls_counts.max(axis=1)
    is_tie = (cls_counts == max_c[:, None]).sum(axis=1) > 1
    frame_votes = cls_counts.argmax(axis=1).astype(np.int64)
    frame_votes[is_tie] = -1

    # 2. Per-frame mean probability vector
    prob_sum = np.zeros((M, num_classes), dtype=np.float32)
    np.add.at(prob_sum, inv, probs_pts)
    frame_probs = prob_sum / counts[:, None]

    # 3. Per-frame mean RGB
    rgb_sum = np.zeros((M, 3), dtype=np.float32)
    np.add.at(rgb_sum, inv, rgb_pts)
    frame_rgbs = rgb_sum / counts[:, None]

    return uniq_keys, frame_votes, frame_probs, frame_rgbs


def fuse_multiview_voxels(
    frame_records: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    num_classes: int,
) -> dict:
    """Cross-frame voxel fusion: majority voting and probability averaging."""
    all_keys = np.concatenate([r[0] for r in frame_records], axis=0)
    all_votes = np.concatenate([r[1] for r in frame_records], axis=0)
    all_probs = np.concatenate([r[2] for r in frame_records], axis=0)
    all_rgbs = np.concatenate([r[3] for r in frame_records], axis=0)

    global_keys, inv, obs_counts = np.unique(
        all_keys, return_inverse=True, return_counts=True
    )
    G = len(global_keys)

    # 1. Cross-frame majority voting (ignoring -1 frame ties)
    vote_hist = np.zeros((G, num_classes), dtype=np.int32)
    valid_vote = all_votes >= 0
    np.add.at(vote_hist, (inv[valid_vote], all_votes[valid_vote]), 1)
    max_v = vote_hist.max(axis=1)
    is_tie = (vote_hist == max_v[:, None]).sum(axis=1) > 1
    majority_labels = vote_hist.argmax(axis=1).astype(np.int64)
    majority_labels[(max_v == 0) | is_tie] = -1

    # 2. Cross-frame probability averaging
    prob_sum = np.zeros((G, num_classes), dtype=np.float32)
    np.add.at(prob_sum, inv, all_probs)
    avg_probs = prob_sum / obs_counts[:, None]
    prob_labels = avg_probs.argmax(axis=1).astype(np.int64)

    # 3. Cross-frame RGB averaging
    rgb_sum = np.zeros((G, 3), dtype=np.float32)
    np.add.at(rgb_sum, inv, all_rgbs)
    avg_rgbs = np.clip(rgb_sum / obs_counts[:, None], 0.0, 1.0)

    return {
        "keys": global_keys,  # sorted uint64
        "majority_labels": majority_labels,
        "prob_labels": prob_labels,
        "obs_counts": obs_counts,
        "rgb": avg_rgbs,
    }


def query_voxel_map_fast(
    voxel_map: dict, frame: dict, voxel_size: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized lookup of hold-out view depth points in the fused 3D voxel map."""
    H, W = frame["depth_z"].shape
    maj_pred = np.full((H, W), -1, dtype=np.int64)
    prob_pred = np.full((H, W), -1, dtype=np.int64)
    covered = np.zeros((H, W), dtype=bool)

    points_cam, pixel_uv = backproject(frame["depth_z"], frame["K"])
    points_world = camera_to_world(points_cam, frame["R_wc"], frame["t_wc"])
    v_idx = voxel_indices(points_world, voxel_size).numpy()
    q_keys = pack_voxel_keys(v_idx)

    g_keys = voxel_map["keys"]
    pos = np.searchsorted(g_keys, q_keys)
    pos_clipped = np.minimum(pos, len(g_keys) - 1)
    found = (pos < len(g_keys)) & (g_keys[pos_clipped] == q_keys)

    u = pixel_uv[:, 0].numpy()[found]
    v = pixel_uv[:, 1].numpy()[found]
    idx = pos_clipped[found]

    maj_pred[v, u] = voxel_map["majority_labels"][idx]
    prob_pred[v, u] = voxel_map["prob_labels"][idx]
    covered[v, u] = True

    return (
        torch.from_numpy(maj_pred),
        torch.from_numpy(prob_pred),
        torch.from_numpy(covered),
    )


def export_open3d_pointclouds(
    voxel_map: dict,
    voxel_size: float,
    palette_rgb: np.ndarray,
    out_dir: Path,
) -> dict:
    """Build Open3D point clouds, apply statistical outlier removal, and save binary .ply."""
    v_idx = unpack_voxel_keys(voxel_map["keys"])
    centers = (v_idx.astype(np.float64) + 0.5) * voxel_size
    sem_colors = palette_rgb[voxel_map["prob_labels"]].astype(np.float64) / 255.0
    rgb_colors = voxel_map["rgb"].astype(np.float64)

    pcd_sem = o3d.geometry.PointCloud()
    pcd_sem.points = o3d.utility.Vector3dVector(centers)
    pcd_sem.colors = o3d.utility.Vector3dVector(sem_colors)

    raw_count = len(pcd_sem.points)
    pcd_sem_clean, inlier_idx = pcd_sem.remove_statistical_outlier(
        nb_neighbors=20, std_ratio=2.0
    )
    clean_count = len(pcd_sem_clean.points)

    pcd_rgb = o3d.geometry.PointCloud()
    pcd_rgb.points = o3d.utility.Vector3dVector(centers[inlier_idx])
    pcd_rgb.colors = o3d.utility.Vector3dVector(rgb_colors[inlier_idx])

    out_dir.mkdir(parents=True, exist_ok=True)
    sem_path = out_dir / "fused_semantic_o3d.ply"
    rgb_path = out_dir / "fused_rgb_o3d.ply"
    o3d.io.write_point_cloud(str(sem_path), pcd_sem_clean, write_ascii=False)
    o3d.io.write_point_cloud(str(rgb_path), pcd_rgb, write_ascii=False)

    return {
        "raw_voxels": raw_count,
        "filtered_voxels": clean_count,
        "removed_outliers": raw_count - clean_count,
        "semantic_ply": str(sem_path),
        "rgb_ply": str(rgb_path),
    }


def compute_metrics_from_accum(
    inter: np.ndarray,
    union: np.ndarray,
    class_names: list[str],
    gt_counts: np.ndarray | None = None,
) -> dict:
    per_class = {}
    valid_ious = []
    gt_present_ious = []
    for c in range(len(class_names)):
        has_gt = gt_counts is not None and gt_counts[c] > 0
        if union[c] > 0:
            iou = float(inter[c] / union[c])
            per_class[class_names[c]] = {
                "id": c,
                "iou": iou,
                "intersection": int(inter[c]),
                "union": int(union[c]),
                "gt_pixels": int(gt_counts[c]) if gt_counts is not None else None,
            }
            valid_ious.append(iou)
            if has_gt:
                gt_present_ious.append(iou)
        elif has_gt:
            gt_present_ious.append(0.0)
    return {
        "num_classes_evaluated": len(valid_ious),
        "miou_all_union_classes": float(np.mean(valid_ious)) if valid_ious else float("nan"),
        "num_gt_present_classes": len(gt_present_ious),
        "miou": float(np.mean(gt_present_ious)) if gt_present_ious else (float(np.mean(valid_ious)) if valid_ious else float("nan")),
        "per_class": per_class,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=REPO_ROOT / "datasets/Hypersim_subset",
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=["ai_001_001", "ai_001_002", "ai_001_003"],
    )
    parser.add_argument("--map-frames", type=int, nargs="+", default=[0, 2, 6, 8, 12, 14, 18])
    parser.add_argument("--holdout-frames", type=int, nargs="+", default=[4, 10, 16])
    parser.add_argument("--voxel-size", type=float, default=0.05)
    parser.add_argument("--model-type", choices=["grsrnet_b", "dformerv2_b"], default="grsrnet_b")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints/trained/GRSRNet_Base_NYU.pth",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "outputs/semantic_mapping/hypersim_eval",
    )
    args = parser.parse_args()

    t0 = time.time()
    os.chdir(REPO_ROOT)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.model_type} from {args.checkpoint} on {device}...", flush=True)
    model, class_names, palette_rgb, cfg = load_segmentation_model(
        args.model_type, args.checkpoint, device
    )
    num_classes = len(class_names)

    # Global accumulators across all scenes (both ALL valid pixels and COVERED valid pixels)
    modes = ["all_valid", "covered_valid"]
    methods = ["single", "majority", "probability"]
    global_inter = {m: {k: np.zeros(num_classes, dtype=np.int64) for k in methods} for m in modes}
    global_union = {m: {k: np.zeros(num_classes, dtype=np.int64) for k in methods} for m in modes}
    global_correct = {m: {k: 0 for k in methods} for m in modes}
    global_pixels = {m: 0 for m in modes}
    global_gt_counts = {m: np.zeros(num_classes, dtype=np.int64) for m in modes}
    global_depth_valid_px = 0
    global_covered_px = 0
    global_certain_maj_px = 0

    scene_summaries = {}
    alignment_reports = []

    for scene_name in args.scenes:
        print(f"\n=== Processing scene {scene_name} ===", flush=True)
        scene = HypersimScene(args.dataset_root / scene_name)

        # 1. Build 3D semantic map from mapping frames
        frame_records = []
        for fid in args.map_frames:
            frame = scene.load_frame(fid)
            align = verify_geometry_alignment(frame)
            if align is not None:
                align["scene"] = scene_name
                alignment_reports.append(align)
                print(
                    f"  [Align check] frame {fid:04d}: mean={align['mean_error_mm']:.3f}mm, "
                    f"p99={align['p99_error_mm']:.3f}mm",
                    flush=True,
                )
            probs = infer_frame_probabilities(
                model, frame["rgb"], frame["depth_z"].numpy(), cfg, device
            )
            rec = aggregate_single_frame_voxels(frame, probs, args.voxel_size)
            frame_records.append(rec)

        voxel_map = fuse_multiview_voxels(frame_records, num_classes)
        multi_obs_ratio = float((voxel_map["obs_counts"] >= 2).mean())
        print(
            f"  Fused map: {len(voxel_map['keys'])} voxels, "
            f"multi-view observed (>=2 frames): {multi_obs_ratio*100:.1f}%",
            flush=True,
        )

        o3d_info = export_open3d_pointclouds(
            voxel_map, args.voxel_size, palette_rgb, args.out_dir / scene_name
        )

        # 2. Evaluate on hold-out frames
        sc_inter = {m: {k: np.zeros(num_classes, dtype=np.int64) for k in methods} for m in modes}
        sc_union = {m: {k: np.zeros(num_classes, dtype=np.int64) for k in methods} for m in modes}
        sc_gt_counts = {m: np.zeros(num_classes, dtype=np.int64) for m in modes}
        sc_depth_valid = 0
        sc_covered = 0

        for fid in args.holdout_frames:
            frame = scene.load_frame(fid)
            align = verify_geometry_alignment(frame)
            if align is not None:
                align["scene"] = scene_name
                alignment_reports.append(align)

            probs = infer_frame_probabilities(
                model, frame["rgb"], frame["depth_z"].numpy(), cfg, device
            )
            single_pred = torch.from_numpy(probs.argmax(axis=0).astype(np.int64))
            maj_pred, prob_pred, covered = query_voxel_map_fast(
                voxel_map, frame, args.voxel_size
            )
            gt = frame["gt"]
            depth_valid = (frame["depth_z"] > 0) & torch.isfinite(frame["depth_z"])
            eval_all = depth_valid & (gt >= 0) & (gt < num_classes)
            eval_cov = eval_all & covered

            sc_depth_valid += int(depth_valid.sum().item())
            sc_covered += int((depth_valid & covered).sum().item())
            global_depth_valid_px += int(depth_valid.sum().item())
            global_covered_px += int((depth_valid & covered).sum().item())
            global_certain_maj_px += int((depth_valid & (maj_pred >= 0)).sum().item())

            preds = {"single": single_pred, "majority": maj_pred, "probability": prob_pred}
            for mode_name, mask in [("all_valid", eval_all), ("covered_valid", eval_cov)]:
                n_px = int(mask.sum().item())
                global_pixels[mode_name] += n_px
                for c in range(num_classes):
                    c_gt = int(((gt == c) & mask).sum().item())
                    sc_gt_counts[mode_name][c] += c_gt
                    global_gt_counts[mode_name][c] += c_gt
                for m_name, p_tensor in preds.items():
                    global_correct[mode_name][m_name] += int(((p_tensor == gt) & mask).sum().item())
                    for c in range(num_classes):
                        inter_c, union_c, _ = class_iou(p_tensor, gt, mask, c)
                        sc_inter[mode_name][m_name][c] += inter_c
                        sc_union[mode_name][m_name][c] += union_c
                        global_inter[mode_name][m_name][c] += inter_c
                        global_union[mode_name][m_name][c] += union_c

        cov_rate = sc_covered / max(sc_depth_valid, 1)
        scene_res = {
            "num_voxels": int(len(voxel_map["keys"])),
            "multi_view_voxel_ratio": multi_obs_ratio,
            "holdout_coverage_rate": cov_rate,
            "open3d_export": o3d_info,
            "metrics": {
                mode: {
                    m: compute_metrics_from_accum(sc_inter[mode][m], sc_union[mode][m], class_names, sc_gt_counts[mode])
                    for m in methods
                }
                for mode in modes
            },
        }
        scene_summaries[scene_name] = scene_res
        print(
            f"  [Hold-out {scene_name}] coverage={cov_rate*100:.2f}% | "
            f"all_valid mIoU: single={scene_res['metrics']['all_valid']['single']['miou']*100:.2f}%, "
            f"maj={scene_res['metrics']['all_valid']['majority']['miou']*100:.2f}%, "
            f"prob={scene_res['metrics']['all_valid']['probability']['miou']*100:.2f}% | "
            f"covered mIoU: single={scene_res['metrics']['covered_valid']['single']['miou']*100:.2f}%, "
            f"maj={scene_res['metrics']['covered_valid']['majority']['miou']*100:.2f}%, "
            f"prob={scene_res['metrics']['covered_valid']['probability']['miou']*100:.2f}%",
            flush=True,
        )

    # Aggregate global summary (common classes where GT appears in evaluation)
    global_cov = global_covered_px / max(global_depth_valid_px, 1)
    global_certain_maj = global_certain_maj_px / max(global_depth_valid_px, 1)
    summary = {
        "config": {
            "model_type": args.model_type,
            "checkpoint": str(args.checkpoint),
            "scenes": args.scenes,
            "map_frames": args.map_frames,
            "holdout_frames": args.holdout_frames,
            "voxel_size": args.voxel_size,
        },
        "geometry_alignment_mm": alignment_reports,
        "global_holdout_coverage_rate": global_cov,
        "global_holdout_certain_majority_rate": global_certain_maj,
        "global_metrics": {
            mode: {
                m: {
                    **compute_metrics_from_accum(
                        global_inter[mode][m], global_union[mode][m], class_names, global_gt_counts[mode]
                    ),
                    "pixel_acc": global_correct[mode][m] / max(global_pixels[mode], 1),
                }
                for m in methods
            }
            for mode in modes
        },
        "scenes": scene_summaries,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n================ GLOBAL SUMMARY ================", flush=True)
    print(f"Scenes: {args.scenes} | Map frames: {len(args.map_frames)} | Holdout frames: {len(args.holdout_frames)} | Voxel: {args.voxel_size}m")
    print(f"Hold-out valid map coverage: {global_cov*100:.2f}% (certain majority: {global_certain_maj*100:.2f}%)")
    for mode in modes:
        print(f"\n--- Mode: {mode} ---")
        for m in methods:
            res = summary["global_metrics"][mode][m]
            print(
                f"  {m:11s}: mIoU={res['miou']*100:.2f}% "
                f"(gt_classes={res['num_gt_present_classes']}), "
                f"pixel_acc={res['pixel_acc']*100:.2f}%"
            )
    print(f"\nSaved full summary to {out_json} in {summary['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
