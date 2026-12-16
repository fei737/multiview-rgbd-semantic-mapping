"""Benchmark Python-loop vs vectorized voxel fusion/query speed, and run voxel_size ablation."""

import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from check_two_views import add_frame_observations, add_frame_probabilities
from hypersim_io import HypersimScene
from metrics import class_iou
from query import query_semantic_map
from run_mapping import (
    aggregate_single_frame_voxels,
    compute_metrics_from_accum,
    fuse_multiview_voxels,
    infer_frame_probabilities,
    load_segmentation_model,
    query_voxel_map_fast,
)


def benchmark_loop_vs_vectorized(frame: dict, probs: np.ndarray, voxel_size: float = 0.05) -> dict:
    """Measure exact speedup of 21-bit packed NumPy vectorization vs Python dict loops on 1 frame."""
    depth_t = frame["depth_z"]
    K = frame["K"]
    R_wc = frame["R_wc"]
    t_wc = frame["t_wc"]
    pred_t = torch.from_numpy(probs.argmax(axis=0).astype(np.int64))
    prob_t = torch.from_numpy(probs)

    # 1. Naive Python loop (majority + probability aggregation + query)
    obs_cls = {}
    t0 = time.perf_counter()
    add_frame_observations(obs_cls, depth_t, pred_t, K, R_wc, t_wc, voxel_size)
    t_loop_cls = (time.perf_counter() - t0) * 1000.0

    obs_prob = {}
    t0 = time.perf_counter()
    add_frame_probabilities(obs_prob, depth_t, prob_t, K, R_wc, t_wc, voxel_size)
    t_loop_prob = (time.perf_counter() - t0) * 1000.0

    simple_map = {k: v[0] for k, v in obs_cls.items() if v}
    t0 = time.perf_counter()
    _ = query_semantic_map(simple_map, depth_t, K, R_wc, t_wc, voxel_size)
    t_loop_query = (time.perf_counter() - t0) * 1000.0

    # 2. Vectorized (warmup + 5 runs average)
    rec = aggregate_single_frame_voxels(frame, probs, voxel_size)
    vmap = fuse_multiview_voxels([rec], probs.shape[0])
    _ = query_voxel_map_fast(vmap, frame, voxel_size)

    t0 = time.perf_counter()
    for _ in range(5):
        rec = aggregate_single_frame_voxels(frame, probs, voxel_size)
    t_vec_agg = (time.perf_counter() - t0) / 5.0 * 1000.0

    t0 = time.perf_counter()
    for _ in range(5):
        _ = query_voxel_map_fast(vmap, frame, voxel_size)
    t_vec_query = (time.perf_counter() - t0) / 5.0 * 1000.0

    loop_total_agg = t_loop_cls + t_loop_prob
    return {
        "image_shape": list(depth_t.shape),
        "valid_points": int(((depth_t > 0) & torch.isfinite(depth_t)).sum().item()),
        "loop_agg_ms": round(loop_total_agg, 1),
        "vectorized_agg_ms": round(t_vec_agg, 1),
        "agg_speedup_x": round(loop_total_agg / max(t_vec_agg, 1e-6), 1),
        "loop_query_ms": round(t_loop_query, 1),
        "vectorized_query_ms": round(t_vec_query, 1),
        "query_speedup_x": round(t_loop_query / max(t_vec_query, 1e-6), 1),
    }


def main():
    os.chdir(REPO_ROOT)
    device = torch.device("cuda:0")
    dataset_root = REPO_ROOT / "datasets/Hypersim_subset"
    scenes = ["ai_001_001", "ai_001_002", "ai_001_003"]
    map_frames = [0, 2, 6, 8, 12, 14, 18]
    holdout_frames = [4, 10, 16]
    voxel_sizes = [0.02, 0.05, 0.10]

    model, class_names, _, cfg = load_segmentation_model(
        "grsrnet_b", REPO_ROOT / "checkpoints/trained/GRSRNet_Base_NYU.pth", device
    )
    num_classes = len(class_names)

    # Pre-load frames and run GRSRNet-B inference once (reused across all voxel sizes!)
    cache = {}
    for sc_name in scenes:
        sc = HypersimScene(dataset_root / sc_name)
        cache[sc_name] = {}
        for fid in map_frames + holdout_frames:
            fr = sc.load_frame(fid)
            probs = infer_frame_probabilities(model, fr["rgb"], fr["depth_z"].numpy(), cfg, device)
            cache[sc_name][fid] = (fr, probs)
    print("Pre-computed GRSRNet-B probabilities for 3 scenes x 10 frames.", flush=True)

    # 1. Benchmark Python-loop vs vectorized speedup on ai_001_001 frame 0
    fr0, p0 = cache["ai_001_001"][0]
    speed_report = benchmark_loop_vs_vectorized(fr0, p0, voxel_size=0.05)
    print("\n=== Vectorization Speedup Benchmark ===", flush=True)
    print(json.dumps(speed_report, indent=2), flush=True)

    # 2. Voxel size ablation
    ablation = {}
    print("\n=== Voxel Size Ablation (3 scenes, 18 GT classes) ===", flush=True)
    for vs in voxel_sizes:
        methods = ["single", "majority", "probability"]
        g_inter = {m: np.zeros(num_classes, dtype=np.int64) for m in methods}
        g_union = {m: np.zeros(num_classes, dtype=np.int64) for m in methods}
        g_gt = np.zeros(num_classes, dtype=np.int64)
        total_voxels = 0
        total_depth_valid = 0
        total_covered = 0

        t_start = time.perf_counter()
        for sc_name in scenes:
            recs = []
            for fid in map_frames:
                fr, probs = cache[sc_name][fid]
                recs.append(aggregate_single_frame_voxels(fr, probs, vs))
            vmap = fuse_multiview_voxels(recs, num_classes)
            total_voxels += len(vmap["keys"])

            for fid in holdout_frames:
                fr, probs = cache[sc_name][fid]
                single_pred = torch.from_numpy(probs.argmax(axis=0).astype(np.int64))
                maj_pred, prob_pred, covered = query_voxel_map_fast(vmap, fr, vs)
                gt = fr["gt"]
                depth_valid = (fr["depth_z"] > 0) & torch.isfinite(fr["depth_z"])
                eval_all = depth_valid & (gt >= 0) & (gt < num_classes)

                total_depth_valid += int(depth_valid.sum().item())
                total_covered += int((depth_valid & covered).sum().item())
                preds = {"single": single_pred, "majority": maj_pred, "probability": prob_pred}
                for c in range(num_classes):
                    g_gt[c] += int(((gt == c) & eval_all).sum().item())
                    for m_name, p_t in preds.items():
                        inter_c, union_c, _ = class_iou(p_t, gt, eval_all, c)
                        g_inter[m_name][c] += inter_c
                        g_union[m_name][c] += union_c

        elapsed_s = time.perf_counter() - t_start
        cov_pct = total_covered / max(total_depth_valid, 1) * 100.0
        res_vs = {
            "voxel_size_m": vs,
            "total_voxels_3scenes": int(total_voxels),
            "avg_voxels_per_scene": int(round(total_voxels / len(scenes))),
            "coverage_pct": round(cov_pct, 2),
            "single_miou_pct": round(
                compute_metrics_from_accum(g_inter["single"], g_union["single"], class_names, g_gt)["miou"] * 100.0, 2
            ),
            "majority_miou_pct": round(
                compute_metrics_from_accum(g_inter["majority"], g_union["majority"], class_names, g_gt)["miou"] * 100.0, 2
            ),
            "probability_miou_pct": round(
                compute_metrics_from_accum(g_inter["probability"], g_union["probability"], class_names, g_gt)["miou"] * 100.0, 2
            ),
            "mapping_and_eval_sec": round(elapsed_s, 2),
        }
        ablation[str(vs)] = res_vs
        print(
            f"  voxel={vs:.2f}m | avg_voxels={res_vs['avg_voxels_per_scene']:>7d} | "
            f"cov={res_vs['coverage_pct']:5.2f}% | "
            f"single={res_vs['single_miou_pct']:5.2f}% | "
            f"maj={res_vs['majority_miou_pct']:5.2f}% | "
            f"prob={res_vs['probability_miou_pct']:5.2f}% | "
            f"time={res_vs['mapping_and_eval_sec']:.2f}s",
            flush=True,
        )

    out_dir = REPO_ROOT / "outputs/semantic_mapping/deploy"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "mapping_ablation_benchmark.json"
    out_json.write_text(
        json.dumps({"vectorization_speedup": speed_report, "voxel_ablation": ablation}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved ablation & speedup benchmark to {out_json}", flush=True)


if __name__ == "__main__":
    main()
