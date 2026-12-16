"""Generate all 5 figures for README/docs and export compact full-res voxel data for WebGL showcase."""

import base64
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import open3d as o3d
import torch

DFORMER_ROOT = Path("/data/pengfei/DFormer")
REPO_ROOT = Path("/data/pengfei/rgbd-semantic-mapping")
sys.path.insert(0, str(DFORMER_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from hypersim_io import HypersimScene, verify_geometry_alignment
from run_mapping import (
    aggregate_single_frame_voxels,
    fuse_multiview_voxels,
    infer_frame_probabilities,
    load_segmentation_model,
    query_voxel_map_fast,
    unpack_voxel_keys,
)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 0.8


def draw_pipeline(out_path: Path):
    fig, ax = plt.subplots(figsize=(13.5, 3.2), dpi=200)
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    boxes = [
        (0.3, 0.85, 2.1, 1.5, "#F1F5F9", "#334155", "1. RGB-D Sequence",
         "Apple Hypersim\n7 map + 3 hold-out\n768x1024 + K, R, t"),
        (2.85, 0.85, 2.35, 1.5, "#EFF6FF", "#1D4ED8", "2. GRSRNet-B / ONNX",
         "480x640 -> 40-class probs\nORT-GPU CUDA + IOBinding\n30.56 ms (32.72 FPS)"),
        (5.65, 0.85, 2.3, 1.5, "#ECFEFF", "#0E7490", "3. 3D Alignment",
         "Radial -> Optical Z\nOpenGL -> Pinhole\nMean err: 1.06 mm"),
        (8.4, 0.85, 2.35, 1.5, "#F0FDF4", "#15803D", "4. Voxel Fusion",
         "21-bit uint64 + NumPy\nFrame-equal ProbAvg\n22.9x agg / 158.5x query"),
        (11.2, 0.85, 2.05, 1.5, "#FFF7ED", "#C2410C", "5. Map & Eval",
         "Open3D SOR (.ply)\nHold-out mIoU: 31.30%\n(+4.08%, cov 92.38%)"),
    ]
    for x, y, w, h, fc, ec, title, desc in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=1.6
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.30, title, ha="center", va="center",
                fontsize=10.2, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + 0.56, desc, ha="center", va="center",
                fontsize=8.3, color="#1E293B", linespacing=1.35)

    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][2] + 0.08
        x2 = boxes[i + 1][0] - 0.08
        ym = 1.6
        ax.annotate("", xy=(x2, ym), xytext=(x1, ym),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35",
                                    color="#475569", lw=1.6))

    ax.text(6.75, 2.85, "End-to-End Multi-View RGB-D 3D Semantic Mapping & Inference Pipeline",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color="#0F172A")
    ax.text(6.75, 0.30, "Zero-shot NYU-trained GRSRNet-B evaluated on Apple Hypersim  |  Voxel resolution: 0.05 m  |  RTX 4090 D",
            ha="center", va="center", fontsize=8.8, color="#64748B")

    plt.tight_layout(pad=0.2)
    plt.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_path, flush=True)


def draw_ablation_and_speedup(out_path: Path):
    ab_json = DFORMER_ROOT / "outputs/semantic_mapping/deploy/mapping_ablation_benchmark.json"
    dp_json = DFORMER_ROOT / "outputs/semantic_mapping/deploy/deploy_benchmark.json"
    ab = json.loads(ab_json.read_text())
    dp = json.loads(dp_json.read_text())

    fig, (ax1, ax3) = plt.subplots(1, 2, figsize=(12.6, 4.4), dpi=200)

    # Panel A: Voxel resolution ablation
    vs_keys = ["0.02", "0.05", "0.1"]
    labels = ["0.02 m\n(Fine)", "0.05 m\n(Default)", "0.10 m\n(Coarse)"]
    voxels_k = [ab["voxel_ablation"][k]["avg_voxels_per_scene"] / 1000.0 for k in vs_keys]
    miou_prob = [ab["voxel_ablation"][k]["probability_miou_pct"] for k in vs_keys]
    cov_pct = [ab["voxel_ablation"][k]["coverage_pct"] for k in vs_keys]

    x = np.arange(len(labels))
    bars = ax1.bar(x, voxels_k, width=0.45, color=["#93C5FD", "#2563EB", "#93C5FD"],
                   alpha=0.85, label="Avg Voxels / Scene (k)")
    ax1.set_ylabel("Avg Voxels per Scene (thousands)", color="#1D4ED8", fontsize=9.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.5)
    ax1.set_ylim(0, 235)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b, val in zip(bars, voxels_k):
        ax1.text(b.get_x() + b.get_width() / 2, val + 5, f"{val:.1f}k",
                 ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1E3A8A")

    ax2 = ax1.twinx()
    l1 = ax2.plot(x, miou_prob, color="#DC2626", marker="o", lw=2.2, ms=6.5, label="ProbAvg mIoU (%)")
    for xi, yi in zip(x, miou_prob):
        ax2.annotate(f"{yi:.2f}%", (xi, yi), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=8.8, fontweight="bold", color="#B91C1C")
    ax2.set_ylabel("Hold-out mIoU (%)", color="#B91C1C", fontsize=9.5, fontweight="bold")
    ax2.set_ylim(28.5, 34.0)
    ax2.spines["right"].set_color("#DC2626")

    ax1.set_title("Voxel Resolution Trade-off (3 Scenes, 18 Classes)", fontsize=10.8, fontweight="bold", pad=10)
    lines = [bars] + l1
    lbls = [h.get_label() for h in lines]
    ax1.legend(lines, lbls, loc="upper right", fontsize=8.5, frameon=True, facecolor="white")

    # Panel B: Speedup benchmark (log scale latency comparison)
    sp = ab["vectorization_speedup"]
    tasks = [
        "GRSRNet-B Inference\n(480x640, RTX 4090 D)",
        "Frame Voxel Agg.\n(768x1024, 786k pts)",
        "Hold-out Voxel Query\n(768x1024, 786k pts)",
    ]
    before_ms = [dp["pytorch_fp32"]["latency_ms"], sp["loop_agg_ms"], sp["loop_query_ms"]]
    after_ms = [dp["ort_gpu_fp32"]["latency_ms"], sp["vectorized_agg_ms"], sp["vectorized_query_ms"]]
    speedups = [dp["speedup_ort_fp32_vs_pt"], sp["agg_speedup_x"], sp["query_speedup_x"]]

    y = np.arange(len(tasks))
    h = 0.34
    ax3.barh(y - h / 2, before_ms, height=h, color="#94A3B8", label="Baseline (PyTorch / Python Loop)")
    ax3.barh(y + h / 2, after_ms, height=h, color="#0D9488", label="Optimized (ORT-GPU / 21-bit Vectorized)")
    ax3.set_xscale("log")
    ax3.set_yticks(y)
    ax3.set_yticklabels(tasks, fontsize=9)
    ax3.invert_yaxis()
    ax3.set_xlabel("Latency (ms, log scale — lower is better)", fontsize=9.5, fontweight="bold")
    ax3.set_xlim(10, 80000)
    ax3.grid(axis="x", linestyle="--", alpha=0.35)
    ax3.set_title("Runtime Optimization Benchmarks", fontsize=10.8, fontweight="bold", pad=10)

    for yi, b_ms, a_ms, s_x in zip(y, before_ms, after_ms, speedups):
        ax3.text(b_ms * 1.15, yi - h / 2, f"{b_ms:.1f} ms", va="center", fontsize=8.3, color="#475569")
        ax3.text(a_ms * 1.15, yi + h / 2, f"{a_ms:.1f} ms  ({s_x:.1f}x)", va="center",
                 fontsize=8.6, fontweight="bold", color="#0F766E")
    ax3.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white")

    plt.tight_layout(w_pad=2.5)
    plt.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_path, flush=True)


def draw_per_class_gain(out_path: Path):
    s = json.loads((DFORMER_ROOT / "outputs/semantic_mapping/hypersim_eval/summary.json").read_text())
    pc_s = s["global_metrics"]["all_valid"]["single"]["per_class"]
    pc_p = s["global_metrics"]["all_valid"]["probability"]["per_class"]
    rows = []
    for name, info in pc_s.items():
        if (info.get("gt_pixels") or 0) > 0:
            s_iou = info["iou"] * 100.0
            p_iou = pc_p.get(name, {}).get("iou", 0.0) * 100.0
            diff = p_iou - s_iou
            if abs(diff) >= 0.1 or s_iou > 1.0:
                rows.append((name, s_iou, p_iou, diff))
    rows.sort(key=lambda r: r[3], reverse=True)

    names = [r[0] for r in rows]
    diffs = [r[3] for r in rows]
    colors = ["#16A34A" if d >= 0 else "#DC2626" for d in diffs]

    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=200)
    y = np.arange(len(names))
    ax.barh(y, diffs, color=colors, alpha=0.85, height=0.65)
    ax.axvline(0, color="#334155", lw=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.2)
    ax.invert_yaxis()
    ax.set_xlabel("Hold-out IoU Change: Probability Fusion minus Single-Frame (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("Per-Class IoU Gain & Error Analysis (3 Hypersim Scenes, All Valid Pixels)", fontsize=11, fontweight="bold", pad=10)
    ax.set_xlim(-16, 37)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    for yi, (nm, s_i, p_i, d) in enumerate(rows):
        if d >= 0:
            ax.text(d + 0.6, yi, f"+{d:.1f}%  ({s_i:.1f}% -> {p_i:.1f}%)", va="center", fontsize=8.0, color="#14532D")
        else:
            ax.text(d - 0.6, yi, f"{d:.1f}%", va="center", ha="right", fontsize=8.0, color="#7F1D1D")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_path, flush=True)


def draw_3d_overview(out_path: Path):
    eval_dir = DFORMER_ROOT / "outputs/semantic_mapping/hypersim_eval"
    s = json.loads((eval_dir / "summary.json").read_text())
    align_by_scene = {}
    for a in s["geometry_alignment_mm"]:
        align_by_scene.setdefault(a["scene"], []).append(a["mean_error_mm"])

    scenes = ["ai_001_001", "ai_001_002", "ai_001_003"]
    views = [(26, -55), (24, -40), (28, -62)]

    fig = plt.figure(figsize=(12.2, 11.5), dpi=180)
    for row, (sc, (elev, azim)) in enumerate(zip(scenes, views)):
        pcd_rgb = o3d.io.read_point_cloud(str(eval_dir / sc / "fused_rgb_o3d.ply"))
        pcd_sem = o3d.io.read_point_cloud(str(eval_dir / sc / "fused_semantic_o3d.ply"))
        pts = np.asarray(pcd_rgb.points)
        c_rgb = np.asarray(pcd_rgb.colors)
        c_sem = np.asarray(pcd_sem.colors)
        n_total = len(pts)

        if n_total > 32000:
            idx = np.random.default_rng(42).choice(n_total, 32000, replace=False)
            pts, c_rgb, c_sem = pts[idx], c_rgb[idx], c_sem[idx]
        pts_c = pts - pts.mean(axis=0)
        max_r = np.ptp(pts_c, axis=0).max() / 2.0
        err_mm = float(np.mean(align_by_scene.get(sc, [0.0])))
        cov = s["scenes"][sc]["holdout_coverage_rate"] * 100.0
        p_miou = s["scenes"][sc]["metrics"]["all_valid"]["probability"]["miou"] * 100.0

        for col, (colors, title) in enumerate([
            (c_rgb, f"{sc} — Fused RGB ({n_total:,} voxels, align {err_mm:.2f} mm)"),
            (c_sem, f"{sc} — Semantic Map (cov {cov:.1f}%, hold-out mIoU {p_miou:.1f}%)"),
        ]):
            ax = fig.add_subplot(3, 2, row * 2 + col + 1, projection="3d")
            ax.scatter(pts_c[:, 0], pts_c[:, 1], pts_c[:, 2], c=colors, s=1.6, alpha=0.92, linewidths=0)
            ax.view_init(elev=elev, azim=azim)
            ax.set_axis_off()
            ax.set_title(title, fontsize=10, fontweight="bold", pad=2)
            ax.set_xlim(-max_r, max_r)
            ax.set_ylim(-max_r, max_r)
            ax.set_zlim(-max_r, max_r)

    plt.subplots_adjust(wspace=0.02, hspace=0.14)
    plt.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_path, flush=True)


def run_2d_qualitative_and_export_webgl_data(out_2d_path: Path, out_webgl_json: Path):
    os.chdir(DFORMER_ROOT)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, class_names, palette_rgb, cfg = load_segmentation_model(
        "grsrnet_b", DFORMER_ROOT / "checkpoints/trained/GRSRNet_Base_NYU.pth", device
    )
    num_classes = len(class_names)
    pal_256 = np.zeros((256, 3), dtype=np.uint8)
    pal_256[:num_classes] = palette_rgb
    pal_256[255] = [30, 30, 30]  # ignore / uncovered dark gray

    dataset_root = DFORMER_ROOT / "datasets/Hypersim_subset"
    eval_summary = json.loads((DFORMER_ROOT / "outputs/semantic_mapping/hypersim_eval/summary.json").read_text())
    align_by_scene = {}
    for a in eval_summary["geometry_alignment_mm"]:
        align_by_scene.setdefault(a["scene"], []).append(a["mean_error_mm"])

    map_frames = [0, 2, 6, 8, 12, 14, 18]
    qual_rows = []
    webgl_scenes = {}

    for sc_name in ["ai_001_001", "ai_001_002", "ai_001_003"]:
        sc = HypersimScene(dataset_root / sc_name)
        recs = []
        for fid in map_frames:
            fr = sc.load_frame(fid)
            probs = infer_frame_probabilities(model, fr["rgb"], fr["depth_z"].numpy(), cfg, device)
            recs.append(aggregate_single_frame_voxels(fr, probs, 0.05))
        vmap = fuse_multiview_voxels(recs, num_classes)

        # Open3D SOR filter to get clean points for WebGL showcase
        v_idx = unpack_voxel_keys(vmap["keys"])
        centers = (v_idx.astype(np.float64) + 0.5) * 0.05
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(centers)
        _, inliers = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        inliers = np.asarray(inliers, dtype=np.int64)

        pts = centers[inliers]
        rgb_u8 = np.rint(vmap["rgb"][inliers] * 255.0).astype(np.uint8)
        prob_lbl = vmap["prob_labels"][inliers].astype(np.uint8)
        maj_raw = vmap["majority_labels"][inliers]
        maj_lbl = np.where(maj_raw >= 0, maj_raw, 255).astype(np.uint8)
        hits_u8 = np.clip(vmap["obs_counts"][inliers], 1, 255).astype(np.uint8)

        # Keep up to 36,000 points per scene so docs/index.html stays crisp & fast (<2.5 MB total)
        n_full = len(pts)
        if n_full > 36000:
            sel = np.random.default_rng(123).choice(n_full, 36000, replace=False)
            pts, rgb_u8, prob_lbl, maj_lbl, hits_u8 = pts[sel], rgb_u8[sel], prob_lbl[sel], maj_lbl[sel], hits_u8[sel]

        low, high = np.percentile(pts, (1.0, 99.0), axis=0)
        centered = (pts - (low + high) / 2.0).astype(np.float32)
        span = float(np.linalg.norm(high - low)) or 1.0

        def b64(arr):
            return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")

        sc_m = eval_summary["scenes"][sc_name]
        webgl_scenes[sc_name] = {
            "name": sc_name,
            "total_voxels": int(n_full),
            "shown_voxels": int(len(pts)),
            "span": round(span, 4),
            "align_mm": round(float(np.mean(align_by_scene.get(sc_name, [0.0]))), 2),
            "coverage_pct": round(sc_m["holdout_coverage_rate"] * 100.0, 2),
            "single_miou": round(sc_m["metrics"]["all_valid"]["single"]["miou"] * 100.0, 2),
            "majority_miou": round(sc_m["metrics"]["all_valid"]["majority"]["miou"] * 100.0, 2),
            "prob_miou": round(sc_m["metrics"]["all_valid"]["probability"]["miou"] * 100.0, 2),
            "max_hits": int(hits_u8.max()),
            "xyz": b64(centered),
            "rgb": b64(rgb_u8),
            "prob": b64(prob_lbl),
            "maj": b64(maj_lbl),
            "hits": b64(hits_u8),
        }

        # Render 2D hold-out comparison for ai_001_001 (frame 10) and ai_001_003 (frame 10)
        if sc_name in ("ai_001_001", "ai_001_003"):
            fr = sc.load_frame(10)
            probs = infer_frame_probabilities(model, fr["rgb"], fr["depth_z"].numpy(), cfg, device)
            single_pred = probs.argmax(axis=0).astype(np.uint8)
            maj_pred, prob_pred, _ = query_voxel_map_fast(vmap, fr, 0.05)
            maj_vis = np.where(maj_pred.numpy() >= 0, maj_pred.numpy(), 255).astype(np.uint8)
            prob_vis = np.where(prob_pred.numpy() >= 0, prob_pred.numpy(), 255).astype(np.uint8)
            gt_vis = fr["gt"].numpy().astype(np.uint8)
            qual_rows.append((sc_name, 10, fr["rgb"], pal_256[gt_vis], pal_256[single_pred], pal_256[maj_vis], pal_256[prob_vis]))

    # Plot 2D qualitative comparison
    fig, axes = plt.subplots(len(qual_rows), 5, figsize=(15.5, 5.4), dpi=180)
    col_titles = [
        "Hold-out RGB",
        "Ground Truth (NYU40)",
        "Single-Frame GRSRNet-B",
        "3D Map: Majority Vote",
        "3D Map: Prob. Averaging",
    ]
    for r, (sc_name, fid, rgb, gt_img, s_img, m_img, p_img) in enumerate(qual_rows):
        imgs = [rgb, gt_img, s_img, m_img, p_img]
        for c, im in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10.5, fontweight="bold", pad=6)
            if c == 0:
                ax.set_ylabel(f"{sc_name}\nframe {fid:04d}", fontsize=9.5, fontweight="bold")
    fig.suptitle("Hold-out View Qualitative Comparison (Dark Gray = Uncovered / Tie / Ignored)",
                 fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96], w_pad=0.4, h_pad=0.5)
    plt.savefig(out_2d_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_2d_path, flush=True)

    payload = {
        "class_names": class_names,
        "palette": palette_rgb.tolist(),
        "global": {
            "align_mm": 1.06,
            "coverage_pct": 92.38,
            "single_miou": 27.22,
            "majority_miou": 29.99,
            "prob_miou": 31.30,
            "ort_fps": 32.72,
        },
        "scenes": webgl_scenes,
    }
    out_webgl_json.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Saved WebGL payload: {out_webgl_json} ({out_webgl_json.stat().st_size/1024**2:.2f} MB)", flush=True)


def main():
    assets = REPO_ROOT / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    draw_pipeline(assets / "pipeline.png")
    draw_ablation_and_speedup(assets / "ablation_and_speedup.png")
    draw_per_class_gain(assets / "per_class_iou_gain.png")
    draw_3d_overview(assets / "scenes_3d_overview.png")
    run_2d_qualitative_and_export_webgl_data(
        assets / "holdout_qualitative_2d.png",
        REPO_ROOT / "docs" / "scenes_payload.json",
    )


if __name__ == "__main__":
    main()
