"""Export GRSRNet-B to ONNX (with adaptive_avg_pool2d -> static avg_pool2d patch),
verify numerical accuracy, and benchmark PyTorch / ONNXRuntime-GPU / TensorRT."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_mapping import load_segmentation_model


@contextmanager
def patch_adaptive_avg_pool2d_for_onnx():
    """Replace F.adaptive_avg_pool2d with exact static F.avg_pool2d during ONNX export."""
    orig_fn = F.adaptive_avg_pool2d

    def _onnx_safe_adaptive_avg_pool2d(input, output_size):
        if isinstance(output_size, int):
            oh, ow = output_size, output_size
        else:
            oh, ow = int(output_size[0]), int(output_size[1])
        ih, iw = int(input.shape[-2]), int(input.shape[-1])
        if ih % oh == 0 and iw % ow == 0:
            kh, kw = ih // oh, iw // ow
            return F.avg_pool2d(input, kernel_size=(kh, kw), stride=(kh, kw))
        return orig_fn(input, output_size)

    F.adaptive_avg_pool2d = _onnx_safe_adaptive_avg_pool2d
    try:
        yield
    finally:
        F.adaptive_avg_pool2d = orig_fn


def benchmark_torch(model, rgb, depth, use_fp16: bool, warmup: int = 20, iters: int = 80):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(warmup):
            with torch.cuda.amp.autocast(enabled=use_fp16, dtype=torch.float16):
                _ = model(rgb, depth)
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            with torch.cuda.amp.autocast(enabled=use_fp16, dtype=torch.float16):
                out = model(rgb, depth)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t0) / iters

    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    return out.float().cpu().numpy(), {
        "latency_ms": round(elapsed * 1000.0, 3),
        "fps": round(1.0 / elapsed, 2),
        "peak_vram_mb": round(peak_mb, 1),
    }


def export_onnx(model, rgb, depth, onnx_path: Path, opset: int = 17):
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), patch_adaptive_avg_pool2d_for_onnx():
        torch.onnx.export(
            model,
            (rgb, depth),
            str(onnx_path),
            input_names=["rgb", "depth"],
            output_names=["logits"],
            opset_version=opset,
            do_constant_folding=False,
        )
    onnx.checker.check_model(str(onnx_path))
    size_mb = onnx_path.stat().st_size / (1024**2)
    print(f"[ONNX] Exported & verified: {onnx_path} ({size_mb:.1f} MB)", flush=True)
    return size_mb


def benchmark_ort_gpu(onnx_path: Path, ref_out: np.ndarray, rgb_np: np.ndarray, depth_np: np.ndarray,
                      warmup: int = 20, iters: int = 80, use_fp16_io: bool = False):
    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=providers)
    active = sess.get_providers()

    dtype = np.float16 if use_fp16_io else np.float32
    io_binding = sess.io_binding()
    rgb_ort = ort.OrtValue.ortvalue_from_numpy(rgb_np.astype(dtype), "cuda", 0)
    depth_ort = ort.OrtValue.ortvalue_from_numpy(depth_np.astype(dtype), "cuda", 0)
    io_binding.bind_ortvalue_input("rgb", rgb_ort)
    io_binding.bind_ortvalue_input("depth", depth_ort)
    io_binding.bind_output("logits", "cuda", 0)

    for _ in range(warmup):
        sess.run_with_iobinding(io_binding)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        sess.run_with_iobinding(io_binding)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) / iters

    ort_out = io_binding.copy_outputs_to_cpu()[0].astype(np.float32)
    diff = np.abs(ort_out - ref_out)
    top1_agree = float((ort_out.argmax(axis=1) == ref_out.argmax(axis=1)).mean())
    return {
        "providers": active,
        "latency_ms": round(elapsed * 1000.0, 3),
        "fps": round(1.0 / elapsed, 2),
        "max_abs_diff": round(float(diff.max()), 5),
        "mean_abs_diff": round(float(diff.mean()), 5),
        "top1_pixel_agreement": round(top1_agree * 100.0, 3),
    }


def build_and_benchmark_trt(onnx_path: Path, engine_path: Path, ref_out: np.ndarray,
                            rgb_np: np.ndarray, depth_np: np.ndarray,
                            fp16: bool, warmup: int = 30, iters: int = 100):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError("ONNX parse failed:\n" + "\n".join(errs))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)

    t_build = time.perf_counter()
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("TensorRT engine build failed.")
    build_sec = time.perf_counter() - t_build

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized_engine))
    engine_mb = engine_path.stat().st_size / (1024**2)
    print(f"[TRT {'FP16' if fp16 else 'FP32'}] Built {engine_path} ({engine_mb:.1f} MB) in {build_sec:.1f}s", flush=True)

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(bytes(serialized_engine))
    context = engine.create_execution_context()

    d_rgb = torch.from_numpy(rgb_np).cuda().contiguous()
    d_depth = torch.from_numpy(depth_np).cuda().contiguous()
    out_shape = tuple(engine.get_tensor_shape("logits"))
    d_out = torch.empty(out_shape, dtype=torch.float32, device="cuda")

    context.set_tensor_address("rgb", int(d_rgb.data_ptr()))
    context.set_tensor_address("depth", int(d_depth.data_ptr()))
    context.set_tensor_address("logits", int(d_out.data_ptr()))
    stream = torch.cuda.current_stream()

    for _ in range(warmup):
        context.execute_async_v3(stream_handle=int(stream.cuda_stream))
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        context.execute_async_v3(stream_handle=int(stream.cuda_stream))
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) / iters

    trt_out = d_out.cpu().numpy()
    diff = np.abs(trt_out - ref_out)
    top1_agree = float((trt_out.argmax(axis=1) == ref_out.argmax(axis=1)).mean())

    return {
        "engine_path": str(engine_path),
        "engine_size_mb": round(engine_mb, 1),
        "build_sec": round(build_sec, 1),
        "latency_ms": round(elapsed * 1000.0, 3),
        "fps": round(1.0 / elapsed, 2),
        "max_abs_diff": round(float(diff.max()), 5),
        "mean_abs_diff": round(float(diff.mean()), 5),
        "top1_pixel_agreement": round(top1_agree * 100.0, 3),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-type", choices=["grsrnet_b", "dformerv2_b"], default="grsrnet_b")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints/trained/GRSRNet_Base_NYU.pth",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "outputs/semantic_mapping/deploy",
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--skip-trt", action="store_true")
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"Device: {gpu_name}", flush=True)

    model, _, _, _ = load_segmentation_model(args.model_type, args.checkpoint, device)
    torch.manual_seed(0)
    rgb = torch.randn(1, 3, 480, 640, device=device, dtype=torch.float32)
    depth = torch.randn(1, 3, 480, 640, device=device, dtype=torch.float32)

    ref_out, pt_fp32 = benchmark_torch(model, rgb, depth, use_fp16=False)
    fp16_out, pt_fp16 = benchmark_torch(model, rgb, depth, use_fp16=True)
    pt_fp16_diff = np.abs(fp16_out - ref_out)
    pt_fp16["max_abs_diff"] = round(float(pt_fp16_diff.max()), 5)
    pt_fp16["mean_abs_diff"] = round(float(pt_fp16_diff.mean()), 5)
    pt_fp16["top1_pixel_agreement"] = round(
        float((fp16_out.argmax(axis=1) == ref_out.argmax(axis=1)).mean()) * 100.0, 3
    )

    print(f"[PyTorch FP32] {pt_fp32}", flush=True)
    print(f"[PyTorch FP16] {pt_fp16}", flush=True)

    onnx_path = args.out_dir / f"{args.model_type}_480x640.onnx"
    onnx_mb = export_onnx(model, rgb, depth, onnx_path, opset=args.opset)

    rgb_np = rgb.cpu().numpy()
    depth_np = depth.cpu().numpy()
    ort_fp32 = benchmark_ort_gpu(onnx_path, ref_out, rgb_np, depth_np)
    print(f"[ORT-GPU FP32] {ort_fp32}", flush=True)

    report = {
        "gpu": gpu_name,
        "model_type": args.model_type,
        "input_shape": [1, 3, 480, 640],
        "onnx_path": str(onnx_path),
        "onnx_size_mb": round(onnx_mb, 1),
        "pytorch_fp32": pt_fp32,
        "pytorch_fp16": pt_fp16,
        "ort_gpu_fp32": ort_fp32,
    }

    if not args.skip_trt:
        report["tensorrt_fp32"] = build_and_benchmark_trt(
            onnx_path, args.out_dir / f"{args.model_type}_fp32.engine", ref_out, rgb_np, depth_np, fp16=False
        )
        report["tensorrt_fp16"] = build_and_benchmark_trt(
            onnx_path, args.out_dir / f"{args.model_type}_fp16.engine", ref_out, rgb_np, depth_np, fp16=True
        )
        print(f"[TRT FP32] {report['tensorrt_fp32']}", flush=True)
        print(f"[TRT FP16] {report['tensorrt_fp16']}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "deploy_benchmark.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved benchmark report to {out_json}", flush=True)


if __name__ == "__main__":
    main()
