# Multi-View 3D Semantic Mapping, Evaluation & ONNX Deployment

基于自研 RGB-D 语义分割模型 **GRSRNet-B** 的多视角三维体素语义建图、留出视角定量评估与 **ONNX / ONNXRuntime-GPU** 推理部署加速管线。在 **Apple Hypersim** 室内多视角序列上完成几何对齐核验、向量化体素融合提速、体素分辨率消融及推理部署基准测试。

---

## 1. 核心特性与工程亮点

- **三维几何对齐与数值核验（`hypersim_io.py`, `geometry.py`）**
  - 完成 Apple Hypersim 径向距离到光轴深度 $Z$ 的几何换算，统一 OpenGL 相机系与标准针孔坐标系约定。
  - 利用数据集逐像素三维位置真值（`position.hdf5`）核验反投影精度：**3 个场景平均几何对齐误差 1.06 mm**。
- **向量化体素级跨帧语义融合（`run_hypersim_mapping.py`, `fusion.py`）**
  - 针对近处视角像素过密导致的投票偏置，设计 **“帧内先聚合、跨帧等权”** 机制。
  - 采用 **21-bit 空间体素编码（`uint64`）+ NumPy 向量化分组聚合** 替代逐像素 Python 字典循环，单帧（`768×1024`）体素聚合提速 **22.9×**，留出视角查询提速 **158.5×**。
  - 集成 **Open3D** 统计离群点滤波（`remove_statistical_outlier`）与二进制 `.ply` 语义/RGB 点云导出。
- **ONNX 算子适配与 GPU 推理加速（`export_onnx_trt.py`）**
  - 定位并修复 `GRSRNet-B` 中 CGR 模块 `adaptive_avg_pool2d` 在 ONNX 追踪时因输入静态形状不可见导致的导出报错，在导出期等价替换为静态 `avg_pool2d` 并通过 `onnx.checker` 校验。
  - 基于 **ONNXRuntime-GPU（CUDAExecutionProvider + IOBinding + 全图优化）** 实现 `480×640` 双模态推理加速：**单帧延迟由 77.23 ms 降至 30.56 ms（延迟降低 60.4%，吞吐由 12.95 FPS 提升至 32.72 FPS，提速 2.53×）**；同时提供 TensorRT / Jetson 一键编译接口。

---

## 2. 定量实验与工程基准

### 2.1 多视角语义融合留出视角评估（Apple Hypersim 3 场景 / 18 共同类别，`0.05 m`）

| 评估口径 | 单帧 GRSRNet-B | 多数投票融合 | 概率均值融合 | 概率融合相对单帧 |
| :--- | :---: | :---: | :---: | :---: |
| **留出视角全体有效像素 mIoU** | 27.22% | 29.99% | **31.30%** | **+4.08%** |
| **地图覆盖区域有效像素 mIoU** | 28.34% | 31.32% | **32.60%** | **+4.26%** |
| **有效像素地图覆盖率** | — | 92.38%（确定投票 82.29%） | **92.38%** | — |

### 2.2 体素分辨率消融实验（精度 vs 覆盖率 vs 存储）

| 体素边长 `voxel_size` | 场均体素数 | 留出覆盖率 | 单帧 mIoU | 多数投票 mIoU | 概率均值 mIoU |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.02 m` | 196,179 | 91.45% | 27.32% | 30.65% | **32.13%** |
| **`0.05 m`（默认）** | **36,670（-81.3%）** | **92.38%** | 27.32% | 30.00% | **31.24%** |
| `0.10 m` | 9,814 | 93.31% | 27.32% | 29.40% | 30.56% |

### 2.3 工程性能加速基准（RTX 4090 D）

| 优化模块 | 优化前（基线） | 优化后 | 加速比 / 收益 |
| :--- | :---: | :---: | :---: |
| **GRSRNet-B 推理（`480×640`）** | PyTorch FP32：`77.23 ms` (`12.95 FPS`) | ORT-GPU FP32：`30.56 ms` (`32.72 FPS`) | **2.53×（延迟 -60.4%，像素一致率 98.81%）** |
| **单帧体素聚合（`768×1024`）** | Python 字典循环：`13,190.1 ms` | 21-bit 编码 + NumPy 向量化：`575.6 ms` | **22.9×** |
| **留出视角体素查询（`768×1024`）** | Python 字典循环：`9,513.9 ms` | `searchsorted` 向量化查询：`60.0 ms` | **158.5×** |

---

## 3. 点云可视化效果

### 场景 `ai_001_001`（RGB 点云 vs 语义融合点云）
![ai_001_001](assets/ai_001_001_mapping.png)

### 场景 `ai_001_003`（RGB 点云 vs 语义融合点云）
![ai_001_003](assets/ai_001_003_mapping.png)

---

## 4. 快速复现

```bash
# 1. 下载 Apple Hypersim 3 场景最小多视角子集（约 14 MB）
python download_hypersim_subset.py

# 2. 端到端多视角语义建图、留出评估与 Open3D 点云导出
CUDA_VISIBLE_DEVICES=0 python run_hypersim_mapping.py --voxel-size 0.05

# 3. 向量化加速对比 + 体素分辨率（0.02 / 0.05 / 0.10 m）消融
CUDA_VISIBLE_DEVICES=0 python benchmark_mapping_ablation.py

# 4. 导出 GRSRNet-B ONNX 并执行 ONNXRuntime-GPU 基准测试
CUDA_VISIBLE_DEVICES=0 python export_onnx_trt.py --skip-trt

# 5. （可选，在装有 TensorRT 的主机或 Jetson 上一键构建 FP16 引擎）
trtexec --onnx=../../outputs/semantic_mapping/deploy/grsrnet_b_480x640.onnx \
        --saveEngine=grsrnet_b_fp16.engine --fp16
```
