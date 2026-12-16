# RGB-D Multi-View 3D Semantic Mapping

基于 RGB-D 语义分割模型（**GRSRNet-B**）的多视角三维体素语义建图、留出视角评估与 ONNXRuntime-GPU 推理加速管线。

项目针对室内多视角 RGB-D 序列（Apple Hypersim）完成从几何对齐核验、向量化体素融合到模型部署加速的完整闭环，并提供基于原生 WebGL 的多场景交互式三维点云浏览页（`docs/index.html`，支持开启 GitHub Pages 在线查看）。

![Pipeline](assets/pipeline.png)

---

## 1. 定性效果与三维可视化

### 留出视角 2D 语义纠错对比
在未参与建图的留出视角上，将融合后的三维体素地图反投影查回二维并与单帧预测对比（暗灰色表示未覆盖盲区或多数投票平票像素）：

![Hold-out 2D Qualitative Comparison](assets/holdout_qualitative_2d.png)

### 三场景三维语义地图总览（0.05 m 体素 + Open3D 离群点滤波）
![3D Scenes Overview](assets/scenes_3d_overview.png)

- **交互式三维浏览**：在线浏览 [3D 交互式语义地图](https://fei737.github.io/multiview-rgbd-semantic-mapping/)（或本地打开 [docs/index.html](docs/index.html)），支持 3 个场景切换、`Prob. Fusion / Majority Vote / Fused RGB / View Support` 四种着色模式、按最低观测帧数过滤以及点击类别单独高亮。

---

## 2. 定量实验与工程性能基准

### 2.1 留出视角评估（Apple Hypersim 3 场景 × 7 建图帧 / 3 留出帧，18 个真值共同类别）
- 几何对齐精度（对照数据集逐像素 `position.hdf5` 真值）：三场景平均误差 **1.06 mm**（`0.67 / 0.99 / 1.51 mm`）。

| 评估口径 | 单帧 GRSRNet-B | 多数投票融合 | 概率均值融合 | 概率融合增益 |
| :--- | :---: | :---: | :---: | :---: |
| 留出视角全体有效像素 mIoU | 27.22% | 29.99% | **31.30%** | **+4.08%** |
| 地图覆盖区域有效像素 mIoU | 28.34% | 31.32% | **32.60%** | **+4.26%** |
| 有效像素地图覆盖率 | — | 92.38%（确定投票 82.29%） | **92.38%** | — |

### 2.2 体素分辨率消融与运行时加速（RTX 4090 D）

![Ablation and Speedup](assets/ablation_and_speedup.png)

| 优化项 | 基线 | 优化后 | 收益 |
| :--- | :---: | :---: | :---: |
| GRSRNet-B 推理（`480×640`） | PyTorch FP32：`77.23 ms` (`12.95 FPS`) | ORT-GPU FP32：`30.56 ms` (`32.72 FPS`) | **延迟 -60.4%（2.53×）**，一致率 98.81% |
| 单帧体素聚合（`768×1024`） | Python 字典循环：`13,190.1 ms` | 21-bit 编码 + NumPy 向量化：`575.6 ms` | **22.9×** |
| 留出视角体素查询（`768×1024`） | Python 字典循环：`9,513.9 ms` | `searchsorted` 向量化查询：`60.0 ms` | **158.5×** |
| 体素分辨率（`0.02 → 0.05 m`） | 场均 `196,179` 体素，mIoU `32.13%` | 场均 `36,670` 体素，mIoU `31.24%` | **存储 -81.3%**，覆盖率 `92.38%` |

---

## 3. 逐类误差分析

![Per-class IoU Gain](assets/per_class_iou_gain.png)

1. **多视角互补显著修正单帧误检**：`towel`（+29.4%）、`sink`（+27.4%）、`bathtub`（+17.2%）、`mirror`（+15.8%）等存在局部遮挡或反光的物体提升明显。
2. **平票消解**：多数投票在双视角意见分歧时产生约 **10.1%** 的平票未定像素（确定覆盖率从 92.38% 降至 82.29%）；概率均值融合保留完整后验分布，消除了平票并带来 +1.31% 的额外提升。
3. **当前瓶颈**：留出视角边缘存在约 **7.6%** 未观测盲区，拉低了 `wall/floor` 在全体有效像素口径下的召回；`0.05 m` 体素量化会使 `box` 等细小物体边缘混入相邻背景标签。

---

## 4. 关键实现说明

- **几何对齐（`src/hypersim_io.py`, `src/geometry.py`）**：将 Hypersim 光心径向距离换算为光轴深度 $Z = d / \sqrt{((u-c_x)/f_x)^2 + ((v-c_y)/f_y)^2 + 1}$，通过右乘 $\text{diag}(1,-1,-1)$ 将 OpenGL 相机系转换为针孔系，并按 `meters_per_asset_unit` 统一米制尺度。
- **帧内先聚合、跨帧等权（`scripts/run_mapping.py`）**：避免近处视角像素过密主导跨帧投票；将三维体素索引偏移 $2^{20}$ 后按每维 21 bit 打包为 `uint64`（零冲突、可排序），配合 `np.unique` 与 `np.searchsorted` 完成向量化聚合与查询。
- **ONNX 算子适配（`scripts/export_onnx.py`）**：导出 GRSRNet-B 时，CGR 模块中的 `F.adaptive_avg_pool2d` 因前序操作导致静态输入尺寸不可见而触发追踪报错，通过在导出上下文中按整除步长等价替换为静态 `F.avg_pool2d` 实现无损导出，并通过 `onnx.checker` 校验；脚本同时保留 TensorRT FP16 引擎构建接口。

---

## 5. 目录结构与运行方式

```text
rgbd-semantic-mapping/
├── src/               # 核心模块：geometry / fusion / metrics / hypersim_io / query
├── scripts/           # 管线脚本：download_hypersim / run_mapping / run_ablation / export_onnx
├── tests/             # 单元测试（几何反投影、负坐标编码、平票与累计 mIoU）
├── assets/            # 管线图、2D/3D 可视化图、消融与误差分析图
├── docs/              # 原生 WebGL 多场景交互式 3D 展示页（可直接开 GitHub Pages）
├── requirements.txt
└── README.md
```

```bash
# 安装依赖 & 运行单元测试
pip install -r requirements.txt
python -m unittest discover -s tests -v

# 1. 按需拉取 Apple Hypersim 3 场景最小子集（约 14 MB）
python scripts/download_hypersim.py

# 2. 运行多视角建图、留出评估与 Open3D 点云导出
CUDA_VISIBLE_DEVICES=0 python scripts/run_mapping.py --voxel-size 0.05

# 3. 运行向量化测速与 0.02/0.05/0.10 m 体素消融
CUDA_VISIBLE_DEVICES=0 python scripts/run_ablation.py

# 4. 导出 ONNX 并运行 ONNXRuntime-GPU 推理加速基准
CUDA_VISIBLE_DEVICES=0 python scripts/export_onnx.py --skip-trt
```
