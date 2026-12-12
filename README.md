# Multi-View 3D Semantic Mapping & Hold-Out Evaluation

基于 RGB-D 语义分割（**GRSRNet-B / DFormerv2-B**）的多视角三维体素语义建图、跨帧融合与留出视角定量评估管线，在 **Apple Hypersim** 室内多视角序列上完成几何对齐验证、Open3D 点云滤波导出及多种融合策略对比。

---

## 1. 核心特性与工程亮点

- **三维几何对齐与误差核验（`hypersim_io.py`, `geometry.py`）**
  - 将 Apple Hypersim 径向距离（Euclidean ray distance）严格换算为光轴深度 $Z$。
  - 统一 OpenGL 相机坐标系（$+X$ 右, $+Y$ 上, $-Z$ 前）与针孔坐标系（$+X$ 右, $+Y$ 下, $+Z$ 前）的位姿约定。
  - 利用数据集逐像素三维世界坐标真值（`position.hdf5`）核验反投影精度：**3 个场景平均几何对齐误差 1.06 mm**。
- **向量化体素级跨帧语义融合（`run_hypersim_mapping.py`, `fusion.py`）**
  - 设计 **“帧内先聚合、跨帧等权”** 机制，缓解近处视角像素过密导致的单帧投票偏置。
  - 基于 21-bit 空间体素编码（`uint64`）与 NumPy 向量化分组聚合，实现 **跨帧多数投票（Majority Voting）** 与 **跨帧概率平均（Probability Averaging）** 两种融合策略。
  - 集成 **Open3D** 统计离群点滤波（`remove_statistical_outlier`）并导出二进制 `.ply` 语义与 RGB 点云。
- **留出视角定量评估（`metrics.py`, `query.py`）**
  - 完成 NYU40（`1~40 → 0~39`）标签映射，在未参与建图的留出视角上执行反投影体素查询，并**跨所有留出视角累计类别交并比（Intersection / Union）**后计算 mIoU 与地图覆盖率。

---

## 2. 定量实验结果（Apple Hypersim 零样本评估）

- **实验设置**：`ai_001_001`、`ai_001_002`、`ai_001_003` 共 3 个室内场景；每场景 7 帧建图、3 帧留出评估；体素分辨率 `0.05 m`；分割模型 `GRSRNet-B`（NYU Depth V2 权重）；统计 18 个真值共同类别。

| 评估口径 | 单帧 GRSRNet-B | 多数投票融合 | 概率均值融合 | 概率融合相对单帧 |
| :--- | :---: | :---: | :---: | :---: |
| **留出视角全体有效像素 mIoU** | 27.22% | 29.99% | **31.30%** | **+4.08%** |
| **地图覆盖区域有效像素 mIoU** | 28.34% | 31.32% | **32.60%** | **+4.26%** |
| **有效像素地图覆盖率** | — | 92.38%（确定投票 82.29%） | **92.38%** | — |

- **误差分析**：
  1. 多数投票在双视角分歧时产生约 **10.1%** 的平票未定像素（`-1`），而概率均值融合保留完整后验分布，有效消解平票并提升 **+1.31%** mIoU。
  2. `0.05 m` 体素网格量化使细小物体（如 `box`、`lamp`）边界易混入邻近背景标签，且留出视角边缘存在约 **7.6%** 的未观测盲区。

---

## 3. 点云可视化效果

### 场景 `ai_001_001`（RGB 点云 vs 语义融合点云）
![ai_001_001](assets/ai_001_001_mapping.png)

### 场景 `ai_001_003`（RGB 点云 vs 语义融合点云）
![ai_001_003](assets/ai_001_003_mapping.png)

---

## 4. 目录结构

```text
semantic_mapping/
├── assets/                      # 点云渲染可视化图
├── geometry.py                  # 反投影、刚体变换与体素量化
├── fusion.py                    # 多数投票与概率均值融合核心函数
├── query.py                     # 体素语义地图查询与覆盖率统计
├── metrics.py                   # 逐类交并比与 mIoU 计算
├── pointcloud_io.py             # ASCII PLY 点云导出工具
├── hypersim_io.py               # Hypersim 数据加载、径向深度转换与 3D 对齐核验
├── download_hypersim_subset.py  # HTTP Range 按需拉取 Hypersim 最小多视角子集
├── run_hypersim_mapping.py      # 端到端多视角建图、留出评估与 Open3D 导出主脚本
├── infer_one.py                 # 单帧分割推理与调色板导出示例
├── check_*.py                   # 分模块单元测试与合成/真值验证脚本
├── requirements.txt             # 运行依赖
└── README.md
```

---

## 5. 快速复现

```bash
# 1. 按需下载 Apple Hypersim 3 个场景最小多视角子集（约 14 MB）
python download_hypersim_subset.py

# 2. 运行端到端多视角语义建图、留出评估与 Open3D 点云导出
CUDA_VISIBLE_DEVICES=0 python run_hypersim_mapping.py \
  --model-type grsrnet_b \
  --checkpoint ../../checkpoints/trained/GRSRNet_Base_NYU.pth \
  --voxel-size 0.05
```
