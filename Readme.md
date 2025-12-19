# FedGeo - 基于DINOv2的地理位置图像聚类系统

## 项目简介

FedGeo是一个基于DINOv2预训练模型的地理位置图像聚类系统，主要用于无人机航拍图像的地理位置识别和聚类分析。

## ✨ 主要特性

- 🚁 **无人机图像处理**: 专门针对无人机航拍图像优化的聚类系统
- 🧠 **DINOv2深度学习**: 使用先进的DINOv2预训练模型进行特征提取
- 🎯 **智能代表选择**: DBSCAN和KMeans算法自动选择代表性图像
- 📊 **丰富可视化**: 提供t-SNE、PCA等多种降维可视化方案
- 🔄 **完整工作流**: 从原始图像到聚类结果的端到端处理
- ⚡ **GPU加速**: 支持CUDA加速，大幅提升处理速度
- 🛠️ **灵活配置**: 支持多种参数调优和算法选择
- 📈 **聚类分析**: 提供轮廓分析、聚类质量评估等分析工具

## 快速开始

### 环境配置（推荐使用conda）

```bash
# 1. 创建conda环境
conda env create -f environment.yml

# 2. 激活环境
conda activate fedgeo

# 3. 验证安装
python -c "import torch; print(f'PyTorch版本: {torch.__version__}')"
```

详细的环境配置说明请查看：[README_conda.md](README_conda.md)

## 系统架构

### 核心组件

1. **DINOv2特征提取器** (`frozen_dinov2_extractor.py`)
2. **代表性图像选择器** (`select_representative_images.py`)
3. **地点聚类器** (`select_locations.py`)
4. **可视化系统** (`visual_cluster.py`)
5. **数据集重组器** (`de_center_dataset.py`)

## 工作流程

1. **特征提取** - 使用DINOv2模型提取图像特征
2. **选择代表图像** - 使用DBSCAN选择每个地点的代表性图像
3. **地点聚类** - 基于代表性特征进行地点聚类
4. **数据集重组** - 根据聚类结果重组数据集结构

## 使用方法

### 1. 准备数据集
将无人机图像数据集按照以下结构组织：
```
University-Release/
└── train/
    └── drone/
        ├── 0001/          # 地点1
        │   ├── image-01.jpeg
        │   ├── image-02.jpeg
        │   └── ...
        ├── 0002/          # 地点2
        │   ├── image-01.jpeg
        │   └── ...
        └── ...
```

### 2. 修改配置
编辑 `config.py` 文件，设置正确的路径和参数：
```python
# 主要配置项
SOURCE_DIR = r"G:\Dataset\University-Release\train\drone"  # 源数据路径
FEATURES_DIR = r"D:\CVGL\FedGeo\features"                 # 特征保存路径
OUTPUT_DIR = r"D:\CVGL\FedGeo\output"                     # 输出路径
N_REPRESENTATIVES = 3                                      # 每个地点的代表图像数
N_CLUSTERS = 50                                           # 聚类数量
```

### 3. 运行完整流程
```bash
# 激活环境
conda activate fedgeo

# 方法1: 逐步运行（推荐用于调试）
# 步骤1: 特征提取
python frozen_dinov2_extractor.py

# 步骤2: 选择代表图像
python select_representative_images.py

# 步骤3: 地点聚类（基础版本）
python select_locations.py

# 步骤3: 地点聚类（完整可视化版本）
python visual_cluster.py

# 步骤4: 数据集重组
python de_center_dataset.py
```

### 4. 输出结果说明

#### Step 1 输出
- `features/dino_features/train/drone/step1_features.pkl`
- 包含每个地点的所有图像特征向量

#### Step 2 输出
- `features/dino_features/train/drone/step2_representatives.pkl`
- 每个地点选择的3张代表性图像的特征

#### Step 3 输出
- `features/dino_features/train/drone/step3_clustering.pkl`
- 聚类结果和统计信息
- `output/cluster_visualizations/` - 可视化图表文件夹
  - `clustering_tsne_points.png` - t-SNE散点图
  - `clustering_pca_points.png` - PCA散点图
  - `cluster_heatmap.png` - 聚类热力图
  - `cluster_sizes.png` - 聚类大小分布
  - `silhouette_analysis.png` - 轮廓分析图

#### Step 4 输出
- `output/clustered_locations/` - 按聚类组织的文件夹结构
  - `cluster_00/` - 聚类0的所有地点
  - `cluster_01/` - 聚类1的所有地点
  - `...` - 其他聚类文件夹

### 5. 参数调优建议

#### 聚类数量优化
```python
# 在 select_locations.py 中设置
find_optimal = True  # 自动寻找最优聚类数
max_clusters = 60    # 最大聚类数
min_clusters = 30    # 最小聚类数
```

#### 代表图像数量调整
```python
# 在 select_representative_images.py 中设置
n_representatives = 3  # 每个地点的代表图像数量
```

#### 可视化参数
```python
# 在 visual_cluster.py 中设置
n_clusters_to_show = 20           # 显示的聚类数量
max_images_per_cluster = 15       # 每个聚类显示的最大图像数
```

## 项目结构

```
FedGeo/
├── data/                           # 数据集目录（用户数据）
├── features/                       # 特征文件存储
│   └── dino_features/
│       └── train/
│           └── drone/
│               ├── step1_features.pkl
│               ├── step2_representatives.pkl
│               └── step3_clustering.pkl
├── output/                         # 输出结果
│   ├── cluster_visualizations/     # 聚类可视化图表
│   └── clustered_locations/        # 重组后的数据集结构
├── models/                         # 预训练模型
│   └── dinov2-main/               # DINOv2模型文件
├── logs/                          # 日志文件
├── temp/                          # 临时文件
├── frozen_dinov2_extractor.py     # Step 1: 特征提取模块
├── select_representative_images.py # Step 2: 代表图像选择模块
├── select_locations.py            # Step 3: 地点聚类模块（基础版）
├── visual_cluster.py              # Step 3: 地点聚类模块（可视化版）
├── de_center_dataset.py           # Step 4: 数据集重组模块
├── test_convnext_features.py      # ConvNeXt模型测试
├── model.py                       # 模型定义和工具函数
├── config.py                      # 项目配置文件
├── client.py                      # 联邦学习客户端（待实现）
├── server.py                      # 联邦学习服务器（待实现）
├── prepare_data.py                # 数据预处理工具（待完善）
├── environment.yml                # conda环境配置
└── README.md                      # 项目说明文档
```

### 核心模块说明

| 模块 | 功能 | 输入 | 输出 |
|------|------|------|------|
| `frozen_dinov2_extractor.py` | DINOv2特征提取 | 原始图像文件夹 | step1_features.pkl |
| `select_representative_images.py` | 代表图像选择 | step1_features.pkl | step2_representatives.pkl |
| `select_locations.py` | 基础聚类分析 | step2_representatives.pkl | step3_clustering.pkl |
| `visual_cluster.py` | 完整聚类可视化 | step2_representatives.pkl | 聚类结果+可视化图表 |
| `de_center_dataset.py` | 数据集重组 | step3_clustering.pkl | clustered_locations/ |

### 数据流向图

```
原始图像 → 特征提取 → 代表选择 → 地点聚类 → 数据重组
   ↓          ↓         ↓         ↓         ↓
无人机图像   DINOv2    DBSCAN    KMeans   聚类文件夹
  文件夹     特征      代表图     聚类     结构
```

## 环境要求

- Python 3.9+
- CUDA 11.8+ (推荐，用于GPU加速)
- 至少8GB内存

## 详细文档

- **环境配置**: [README_conda.md](README_conda.md) - 详细的conda环境配置说明
- **配置文件**: `config.py` - 项目配置参数
- **环境文件**: `environment.yml` - conda环境依赖

## 快速开始指南

### 首次运行
```bash
# 1. 克隆项目
git clone <repository-url>
cd FedGeo

# 2. 创建conda环境
conda env create -f environment.yml
conda activate fedgeo

# 3. 准备数据
# 将您的无人机图像数据集放在指定路径
# 默认路径: G:\Dataset\University-Release\train\drone

# 4. 修改配置
# 编辑 config.py 中的路径设置

# 5. 运行完整流程
python frozen_dinov2_extractor.py
python select_representative_images.py
python visual_cluster.py
python de_center_dataset.py
```

### 预期运行时间
- **Step 1 (特征提取)**: 2-4小时（取决于图像数量）
- **Step 2 (代表选择)**: 10-30分钟
- **Step 3 (地点聚类)**: 5-15分钟
- **Step 4 (数据重组)**: 1-5分钟

## 故障排除

如果遇到问题，请：
1. 查看错误信息
2. 检查conda环境：`conda list`
3. 重新创建环境：`conda env remove -n fedgeo && conda env create -f environment.yml`

## 许可证

本项目采用MIT许可证。

---

**推荐使用conda管理环境，避免依赖冲突问题。**

