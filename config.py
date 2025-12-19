import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Tuple, Optional, Dict, List
import torch
import torch.nn as nn

class Config:
    """项目配置文件"""
    
    # 项目根目录
    PROJECT_ROOT = Path(__file__).parent
    
    # 数据目录配置
    DATA_DIR = PROJECT_ROOT / "data"
    FEATURES_DIR = PROJECT_ROOT / "features"
    OUTPUT_DIR = PROJECT_ROOT / "output"
    
    # 模型配置
    MODEL_NAME = "dinov2_vitb14"  # DINOv2模型名称
    DEVICE = "cuda"  # 设备选择: "cpu" 或 "cuda"
    
    # 特征提取配置
    BATCH_SIZE = 32
    IMAGE_SIZE = (224, 224)
    NORMALIZE_MEAN = [0.485, 0.456, 0.406]
    NORMALIZE_STD = [0.229, 0.224, 0.225]
    
    # 聚类配置
    N_REPRESENTATIVES = 3  # 每个地点的代表图像数量
    N_CLUSTERS = 50  # 聚类数量
    N_CLUSTERS_TO_SHOW = 20  # 可视化时显示的聚类数量
    MAX_IMAGES_PER_CLUSTER = 15  # 每个聚类显示的最大图像数量
    
    # 文件命名
    STEP1_FEATURES_FILE = "step1_features.pkl"
    STEP2_REPRESENTATIVES_FILE = "step2_representatives.pkl"
    STEP3_CLUSTERING_FILE = "step3_clustering.pkl"
    
    # 可视化配置
    VISUALIZATION_DIR = "cluster_visualizations"
    THUMBNAIL_SIZE = (64, 64)
    FIGURE_SIZE = (16, 12)
    
    @classmethod
    def create_directories(cls):
        """创建必要的目录"""
        directories = [
            cls.DATA_DIR,
            cls.FEATURES_DIR,
            cls.OUTPUT_DIR,
            cls.OUTPUT_DIR / cls.VISUALIZATION_DIR
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
            print(f"创建目录: {directory}")
    
    @classmethod
    def get_model_path(cls):# 如果没有本地模型，可以设置为None，使用torch.hub在线下载
        return None
    
    @classmethod
    def get_data_path(cls, dataset_name="University-Release"):
        return cls.DATA_DIR / dataset_name
    
    @classmethod
    def get_features_path(cls, dataset_name="University-Release", split="train", sensor="drone"):
        return cls.FEATURES_DIR / dataset_name / split / sensor
    
    @classmethod
    def get_output_path(cls, dataset_name="University-Release", split="train", sensor="drone"):
        return cls.OUTPUT_DIR / dataset_name / split / sensor

# 创建配置实例
config = Config()

@dataclass
class ServerConfig:
    model_name: str = 'dinov2_vitb14_MixVPR'
    backbone_arch: str = 'dinov2_vitb14'
    pretrained: bool = True
    layer1: int = -2
    use_cls: bool = True
    norm_descs: bool = True
    
    agg_arch: str = 'MixVPR'  # CosPlace, NetVLAD, GeM, MixVPR
    agg_config: dict = field(default_factory=lambda: {
        'in_channels': 768,
        'in_h': 32,
        'in_w': 32,
        'out_channels': 1024,
        'mix_depth': 2,
        'mlp_ratio': 1,
        'out_rows': 4
    })
    img_size: int = 448 
    crop_p: float = 1.0
    
    def __post_init__(self):
        # DINOv2 patch_size = 14，所以特征图大小 = img_size / 14
        patch_size = 14
        feature_size = self.img_size // patch_size
        # 更新 agg_config 中的 in_h 和 in_w
        self.agg_config['in_h'] = feature_size
        self.agg_config['in_w'] = feature_size

    project_dir: str = 'output'
    device: str = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    num_workers: int = 0
    pin_memory: bool = True
    seed: int = 42
    cudnn_benchmark: bool = True
    cudnn_deterministic: bool = False
    verbose: bool = True
    gpu_ids: tuple = (0,)
    lr: float = 0.002
    
    num_of_clients: int = 5  # 每轮训练的client数量（减少以节省显存）

    multiple_scale: str = '1'  # 暂时只使用单一尺度，避免MixVPR的固定输入大小问题
    dropout: float = 0.0
    stride: int = 1

@dataclass
class ClientConfig:
    # ========== 模型配置 ==========
    # Model architecture 
    model_name: str = 'dinov2_vitb14_MixVPR'
    model_path: str = "./cvcities"
    backbone_arch: str = 'dinov2_vitb14'
    pretrained: bool = False
    layer1: int = -2  
    use_cls: bool = True
    norm_descs: bool = True
    
    # Aggregator配置
    agg_arch: str = 'MixVPR'  # CosPlace, NetVLAD, GeM, MixVPR
    agg_config: dict = field(default_factory=lambda: {
        'in_channels': 768,
        'in_h': 32,
        'in_w': 32,
        'out_channels': 1024,
        'mix_depth': 2,
        'mlp_ratio': 1,
        'out_rows': 4
    })
    
    # 图像尺寸
    img_size: int = 448 
    crop_p: float = 1.0
    
    def __post_init__(self):
        # DINOv2 patch_size = 14，所以特征图大小 = img_size / 14
        patch_size = 14
        feature_size = self.img_size // patch_size
        # 更新 agg_config 中的 in_h 和 in_w
        self.agg_config['in_h'] = feature_size
        self.agg_config['in_w'] = feature_size
    
    # ========== 训练配置 ==========
    # 联邦学习相关
    clustered_data_dir: str = 'output/clustered_locations'
    train_split: float = 0.8
    local_epochs: int = 40  # 每个client的本地训练轮数（增加以观察loss变化）
    batch_size: int = 8  # 批次大小
    batches_per_epoch: int = 120  # 每个epoch生成的batch数量（增加数据量）
    
    # 混合精度训练
    mixed_precision: bool = True
    
    # ========== 数据增强配置 ==========
    # 图像增强
    prob_rotate: float = 0.75  # 旋转概率
    prob_flip: float = 0.5  # 翻转概率
    erasing_p: float = 0.0  # 随机擦除概率
    color_jitter: bool = False  # 颜色抖动
    
    # ========== 优化器配置 ==========
    # 学习率
    lr: float = 0.001 # 降低初始学习率，避免训练不稳定
    momentum: float = 0.9  # SGD动量
    weight_decay: float = 5e-4
    use_sgd: bool = True  # True使用SGD，False使用AdamW
    
    # 学习率调度器
    scheduler: str = "cosine"  # "polynomial" | "cosine" | "constant" | None（改为constant避免学习率过快衰减）
    warmup_epochs: int = 1
    lr_end: float = 0.0001  # 仅用于polynomial调度器
    
    # 梯度裁剪
    clip_grad: Optional[float] = 100.0  # None表示不裁剪
    
    # 优化器参数（参考CVCities）
    decay_exclue_bias: bool = False
    grad_checkpointing: bool = False
    
    # 训练输出和检查点
    verbose: bool = True  # 是否显示训练进度条
    gpu_ids: tuple = (0,)  # GPU IDs，用于多GPU训练
    checkpoint_start: Optional[str] = None  # 预训练模型路径
    
    # ========== 损失函数配置 ==========
    # 损失函数
    label_smoothing: float = 0.1
    
    # ========== 采样策略配置 ==========
    # 智能采样
    # custom_sampling: bool = False  # 你的场景使用classify生成样本对，可能不需要
    # sim_sample: bool = False  # 相似度采样（可选）
    # neighbour_select: int = 64
    # neighbour_range: int = 128
    
    # ========== 系统配置 ==========
    # 设备配置
    device: str = 'cuda:0' if torch.cuda.is_available() else 'cpu'  # 明确指定 GPU 0
    num_workers: int = 0  # Windows建议设为0
    pin_memory: bool = True
    
    # 随机种子
    seed: int = 42
    
    # CUDNN配置
    cudnn_benchmark: bool = True
    cudnn_deterministic: bool = False
    
    # ========== 评估配置 ==========
    batch_size_eval: int = 32
    normalize_features: bool = True
