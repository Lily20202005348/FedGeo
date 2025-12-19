import os
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, List
import math
import shutil
import sys
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.cuda.amp import GradScaler, autocast
import time
import copy
from tqdm import tqdm
from utils import setup_system, Logger, get_timm_model, get_ft_model, get_optimizer
from federated_dataloader import FederatedDataLoader
# from optimization import Optimization
from config import ClientConfig

from cvcities_base.trainer import train
from cvcities_base.loss import InfoNCE

from transformers import get_polynomial_decay_schedule_with_warmup, get_cosine_schedule_with_warmup, get_constant_schedule_with_warmup
    
config = ClientConfig()

class Client():
    def __init__(self, cid, data, project_dir, device, config):
        # 基础信息
        self.cid = cid
        self.project_dir = project_dir
        self.data = data
        self.device = device

        # 配置类调整
        self.config = config  # 保存配置对象
        self.model_name = config.model_name
        self.local_epochs = config.local_epochs  # 统一使用 local_epochs
        self.lr = config.lr
        self.batch_size = config.batch_size

        #-----------------------------------------------------------------------------#
        # Train Loader                                                                  #
        #-----------------------------------------------------------------------------#
        self.dataset_sizes = self.data.train_dataset_sizes[self.cid]
        self.train_loader = self.data.train_loaders[self.cid]

        # 延迟模型初始化：不在 __init__ 时创建模型，避免50个客户端同时占用大量内存
        # 模型将在 train() 方法中从 federated_model 复制创建
        self.full_model = None
        self.model = None
        # self.distance=0 # cdw 未实现
        # self.optimization = Optimization(self.train_loader, self.device)

    def train(self, federated_model, use_cuda):
        model_path = "{}/{}/{}".format(config.model_path,
                                   config.model_name,
                                   time.strftime("%Y-%m-%d_%H%M%S"))

        if not os.path.exists(model_path):
            os.makedirs(model_path)
        shutil.copyfile(os.path.basename(__file__), "{}/train.py".format(model_path))


        sys.stdout = Logger(os.path.join(model_path, "train_log.txt"))

        setup_system(seed=42, cudnn_benchmark=True, cudnn_deterministic=False)


        self.y_err = []
        self.loss = None

        # 延迟模型初始化：如果模型不存在，从 federated_model 深拷贝创建
        if self.model is None:
            # 从 federated_model 深拷贝创建模型（在 CPU 上）
            self.full_model = copy.deepcopy(federated_model)
            self.model = self.full_model
            # 确保模型在 CPU 上
            if next(self.model.parameters()).is_cuda:
                self.model = self.model.cpu()
        else:
            # 如果模型已存在，只需加载 state_dict
            self.model.load_state_dict(federated_model.state_dict())
        
        # 删除全局模型引用以释放显存（模型已复制）
        del federated_model
        torch.cuda.empty_cache()
        
        # self.model.classifier.classifier = self.classifier
        # self.old_classifier = copy.deepcopy(self.classifier)
        # self.model = self.model.to(self.device)

        # print(self.model)

        # 获取归一化参数
        data_config = self.model.get_config()
        print(data_config)
        mean = data_config["mean"]
        std = data_config["std"]
        img_size = self.config.img_size  # 使用 self.config

        # 卫星图
        img_size_sat = (img_size, img_size)
        # 无人机图
        img_size_drone = (img_size, img_size)

        if self.config.checkpoint_start is not None:
            print("Start from:", self.config.checkpoint_start)
            model_state_dict = torch.load(self.config.checkpoint_start)
            self.model.load_state_dict(model_state_dict, strict=False)
            del model_state_dict
        
        # Data parallel
        # print("GPUs available:", torch.cuda.device_count())
        # if torch.cuda.device_count() > 1 and len(self.config.gpu_ids) > 1:
        #     self.model = torch.nn.DataParallel(self.model, device_ids=self.config.gpu_ids)
        #     self.model = self.model.to(self.config.device)
        #     print("Model: DataParallel")

        # Model to device
        # 清理显存碎片
        torch.cuda.empty_cache()
        # 移动模型到 GPU
        self.model = self.model.to(self.config.device)


        #-----------------------------------------------------------------------------#
        # optimizer                                                                   #
        #-----------------------------------------------------------------------------#

        if self.config.decay_exclue_bias:
            param_optimizer = list(self.model.named_parameters())
            no_decay = ["bias", "LayerNorm.bias"]
            optimizer_parameters = [
                {
                    "params": [p for n, p in param_optimizer if not any(nd in n for nd in no_decay)],
                    "weight_decay": 0.01,
                },
                {
                "params": [p for n, p in param_optimizer if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
                },
            ]
            if self.config.use_sgd:
                optimizer = torch.optim.SGD(optimizer_parameters, lr=self.config.lr, momentum=self.config.momentum)
            else:
                optimizer = torch.optim.AdamW(optimizer_parameters, lr=self.config.lr)
        else:
            if self.config.use_sgd:
                optimizer = torch.optim.SGD(self.model.parameters(), lr=self.config.lr, momentum=self.config.momentum)
            else:
                optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config.lr)

        #-----------------------------------------------------------------------------#
        # Scheduler 学习率调整/自适应优化/超参数调整等                                      #
        #-----------------------------------------------------------------------------#

        train_steps = len(self.train_loader) * self.config.local_epochs
        warmup_steps = len(self.train_loader) * self.config.warmup_epochs
        
        if self.config.scheduler == "polynomial":
            print("\nScheduler: polynomial - max LR: {} - end LR: {}".format(self.config.lr, self.config.lr_end))  
            scheduler = get_polynomial_decay_schedule_with_warmup(optimizer,
                                                              num_training_steps=train_steps,
                                                              lr_end=self.config.lr_end,
                                                              power=1.5,
                                                              num_warmup_steps=warmup_steps)
        elif self.config.scheduler == "cosine":
            print("\nScheduler: cosine - max LR: {}".format(self.config.lr))   
            scheduler = get_cosine_schedule_with_warmup(optimizer,
                                                        num_training_steps=train_steps,
                                                        num_warmup_steps=warmup_steps)
        elif self.config.scheduler == "constant":
            print("\nScheduler: constant - max LR: {}".format(self.config.lr))   
            scheduler = get_constant_schedule_with_warmup(optimizer,
                                                         num_warmup_steps=warmup_steps)
        else:
            scheduler = None

        print("Warmup Epochs: {} - Warmup Steps: {}".format(str(self.config.warmup_epochs).ljust(2), warmup_steps))
        print("Train Epochs:  {} - Train Steps:  {}".format(self.config.local_epochs, train_steps))

        #-----------------------------------------------------------------------------#
        # Loss                                                                        #
        #-----------------------------------------------------------------------------#

        loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=self.config.label_smoothing)
        loss_function = InfoNCE(loss_function=loss_fn,
                            device=self.config.device,
                            )

        if self.config.mixed_precision:
            scaler = GradScaler(init_scale=2.**10)
        else:
            scaler = None
        #-----------------------------------------------------------------------------#
        # Train                                                                       #
        #-----------------------------------------------------------------------------#

        # 训练前：将模型移到 GPU
        self.model = self.model.to(self.device)
        torch.cuda.empty_cache()

        since = time.time()

        print('Client', self.cid, 'start training')
        for epoch in range(self.config.local_epochs):

            print("\n{}[{}/Epoch: {}]{}".format(30*"-",time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time())),  epoch, 30*"-"))

            train_loss = train(self.config,
                               self.model,
                               dataloader=self.train_loader,
                               loss_function=loss_function,
                               optimizer=optimizer,
                               scheduler=scheduler,
                               scaler=scaler)
            
            print("Epoch: {}, Train Loss = {:.3f}, Lr = {:.6f}".format(epoch,
                                                                   train_loss,
                                                                   optimizer.param_groups[0]['lr']))

        time_elapsed = time.time() - since
        print('Client', self.cid, 'Training complete in {:.0f}m {:.0f}s'.format(
        time_elapsed // 60, time_elapsed % 60))

        self.loss = train_loss
        
        # 训练完成后：将模型移回 CPU，释放 GPU 显存
        self.model = self.model.cpu()
        torch.cuda.empty_cache()
        
        # 清理optimizer和scaler的显存引用
        del optimizer
        if scaler is not None:
            del scaler
        if scheduler is not None:
            del scheduler
        del loss_function
        
        # 再次清理显存
        torch.cuda.empty_cache()

    # def generate_soft_label(self, x, regularization):
    #     return self.optimization.kd_generate_soft_label(self.model, x, regularization)

    def get_model(self):
        return self.model

    def get_data_sizes(self):
        return self.dataset_sizes

    def get_train_loss(self):
        return self.loss

    # def get_cos_distance_weight(self):
    #     return self.distance


if __name__ == "__main__":
    # 设置随机种子
    setup_system(seed=42, cudnn_benchmark=True, cudnn_deterministic=False)
    torch.cuda.empty_cache()
    # 初始化配置
    config = ClientConfig()
    
    # 创建数据加载器
    print("=" * 60)
    print("初始化数据加载器...")
    print("=" * 60)
    fed_loader = FederatedDataLoader(
        clustered_data_dir="output/clustered_locations",
        train_split=0.8,
        image_size=(config.img_size, config.img_size),
        batch_size=config.batch_size,
        batches_per_epoch=config.batches_per_epoch,
        num_workers=config.num_workers
    )
    
    # 预处理训练和测试数据
    print("\n预处理数据...")
    fed_loader.preprocess()
    print(f"训练客户端数量: {len(fed_loader.train_loaders)}")

    # 检查是否有可用的客户端
    if len(fed_loader.train_loaders) == 0:
        print("错误: 没有可用的训练客户端!")
        exit(1)
    
    # 创建测试客户端（使用第一个客户端）
    cid = 0
    print(f"\n{'='*60}")
    print(f"开始训练客户端 {cid}")
    print(f"{'='*60}")
    
    use_cuda = torch.cuda.is_available()
    print(f"使用设备: {config.device}")
    print(f"CUDA 可用: {use_cuda}")
    
    # 创建客户端
    client = Client(
        cid=cid, 
        data=fed_loader, 
        project_dir='./', 
        device=config.device, 
        config=config
    )
    
    # 创建初始联邦模型（模拟联邦学习中的全局模型）
    # 注意：这里创建一个独立的模型，用于测试联邦学习的接口
    # 在实际联邦学习中，这个模型会从 server 传入
    
    # 清理显存，确保没有残留占用
    if use_cuda:
        torch.cuda.empty_cache()
        torch.cuda.synchronize()  # 等待所有 CUDA 操作完成
        print(f"清理后显存使用: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB")
    
    federated_model = get_timm_model(config)  # 创建全局模型（在 CPU 上）
    
    # 确保 federated_model 在 CPU 上
    if next(federated_model.parameters()).is_cuda:
        federated_model = federated_model.cpu()
        torch.cuda.empty_cache()
    
    print(f"\n模型架构: {config.model_name}")
    print(f"本地训练轮数: {config.local_epochs}")
    print(f"批次大小: {config.batch_size}")
    print(f"学习率: {config.lr}")
    print(f"优化器: {'SGD' if config.use_sgd else 'AdamW'}")
    print(f"学习率调度器: {config.scheduler}")
    
    # 开始训练
    print(f"\n{'='*60}")
    print("开始训练...")
    print(f"{'='*60}\n")
    
    client.train(federated_model=federated_model, use_cuda=use_cuda)
    
    # 输出训练结果
    print(f"\n{'='*60}")
    print("训练完成!")
    print(f"{'='*60}")
    print(f"最终训练损失: {client.get_train_loss():.4f}")
    print(f"数据集大小: {client.get_data_sizes()}")
    print(f"模型参数数量: {sum(p.numel() for p in client.get_model().parameters()):,}")
