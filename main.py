import os
import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import copy
import numpy as np
from pathlib import Path
from tqdm import tqdm

from federated_dataloader import FederatedDataLoader
from config import ClientConfig, ServerConfig
from cvcities_base.model import TimmModel
from client import Client
from server import Server



def set_random_seed(seed):
    """设置随机种子以保证可复现性"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

clientconfig = ClientConfig()
serverconfig = ServerConfig()

def train_federated(clientconfig, serverconfig):
    """联邦学习训练主函数"""
    
    # 设置随机种子
    set_random_seed(clientconfig.seed)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    project_dir = serverconfig.project_dir
    model_name = clientconfig.model_name

    # 初始化数据加载器
    print("\n初始化联邦学习数据加载器...")
    fed_loader = FederatedDataLoader(
        clustered_data_dir=clientconfig.clustered_data_dir,
        train_split=clientconfig.train_split,
        image_size=(clientconfig.img_size, clientconfig.img_size),
        batch_size=clientconfig.batch_size,
        batches_per_epoch=clientconfig.batches_per_epoch,
        num_workers=clientconfig.num_workers
    )

    fed_loader.preprocess()
    print(f"训练客户端数量: {len(fed_loader.train_loaders)}")

    print(f"\n{'='*60}")
    # 打印数据集摘要
    print(f"训练客户端数量: {len(fed_loader.train_loaders)}")
    print(f"训练数据集大小: {fed_loader.train_dataset_sizes}")
    
    clients = {}
    for cid in fed_loader.train_loaders:
        clients[cid] = Client(
            cid, 
            fed_loader, 
            project_dir, 
            device, 
            clientconfig
        )

    server = Server(
        clients, 
        fed_loader, 
        device, 
        project_dir, 
        model_name, 
        serverconfig.num_of_clients,  # 使用配置中的数量，而不是所有clients
        serverconfig.lr, 
        serverconfig.dropout, 
        serverconfig.stride, 
        serverconfig.multiple_scale
    )

    dir_name = os.path.join(project_dir, 'model', model_name)
    if not os.path.isdir(dir_name):
        os.makedirs(dir_name, exist_ok=True)

    checking_point = os.path.join(dir_name, 'federated_model.pth')
    start_round = 0
    print("=====training start!========")
    rounds = 5
    if start_round > 0 and os.path.exists(checking_point):
        server.federated_model.load_state_dict(torch.load(checking_point, map_location='cpu'))
        print(f"Loaded model from {checking_point}")

    for i in range(start_round, rounds):
        print('='*10)
        print("Round Number {}".format(i))
        print('='*10)
        server.train(i, use_cuda=True)
        save_path = os.path.join(dir_name, 'federated_model.pth')
        # 保存模型（模型已经在CPU上，直接保存）
        torch.save(server.federated_model.state_dict(), save_path)
        if (i+1)%5 == 0:
            server.test(use_cuda=True)
        server.draw_curve()


if __name__ == '__main__':
    train_federated(clientconfig, serverconfig)