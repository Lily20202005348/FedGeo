import os
import math
import json
import matplotlib.pyplot as plt
from utils import get_timm_model, extract_feature
import torch.nn as nn
import torch
import scipy.io
import copy
import random
import torch.optim as optim
from torchvision import datasets
from config import ServerConfig

# 模型聚合函数
def add_model(dst_model, src_model, dst_no_data, src_no_data):
    if dst_model is None:
        result = copy.deepcopy(src_model)
        return result
    params1 = src_model.named_parameters()
    params2 = dst_model.named_parameters()
    dict_params2 = dict(params2)
    with torch.no_grad():
        for name1, param1 in params1:
            if name1 in dict_params2:
                dict_params2[name1].set_(param1.data*src_no_data + dict_params2[name1].data*dst_no_data)
    return dst_model

# 模型参数比例缩放
def scale_model(model, scale):
    params = model.named_parameters()
    dict_params = dict(params)
    with torch.no_grad():
        for name, param in dict_params.items():
            dict_params[name].set_(dict_params[name].data * scale)
    return model

# 模型聚合
def aggregate_models(models, weights):
    if models == []:
        return None
    model = add_model(None, models[0], 0, weights[0])
    total_no_data = weights[0]
    for i in range(1, len(models)):
        model = add_model(model, models[i], total_no_data, weights[i])
        model = scale_model(model, 1.0 / (total_no_data+weights[i]))
        total_no_data = total_no_data + weights[i]
    return model


config = ServerConfig()

class Server():
    def __init__(self, clients, data, device, project_dir, model_name, num_of_clients, lr, drop_rate, stride, multiple_scale):
        self.project_dir = project_dir
        self.data = data
        self.device = device
        self.model_name = model_name
        self.clients = clients
        self.client_list = self.data.client_list
        self.num_of_clients = num_of_clients
        self.lr = lr
        self.drop_rate = drop_rate
        self.stride = stride
        self.multiple_scale = multiple_scale

        self.multiple_scale = []
        for s in multiple_scale.split(','):
            self.multiple_scale.append(math.sqrt(float(s)))

        # 使用传入的配置创建模型（而不是全局config）
        server_config = ServerConfig()
        self.full_model = get_timm_model(server_config).to(device)
        # self.full_model.classifier.classifier = nn.Sequential()
        self.federated_model=self.full_model
        self.federated_model.eval()
        self.train_loss = []

    def train(self, epoch, use_cuda):
        models = []
        loss = []
        data_sizes = []
        current_client_list = random.sample(self.client_list, self.num_of_clients)
        
        # 确保 federated_model 在 CPU 上（节省GPU显存）
        self.federated_model = self.federated_model.cpu()
        torch.cuda.empty_cache()
        
        # 分批聚合配置：每训练完 batch_aggregate_size 个client就进行一次中间聚合
        batch_aggregate_size = 5  # 每5个client聚合一次，平衡显存和内存
        intermediate_models = []  # 存储中间聚合结果
        intermediate_weights = []  # 存储中间聚合的权重
        
        # 当前批次的模型和权重
        batch_models = []
        batch_weights = []
        batch_count = 0
        
        for idx, client_id in enumerate(current_client_list):
            # 训练client（模型会在client内部移到GPU）
            self.clients[client_id].train(self.federated_model, use_cuda)
            loss.append(self.clients[client_id].get_train_loss())
            
            # 获取模型并立即移到CPU（避免显存累积）
            client_model = self.clients[client_id].get_model()
            client_model = client_model.cpu()
            batch_models.append(client_model)
            batch_weights.append(self.clients[client_id].get_data_sizes())
            batch_count += 1
            
            # 清理client的GPU显存
            torch.cuda.empty_cache()
            
            # 当达到批次大小时，进行中间聚合
            if batch_count >= batch_aggregate_size or idx == len(current_client_list) - 1:
                if len(batch_models) > 0:
                    # 聚合当前批次
                    batch_aggregated = aggregate_models(batch_models, batch_weights)
                    if batch_aggregated is not None:
                        intermediate_models.append(batch_aggregated)
                        intermediate_weights.append(sum(batch_weights))
                    
                    # 释放当前批次的模型（释放CPU内存）
                    del batch_models
                    del batch_weights
                    batch_models = []
                    batch_weights = []
                    batch_count = 0
                    torch.cuda.empty_cache()

        if epoch==0:
            self.L0 = torch.Tensor(loss)

        avg_loss = sum(loss) / self.num_of_clients

        print("==============================")
        print("number of clients used:", len(current_client_list))
        print('Train Epoch: {}, AVG Train Loss among clients of lost epoch: {:.6f}'.format(epoch, avg_loss))
        print()

        self.train_loss.append(avg_loss)

        # 最终聚合：聚合所有中间结果
        if len(intermediate_models) > 0:
            aggregated_model = aggregate_models(intermediate_models, intermediate_weights)
            # 释放中间模型
            del intermediate_models
            del intermediate_weights
            torch.cuda.empty_cache()
        else:
            # 如果没有中间聚合结果，说明没有收集到任何模型（不应该发生）
            print("警告: 没有收集到任何模型，使用上一轮的 federated_model")
            aggregated_model = self.federated_model
        
        # 聚合后的模型保持在CPU上，不移到GPU（节省显存）
        # 下一轮训练时，client会从CPU加载模型到GPU
        if aggregated_model is not None:
            self.federated_model = aggregated_model.cpu()
            self.federated_model.eval()

    def draw_curve(self):
        plt.figure()
        x_epoch = list(range(len(self.train_loss)))
        plt.plot(x_epoch, self.train_loss, 'bo-', label='train')
        plt.legend()
        dir_name = os.path.join(self.project_dir, 'model', self.model_name)
        if not os.path.isdir(dir_name):
            os.mkdir(dir_name)
        plt.savefig(os.path.join(dir_name, 'train.png'))
        plt.close('all')

    # def compute_similarity(self, query_features, gallery_features):
    # def compute_recall(self, query_features, gallery_features, query_labels, gallery_labels, k=100):

    def test(self, use_cuda):
        print("="*10)
        print("Start Tesing!")
        print("="*10)
        print('We use the scale: %s'%self.multiple_scale)

        # 获取数据集名称（用于保存结果）
        dataset = 'university'  # 默认数据集名称
        
        self.federated_model.eval()
        self.federated_model.to(self.device)

        if not hasattr(self.data, 'test_loaders') or self.data.test_loaders is None:
            print("Error: test_loaders not found in data")
            return

        query_loader = self.data.test_loaders['query']
        gallery_loader = self.data.test_loaders['gallery']

        query_labels = torch.tensor(self.data.query_meta['labels'], device=self.device)
        gallery_labels = torch.tensor(self.data.gallery_meta['labels'], device=self.device)
        
        query_features = extract_feature(self.federated_model, query_loader, self.multiple_scale)
        gallery_features = extract_feature(self.federated_model, gallery_loader, self.multiple_scale)
        
        result = {
            'gallery_f': gallery_features.numpy(),
            'gallery_label': gallery_labels.cpu().numpy(),
            'query_f': query_features.numpy(),
            'query_label': query_labels.cpu().numpy(),
        }

        scipy.io.savemat(os.path.join(self.project_dir,
                        'model',
                        self.model_name,
                        'pytorch_result.mat'),
                        result)
        
        print(self.model_name)
        print(dataset)

        os.system('python evaluate.py --result_dir {} --dataset {}'.format(os.path.join(self.project_dir, 'model', self.model_name), dataset))