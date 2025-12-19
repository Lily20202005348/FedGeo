import os
import sys
import random
import errno
import time
import torch
import torch.nn as nn
import numpy as np
from datetime import timedelta
from cvcities_base.model import TimmModel
from model import ft_net
from config import ClientConfig, ServerConfig
from torch.autograd import Variable
import torch.optim as optim


class AverageMeter:
    """
    Computes and stores the average and current value
    """

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val):
        self.val = val
        self.sum += val
        self.count += 1
        self.avg = self.sum / self.count

def setup_system(seed, cudnn_benchmark=True, cudnn_deterministic=True) -> None:
    '''
    Set seeds for reproducible training
    '''
    # python
    random.seed(seed)
    
    # numpy
    np.random.seed(seed)
    
    # pytorch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn_benchmark_enabled = cudnn_benchmark
        torch.backends.cudnn.deterministic = cudnn_deterministic
      
        
def mkdir_if_missing(dir_path):
    try:
        os.makedirs(dir_path)
    except OSError as e:
        if e.errno != errno.EEXIST:
            raise

class Logger(object):
    def __init__(self, fpath=None):
        self.console = sys.stdout
        self.file = None
        if fpath is not None:
            mkdir_if_missing(os.path.dirname(fpath))
            self.file = open(fpath, 'w')

    def __del__(self):
        self.close()

    def __enter__(self):
        pass

    def __exit__(self, *args):
        self.close()

    def write(self, msg):
        self.console.write(msg)
        if self.file is not None:
            self.file.write(msg)

    def flush(self):
        self.console.flush()
        if self.file is not None:
            self.file.flush()
            os.fsync(self.file.fileno())

    def close(self):
        self.console.close()
        if self.file is not None:
            self.file.close()


def sec_to_min(seconds):
    
    seconds = int(seconds)
    minutes = seconds // 60
    seconds_remaining = seconds % 60
    
    if seconds_remaining < 10:
        seconds_remaining = '0{}'.format(seconds_remaining)
    
    return '{}:{}'.format(minutes, seconds_remaining)

def sec_to_time(seconds):
    return "{:0>8}".format(str(timedelta(seconds=int(seconds))))

def print_time_stats(t_train_start, t_epoch_start, epochs_remaining, steps_per_epoch):
    
    elapsed_time = time.time() - t_train_start
    speed_epoch = time.time() - t_epoch_start 
    speed_batch = speed_epoch / steps_per_epoch
    eta = speed_epoch * epochs_remaining
        
    print("Elapsed {}, {} time/epoch, {:.2f} s/batch, remaining {}".format(
                sec_to_time(elapsed_time), sec_to_time(speed_epoch), speed_batch, sec_to_time(eta)))
    
def get_optimizer(model, lr):
    ignored_params = list(map(id, model.classifier.parameters() ))
    base_params = filter(lambda p: id(p) not in ignored_params, model.parameters())
    optimizer_ft = optim.SGD([
            {'params': base_params, 'lr': 0.1*lr},
            {'params': model.classifier.parameters(), 'lr': lr}
        ], weight_decay=5e-4, momentum=0.9, nesterov=True)
    return optimizer_ft


def get_timm_model(config):
    """
    根据配置创建TimmModel
    
    Args:
        config: ClientConfig 或 ServerConfig 配置对象
    """
    model = TimmModel(
        model_name=config.model_name,
        pretrained=config.pretrained,
        img_size=config.img_size, 
        backbone_arch=config.backbone_arch, 
        agg_arch=config.agg_arch,
        agg_config=config.agg_config, 
        layer1=config.layer1
    )
    return model

def get_ft_model(class_sizes, drop_rate, stride):
    model = ft_net(class_sizes, drop_rate, stride)
    return model

# functions for testing federated model
def fliplr(img):
    """flip horizontal
    """
    inv_idx = torch.arange(img.size(3)-1,-1,-1).long()  # N x C x H x W
    img_flip = img.index_select(3,inv_idx)
    return img_flip

def extract_feature(model, dataloaders, multiple_scale):
    """
    提取特征（支持多尺度）
    
    Args:
        model: 模型
        dataloaders: 数据加载器
        multiple_scale: 多尺度列表，如 [1.0, 2.0, 4.0]
    
    Returns:
        features: 特征张量 [N, feature_dim]
    
    注意：MixVPR要求固定的特征图大小，多尺度测试时建议只使用单一尺度（scale=1.0）
    """
    model.eval()
    device = next(model.parameters()).device  # 获取模型所在设备
    
    features = torch.FloatTensor()
    feature_dim = None  # 特征维度，将在第一次迭代时确定
    
    with torch.no_grad():
        for data in dataloaders:
            img, label = data
            n, c, h, w = img.size()
            
            # 动态获取特征维度（通过前向传播一次）
            if feature_dim is None:
                # 第一次迭代，先获取特征维度
                dummy_input = img[0:1].to(device)
                dummy_output = model(dummy_input)
                feature_dim = dummy_output.shape[1]
            
            ff = torch.FloatTensor(n, feature_dim).zero_().to(device)

            for i in range(1):
                if i == 1:
                    img_flipped = fliplr(img)
                else:
                    img_flipped = img
                input_img = img_flipped.to(device)
                
                for scale in multiple_scale:
                    if scale != 1:
                        # bicubic is only available in pytorch>= 1.1
                        input_img_scaled = nn.functional.interpolate(
                            input_img, 
                            scale_factor=scale, 
                            mode='bicubic', 
                            align_corners=False
                        )
                    else:
                        input_img_scaled = input_img
                    
                    outputs = model(input_img_scaled)
                    ff += outputs
            
            # 归一化特征
            fnorm = torch.norm(ff, p=2, dim=1, keepdim=True)
            ff = ff.div(fnorm.expand_as(ff))

            features = torch.cat((features, ff.data.cpu()), 0)
    
    return features



