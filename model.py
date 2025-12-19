import torch

import torch._utils
try:
    torch._utils._rebuild_tensor_v2
except AttributeError:
    def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks):
        tensor = torch._utils._rebuild_tensor(storage, storage_offset, size, stride)
        tensor.requires_grad = requires_grad
        tensor._backward_hooks = backward_hooks
        return tensor
    torch._utils._rebuild_tensor_v2 = _rebuild_tensor_v2

import torch.nn as nn
from torch.nn import init
from torchvision import models
from torch.autograd import Variable
from frozen_dinov2_extractor import GeMPool
# import pretrainedmodels  # 未使用，已注释

def weights_init_kaiming(m):
    classname = m.__class__.__name__
    # print(classname)
    if classname.find('Conv') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_in') # For old pytorch, you may use kaiming_normal.
    elif classname.find('Linear') != -1:
        init.kaiming_normal_(m.weight.data, a=0, mode='fan_out')
        init.constant_(m.bias.data, 0.0)
    elif classname.find('BatchNorm1d') != -1:
        init.normal_(m.weight.data, 1.0, 0.02)
        init.constant_(m.bias.data, 0.0)

def weights_init_classifier(m):
    classname = m.__class__.__name__
    if classname.find('Linear') != -1:
        init.normal_(m.weight.data, std=0.001)
        init.constant_(m.bias.data, 0.0)

# 分类头
class ClassBlock(nn.Module):
    def __init__(self, input_dim, class_num, droprate, relu=False, bnorm=True, num_bottleneck=512, linear=True, return_f = False):
        super(ClassBlock, self).__init__()
        self.return_f = return_f
        add_block = []
        if linear:
            add_block += [nn.Linear(input_dim, num_bottleneck)]
        else:
            num_bottleneck = input_dim
        if bnorm:
            add_block += [nn.BatchNorm1d(num_bottleneck)]
        if relu:
            add_block += [nn.LeakyReLU(0.1)]
        if droprate>0:
            add_block += [nn.Dropout(p=droprate)]
        add_block = nn.Sequential(*add_block)
        add_block.apply(weights_init_kaiming)

        classifier = []
        classifier += [nn.Linear(num_bottleneck, class_num)]
        classifier = nn.Sequential(*classifier)
        classifier.apply(weights_init_classifier)

        self.add_block = add_block
        self.classifier = classifier
    def forward(self, x):
        x = self.add_block(x)
        if self.return_f:
            f = x
            x = self.classifier(x)
            return x,f
        else:
            x = self.classifier(x)
            return x

# turn to ConvNext

CONVNEXT_ARCHS = {
    'convnext_tiny': 768,
    'convnext_small': 768,
    'convnext_base': 1024,
    'convnext_large': 1536,
}

class ft_net(nn.Module):

    def __init__(self, class_num, droprate=0.5, stride=2, pool_type='gem'):
        super(ft_net, self).__init__()
       
        model_ft = models.convnext_tiny(pretrained=True)

        model_ft.classifier = nn.Identity()

        self.pool_type = pool_type
        self.num_channels = 768
        
        if pool_type == 'gem':
            self.pool = GeMPool()
        elif pool_type == 'avg':
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.flatten = nn.Flatten()
        self.model = model_ft
        self.classifier = ClassBlock(768, class_num, droprate)

    def forward(self, x):
        x = self.model.features(x)

        if self.pool_type == 'gem':
            x = self.pool(x)
        elif self.pool_type == 'avg':
            x = self.pool(x)
            x = self.flatten(x)

        x = self.classifier(x)
        return x


def load_convnext_model(model_name='convnext_tiny', class_num=701):
    """加载ConvNeXt模型"""
    model = ft_net(class_num=class_num)
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)

    print(f"✓ ConvNeXt模型已移动到设备: {device}")
    print(f"✓ 模型名称: {model_name}")
    print(f"✓ 特征维度: {model.num_channels}")

    return model, device


'''
# debug model structure
# Run this code with:
python model.py
'''
if __name__ == '__main__':
# Here I left a simple forward function.
# Test the model, before you train it. 
    net = ft_net(701, stride=1)
    # net.classifier = nn.Sequential()
    print(net)
    input = Variable(torch.FloatTensor(8, 3, 256, 128))
    output = net(input)
    print('net output size:')
    print(output.shape)
    load_convnext_model('convnext_tiny', 701)