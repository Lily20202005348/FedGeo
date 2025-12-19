import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.autograd import Variable
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os
from model import ft_net, load_convnext_model
import cv2

def validate_and_create_path(path):
    """
    验证并创建路径
    """
    try:
        os.makedirs(path, exist_ok=True)
        return True
    except Exception as e:
        print(f"创建路径失败: {path}, 错误: {e}")
        return False

def visualize_feature_maps(model, input_tensor, layer_name=None, save_path=None):
    """
    可视化ConvNeXt模型的特征图
    
    Args:
        model: ConvNeXt模型
        input_tensor: 输入张量
        layer_name: 要可视化的层名称，如果为None则可视化所有卷积层
        save_path: 保存路径
    """
    # 设置默认保存路径
    if save_path is None:
        save_path = os.path.join(os.getcwd(), "feature_visualizations")
    
    # 确保输入张量在正确的设备上
    input_tensor = ensure_tensor_on_device(input_tensor, model)
    
    model.eval()
    
    # 存储特征图的钩子函数
    features = {}
    def hook_fn(name):
        def hook(module, input, output):
            features[name] = output.detach()
        return hook
    
    # 注册钩子函数
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.BatchNorm2d, nn.ReLU)):
            hook = module.register_forward_hook(hook_fn(name))
            hooks.append(hook)
    
    # 前向传播
    with torch.no_grad():
        _ = model(input_tensor)
    
    # 移除钩子
    for hook in hooks:
        hook.remove()
    
    # 可视化特征图
    if layer_name and layer_name in features:
        feature_maps = features[layer_name]
        visualize_single_layer(feature_maps, layer_name, save_path)
    else:
        # 可视化所有卷积层的特征图
        for name, feature_maps in features.items():
            if isinstance(feature_maps, torch.Tensor) and len(feature_maps.shape) == 4:
                visualize_single_layer(feature_maps, name, save_path)

def visualize_single_layer(feature_maps, layer_name, save_path=None):
    """
    可视化单个层的特征图
    """
    # 转换为numpy数组
    feature_maps = feature_maps.cpu().numpy()
    batch_size, num_channels, height, width = feature_maps.shape
    
    # 选择前16个通道进行可视化
    num_channels_to_show = min(16, num_channels)
    
    # 创建子图
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    fig.suptitle(f'特征图可视化 - {layer_name}', fontsize=16)
    
    for i in range(num_channels_to_show):
        row = i // 4
        col = i % 4
        
        # 获取第一个batch的特征图
        feature_map = feature_maps[0, i, :, :]
        
        # 归一化到0-1范围
        feature_map = (feature_map - feature_map.min()) / (feature_map.max() - feature_map.min() + 1e-8)
        
        # 显示特征图
        axes[row, col].imshow(feature_map, cmap='viridis')
        axes[row, col].set_title(f'通道 {i}')
        axes[row, col].axis('off')
    
    # 隐藏多余的子图
    for i in range(num_channels_to_show, 16):
        row = i // 4
        col = i % 4
        axes[row, col].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        if validate_and_create_path(save_path):
            plt.savefig(os.path.join(save_path, f'{layer_name}_features.png'), dpi=300, bbox_inches='tight')
            print(f"特征图已保存到: {os.path.join(save_path, f'{layer_name}_features.png')}")
        else:
            print(f"无法创建保存路径: {save_path}")
    
    plt.show()

def extract_and_visualize_features(image_path, model, save_dir=None):
    """
    从单张图片提取特征并可视化
    
    Args:
        image_path: 图片路径
        model: ConvNeXt模型
        save_dir: 保存目录
    """
    # 设置默认保存路径
    if save_dir is None:
        save_dir = os.path.join(os.getcwd(), "feature_visualizations")
    
    # 图像预处理
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 加载图像
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0)  # 添加batch维度
    
    print(f"输入图像形状: {input_tensor.shape}")
    print(f"输入张量设备: {input_tensor.device}")
    print(f"模型设备: {next(model.parameters()).device}")
    
    # 可视化不同层的特征图
    model.eval()
    
    # 获取模型的不同层
    layers_to_visualize = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            layers_to_visualize.append(name)
    
    print(f"找到 {len(layers_to_visualize)} 个卷积层")
    
    # 可视化前几层的特征图
    for layer_name in layers_to_visualize[:5]:  # 只可视化前5层
        print(f"正在可视化层: {layer_name}")
        visualize_feature_maps(model, input_tensor, layer_name, save_dir)

def create_feature_heatmap(model, input_tensor, target_layer="model.features.7.0"):
    """
    创建特征热力图
    """
    # 确保输入张量在正确的设备上
    input_tensor = ensure_tensor_on_device(input_tensor, model)
    
    model.eval()
    
    # 存储特征图
    features = {}
    def hook_fn(name):
        def hook(module, input, output):
            features[name] = output.detach()
        return hook
    
    # 注册钩子
    hook = None
    for name, module in model.named_modules():
        if name == target_layer:
            hook = module.register_forward_hook(hook_fn(name))
            break
    
    # 前向传播
    with torch.no_grad():
        _ = model(input_tensor)
    
    if hook:
        hook.remove()
    
    if target_layer in features:
        feature_maps = features[target_layer]
        
        # 计算所有通道的平均激活
        avg_activation = torch.mean(feature_maps, dim=1).squeeze(0)
        avg_activation = avg_activation.cpu().numpy()
        
        # 创建热力图
        plt.figure(figsize=(10, 8))
        plt.imshow(avg_activation, cmap='hot', interpolation='nearest')
        plt.colorbar()
        plt.title(f'特征热力图 - {target_layer}')
        plt.axis('off')
        plt.show()
        
        return avg_activation
    
    return None

def test_model_with_sample_image():
    """
    使用示例图像测试模型
    """
    print("=== ConvNeXt 特征图可视化测试 ===")
    
    # 加载模型
    print("正在加载ConvNeXt模型...")
    model, device = load_convnext_model('convnext_tiny', 701)
    print(f"模型已加载到设备: {device}")
    
    # 创建测试图像（如果没有真实图像）
    print("创建测试图像...")
    test_image = torch.randn(1, 3, 256, 128).to(device)
    
    # 测试模型前向传播
    print("测试模型前向传播...")
    with torch.no_grad():
        output = model(test_image)
        print(f"模型输出形状: {output.shape}")
    
    # 可视化特征图
    print("开始可视化特征图...")
    save_path = os.path.join(os.getcwd(), "feature_visualizations")
    visualize_feature_maps(model, test_image, save_path=save_path)
    
    # 创建特征热力图
    print("创建特征热力图...")
    create_feature_heatmap(model, test_image)
    
    print("测试完成！")

def test_with_real_image(image_path):
    """
    使用真实图像测试
    """
    if not os.path.exists(image_path):
        print(f"图像文件不存在: {image_path}")
        return
    
    print(f"=== 使用真实图像测试: {image_path} ===")
    
    # 加载模型
    model, device = load_convnext_model('convnext_tiny', 701)
    
    # 提取并可视化特征
    extract_and_visualize_features(image_path, model)

if __name__ == '__main__':
    # 设置matplotlib中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 测试1: 使用随机图像
    # test_model_with_sample_image()
    
    # 测试2: 使用真实图像（如果有的话）
    # 请将下面的路径替换为您的图像路径
    test_with_real_image(r"D:\CVGL\FedGeo\output\clustered_locations\cluster_00\1070\image-01.jpeg")
    
    print("\n=== 所有测试完成 ===")
    print("特征图已保存到 'feature_visualizations' 目录")
