import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os
from pathlib import Path
import torch.nn as nn
import torch.nn.functional as F
import pickle


class GeMPool(nn.Module):
    """Implementation of GeM as in https://github.com/filipradenovic/cnnimageretrieval-pytorch
    we add flatten and norm so that we can use it as one aggregation layer.
    """

    def __init__(self, p=3, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        x = F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1))).pow(1. / self.p)
        x = x.flatten(1)
        return F.normalize(x, p=2, dim=1)




DINOV2_ARCHS = {
    'dinov2_vits14': 384,
    'dinov2_vitb14': 768,
    'dinov2_vitl14': 1024,
    'dinov2_vitg14': 1536,
}


class DINOv2(nn.Module):

    def __init__(self, model_name='dinov2_vitb14', norm_layer=False, return_token=False):
        super().__init__()

        assert model_name in DINOV2_ARCHS.keys(), f'Unknown model name {model_name}'


        self.model = torch.hub.load(
            r"D:\CVGL\FedGeo\models\dinov2-main",
            model_name, source='local')
        self.num_channels = DINOV2_ARCHS[model_name]
        self.norm_layer = norm_layer
        self.return_token = return_token
        self.agg = GeMPool()

    def forward(self, x):

        B, C, H, W = x.shape
        x = self.model.prepare_tokens_with_masks(x)

        # First blocks are frozen
        with torch.no_grad():
            for blk in self.model.blocks:
                x = blk(x)
        x = x.detach()

        if self.norm_layer:
            x = self.model.norm(x)

        t = x[:, 0]  # [B, C] [16, 384]
        f = x[:, 1:]  # [B, C, H // 14, W // 14]

        f = f.reshape((B, H // 14, W // 14, self.num_channels)).permute(0, 3, 1, 2)  # torch.Size([8, 768, 18, 18])
        f = self.agg(f)
        if self.return_token:
            return f, t
        return f


def load_dinov2_model():
    """加载DINOv2模型"""
    model = DINOv2(model_name='dinov2_vitb14')
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # device = torch.device('cpu')
    # print(device)
    model = model.to(device)
    # 确保GeMPool参数也在同一设备上
    model.agg = model.agg.to(device)
    
    print(f"✓ 模型已移动到设备: {device}")
    print(f"✓ 模型设备: {next(model.parameters()).device}")
    
    return model, device


# ----------------------- load trained weight ???????? ------------------------------ #
# need test to verify


def get_image_transform():
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    return transform


def extract_single_location_features(location_path, batch_size=32):
    """
    提取单个地点文件夹中所有图像的特征
    """
    try:
        model, device = load_dinov2_model()
        transform = get_image_transform()
        
        print(f"    - 模型加载成功，设备: {device}")
        print(f"    - 开始扫描图像文件...")

        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        image_files = [f for f in os.listdir(location_path)
                       if Path(f).suffix.lower() in image_extensions]
        
        print(f"    - 找到 {len(image_files)} 个图像文件")

        if len(image_files) == 0:
            print(f"    - 警告：没有找到图像文件")
            return np.array([]), []

        features = []
        


        
        
        image_paths = []

        for i in range(0, len(image_files), batch_size):
            batch_files = image_files[i:i + batch_size]
            batch_images = []
            batch_paths = []

            for image_file in batch_files:
                image_path = os.path.join(location_path, image_file)
                try:
                    image = Image.open(image_path).convert('RGB')
                    image_tensor = transform(image)
                    batch_images.append(image_tensor)
                    batch_paths.append(image_path)
                except Exception as e:
                    print(f"      ✗ 加载图像失败 {image_path}: {e}")
                    continue

            if batch_images:
                try:
                    batch_tensor = torch.stack(batch_images).to(device)
                    with torch.no_grad():
                        batch_features = model(batch_tensor)
                    features.extend(batch_features.cpu().numpy())
                    image_paths.extend(batch_paths)
                    print(f"      ✓ 批次 {i//batch_size + 1} 处理成功，{len(batch_images)} 张图像")
                    
                    # GPU内存管理
                    if torch.cuda.is_available():
                        del batch_tensor, batch_features
                        torch.cuda.empty_cache()
                        print(f"        - GPU内存已清理")
                        
                except Exception as e:
                    print(f"      ✗ 批次 {i//batch_size + 1} 特征提取失败: {e}")
                    import traceback
                    traceback.print_exc()
                    
                    # 清理GPU内存
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        print(f"    - 特征提取完成，共 {len(features)} 个特征")
        return np.array(features), image_paths
        
    except Exception as e:
        print(f"    ✗ 特征提取过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        return np.array([]), []


def extract_all_locations_features(source_dir, save_path="step1_features.pkl"):
    """
    提取所有地点的特征并保存
    """
    location_features_dict = {}
    
    # 检查源目录是否存在
    if not os.path.exists(source_dir):
        print(f"错误：源目录不存在: {source_dir}")
        return location_features_dict
    
    print(f"开始处理源目录: {source_dir}")
    print(f"保存目录: {save_path}")

    for location_folder in sorted(os.listdir(source_dir)):
        location_path = os.path.join(source_dir, location_folder)
        if not os.path.isdir(location_path):
            continue

        print(f"正在提取特征: {location_folder}")

        try:
            features, image_paths = extract_single_location_features(location_path)
            if len(features) > 0:
                location_features_dict[location_folder] = (features, image_paths)
                print(f"  ✓ 成功提取 {len(features)} 个特征")
            else:
                print(f"  ⚠ 未提取到特征")
        except Exception as e:
            print(f"  ✗ 处理 {location_folder} 时出错: {e}")
            import traceback
            traceback.print_exc()

    # 保存结果
    # 确保save_path是目录，如果不是则创建
    if not os.path.isdir(save_path):
        os.makedirs(save_path, exist_ok=True)
    
    save_file_path = os.path.join(save_path, "step1_features.pkl")
    with open(save_file_path, 'wb') as f:
        pickle.dump(location_features_dict, f)

    print(f"\n✓ Step 1 完成! 特征已保存到 {save_path}")
    print(f"✓ 处理了 {len(location_features_dict)} 个地点")

    return location_features_dict


def load_features(save_path="step1_features.pkl"):
    """加载保存的特征"""
    with open(save_path, 'rb') as f:
        location_features_dict = pickle.load(f)
    print(f"Loaded features for {len(location_features_dict)} locations")
    return location_features_dict


if __name__ == '__main__':
    SOURCE_DIR = r"G:\Dataset\University-Release\train\drone"
    DEST_DIR = r"D:\CVGL\FedGeo\features\dino_features\train\drone"

    print("=== Step 1: Extract Features ===")
    location_features_dict = extract_all_locations_features(SOURCE_DIR, DEST_DIR)
