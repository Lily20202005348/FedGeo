import os
import shutil
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors


# ============================================================================
# 配置部分
# ============================================================================

class ClusterConfig:
    """聚类流程配置"""
    # 数据路径
    SOURCE_DIR = r"G:\Dataset\University-Release\train\drone"  # 原始数据目录
    FEATURES_DIR = r"D:\CVGL\FedGeo\features\dino_features\train\drone"  # 特征保存目录
    OUTPUT_DIR = r"D:\CVGL\FedGeo\output\clustered_locations"  # 输出目录
    
    # DINOv2模型路径
    DINOV2_MODEL_PATH = r"D:\CVGL\FedGeo\models\dinov2-main"
    MODEL_NAME = 'dinov2_vitb14'
    
    # 特征提取配置
    BATCH_SIZE = 32
    IMAGE_SIZE = (224, 224)
    
    # 代表选择配置
    N_REPRESENTATIVES = 3  # 每个地点的代表图像数量
    REPRESENTATIVE_METHOD = 'dbscan'  # 'dbscan', 'kmeans', 'diverse'
    
    # 聚类配置
    N_CLUSTERS = 50  # 聚类数量
    FIND_OPTIMAL_CLUSTERS = False  # 是否自动寻找最优聚类数
    MIN_CLUSTERS = 30
    MAX_CLUSTERS = 60
    
    # 设备配置
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# ============================================================================
# DINOv2 模型定义
# ============================================================================

class GeMPool(nn.Module):
    """GeM池化层"""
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
    """DINOv2特征提取器"""
    def __init__(self, model_name='dinov2_vitb14', norm_layer=False, return_token=False):
        super().__init__()
        assert model_name in DINOV2_ARCHS.keys(), f'Unknown model name {model_name}'
        
        self.model = torch.hub.load(ClusterConfig.DINOV2_MODEL_PATH, model_name, source='local')
        self.num_channels = DINOV2_ARCHS[model_name]
        self.norm_layer = norm_layer
        self.return_token = return_token
        self.agg = GeMPool()

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.model.prepare_tokens_with_masks(x)
        
        with torch.no_grad():
            for blk in self.model.blocks:
                x = blk(x)
        x = x.detach()
        
        if self.norm_layer:
            x = self.model.norm(x)
        
        t = x[:, 0]
        f = x[:, 1:]
        f = f.reshape((B, H // 14, W // 14, self.num_channels)).permute(0, 3, 1, 2)
        f = self.agg(f)
        
        if self.return_token:
            return f, t
        return f


# ============================================================================
# Step 1: 特征提取
# ============================================================================

def load_dinov2_model():
    """加载DINOv2模型"""
    model = DINOv2(model_name=ClusterConfig.MODEL_NAME)
    model.eval()
    device = torch.device(ClusterConfig.DEVICE)
    model = model.to(device)
    model.agg = model.agg.to(device)
    print(f"✓ 模型已加载到设备: {device}")
    return model, device


def get_image_transform():
    """获取图像变换"""
    return transforms.Compose([
        transforms.Resize(ClusterConfig.IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])


def extract_single_location_features(location_path: str, model, device, transform, batch_size: int = 32):
    """提取单个地点文件夹中所有图像的特征"""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    image_files = [f for f in os.listdir(location_path) 
                   if Path(f).suffix.lower() in image_extensions]
    
    if len(image_files) == 0:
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
                
                if torch.cuda.is_available():
                    del batch_tensor, batch_features
                    torch.cuda.empty_cache()
            except Exception as e:
                print(f"      ✗ 批次处理失败: {e}")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    
    return np.array(features), image_paths


def extract_all_locations_features(source_dir: str, save_dir: str):
    """提取所有地点的特征并保存"""
    print("\n" + "="*60)
    print("Step 1: 特征提取")
    print("="*60)
    
    model, device = load_dinov2_model()
    transform = get_image_transform()
    
    location_features_dict = {}
    
    if not os.path.exists(source_dir):
        print(f"错误：源目录不存在: {source_dir}")
        return location_features_dict
    
    os.makedirs(save_dir, exist_ok=True)
    
    location_folders = sorted([f for f in os.listdir(source_dir) 
                               if os.path.isdir(os.path.join(source_dir, f))])
    
    print(f"找到 {len(location_folders)} 个地点文件夹")
    
    for idx, location_folder in enumerate(location_folders, 1):
        location_path = os.path.join(source_dir, location_folder)
        print(f"[{idx}/{len(location_folders)}] 处理: {location_folder}")
        
        try:
            features, image_paths = extract_single_location_features(
                location_path, model, device, transform, ClusterConfig.BATCH_SIZE
            )
            if len(features) > 0:
                location_features_dict[location_folder] = (features, image_paths)
                print(f"  ✓ 成功提取 {len(features)} 个特征")
            else:
                print(f"  ⚠ 未提取到特征")
        except Exception as e:
            print(f"  ✗ 处理失败: {e}")
    
    save_path = os.path.join(save_dir, "step1_features.pkl")
    with open(save_path, 'wb') as f:
        pickle.dump(location_features_dict, f)
    
    print(f"\n✓ Step 1 完成! 特征已保存到 {save_path}")
    print(f"✓ 处理了 {len(location_features_dict)} 个地点")
    
    return location_features_dict


# ============================================================================
# Step 2: 代表图像选择
# ============================================================================

def select_representative_images(features: np.ndarray, image_paths: List[str], 
                                n_representatives: int = 3, method: str = 'dbscan'):
    """从单个地点的图像中选择代表图像"""
    if len(features) <= n_representatives:
        return list(range(len(features))), image_paths[:n_representatives]
    
    if method == 'kmeans':
        kmeans = KMeans(n_clusters=n_representatives, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(features)
        
        representatives = []
        for i in range(n_representatives):
            cluster_indices = np.where(clusters == i)[0]
            if len(cluster_indices) == 0:
                continue
            cluster_features = features[cluster_indices]
            cluster_center = kmeans.cluster_centers_[i]
            distances = np.linalg.norm(cluster_features - cluster_center, axis=1)
            closest_idx = cluster_indices[np.argmin(distances)]
            representatives.append(closest_idx)
        
        representative_paths = [image_paths[i] for i in representatives]
        return representatives, representative_paths
    
    elif method == 'dbscan':
        """使用DBSCAN聚类选择代表图像"""
        if len(features) < 10:
            min_samples = max(2, len(features) // 5)
        else:
            min_samples = max(3, min(len(features) // 4, 5))
        
        nbrs = NearestNeighbors(n_neighbors=min_samples)
        nbrs.fit(features)
        distances, _ = nbrs.kneighbors(features)
        k_distances = np.sort(distances[:, min_samples - 1])
        eps = np.percentile(k_distances, 60)
        
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        clusters = dbscan.fit_predict(features)
        
        unique_clusters = [c for c in set(clusters) if c != -1]
        
        if len(unique_clusters) == 0:
            return select_representative_images(features, image_paths, n_representatives, method='diverse')
        
        representatives_per_cluster = max(1, n_representatives // len(unique_clusters))
        cluster_representatives = []
        
        for cluster_id in unique_clusters:
            cluster_indices = np.where(clusters == cluster_id)[0]
            if len(cluster_indices) == 0:
                continue
            
            cluster_features = features[cluster_indices]
            cluster_center = np.mean(cluster_features, axis=0)
            n_from_this_cluster = min(representatives_per_cluster, len(cluster_indices))
            
            if n_from_this_cluster == 1:
                distances = np.linalg.norm(cluster_features - cluster_center, axis=1)
                closest_idx = cluster_indices[np.argmin(distances)]
                cluster_representatives.append(closest_idx)
            else:
                distances = np.linalg.norm(cluster_features - cluster_center, axis=1)
                sorted_indices = np.argsort(distances)
                closest_idx = cluster_indices[sorted_indices[0]]
                cluster_representatives.append(closest_idx)
                
                if n_from_this_cluster > 1 and len(cluster_indices) > 1:
                    median_distance = np.median(distances)
                    median_candidates = []
                    for idx in sorted_indices[1:]:
                        actual_idx = cluster_indices[idx]
                        if abs(distances[idx] - median_distance) < median_distance * 0.5:
                            median_candidates.append(actual_idx)
                    
                    additional_needed = n_from_this_cluster - 1
                    if len(median_candidates) >= additional_needed:
                        additional_reps = np.random.choice(median_candidates, additional_needed, replace=False)
                    else:
                        remaining = [cluster_indices[i] for i in sorted_indices[1:len(cluster_indices)]]
                        additional_reps = remaining[:additional_needed]
                    cluster_representatives.extend(additional_reps)
        
        representative_paths = [image_paths[i] for i in cluster_representatives]
        return cluster_representatives, representative_paths
    
    elif method == 'diverse':
        """多样性选择方法"""
        representatives = [0]
        remaining_indices = list(range(1, len(features)))
        
        for _ in range(n_representatives - 1):
            max_min_distance = -1
            best_idx = -1
            for idx in remaining_indices:
                min_distance = min([np.linalg.norm(features[idx] - features[rep_idx])
                                   for rep_idx in representatives])
                if min_distance > max_min_distance:
                    max_min_distance = min_distance
                    best_idx = idx
            if best_idx != -1:
                representatives.append(best_idx)
                remaining_indices.remove(best_idx)
        
        representative_paths = [image_paths[i] for i in representatives]
        return representatives, representative_paths


def compute_location_representative_features(input_path: str, output_path: str, 
                                            n_representatives: int = 3, method: str = 'dbscan'):
    """为每个地点计算代表特征"""
    print("\n" + "="*60)
    print("Step 2: 代表图像选择")
    print("="*60)
    
    with open(input_path, 'rb') as f:
        location_features_dict = pickle.load(f)
    
    location_rep_features = {}
    location_representatives = {}
    
    for idx, (location_name, (features, image_paths)) in enumerate(location_features_dict.items(), 1):
        print(f"[{idx}/{len(location_features_dict)}] 选择代表: {location_name}")
        
        rep_indices, rep_paths = select_representative_images(
            features, image_paths, n_representatives, method
        )
        
        rep_features = features[rep_indices]
        location_feature = np.mean(rep_features, axis=0)
        
        location_rep_features[location_name] = location_feature
        location_representatives[location_name] = (rep_indices, rep_paths)
        
        print(f"  ✓ 选择了 {len(rep_indices)} 个代表")
    
    result = {
        'location_rep_features': location_rep_features,
        'location_representatives': location_representatives
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(result, f)
    
    print(f"\n✓ Step 2 完成! 代表特征已保存到 {output_path}")
    print(f"✓ 处理了 {len(location_rep_features)} 个地点")
    
    return location_rep_features, location_representatives


# ============================================================================
# Step 3: 地点聚类
# ============================================================================

def find_optimal_clusters(features: np.ndarray, max_clusters: int = 60, min_clusters: int = 30):
    """寻找最优聚类数量"""
    print("正在寻找最优聚类数量...")
    scores = {}
    
    for k in range(min_clusters, min(max_clusters + 1, len(features))):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(features)
        silhouette_avg = silhouette_score(features, cluster_labels)
        scores[k] = silhouette_avg
        print(f"  k={k}, silhouette score={silhouette_avg:.3f}")
    
    optimal_k = max(scores, key=scores.get)
    print(f"✓ 最优聚类数: {optimal_k}")
    return optimal_k, scores


def cluster_locations(input_path: str, output_path: str, n_clusters: int = 50, 
                     find_optimal: bool = False, min_clusters: int = 30, max_clusters: int = 60):
    """对地点进行聚类"""
    print("\n" + "="*60)
    print("Step 3: 地点聚类")
    print("="*60)
    
    with open(input_path, 'rb') as f:
        result = pickle.load(f)
    location_rep_features = result['location_rep_features']
    
    location_names = list(location_rep_features.keys())
    features_matrix = np.array([location_rep_features[name] for name in location_names])
    
    print(f"聚类 {len(location_names)} 个地点...")
    print(f"特征维度: {features_matrix.shape[1]}")
    
    if find_optimal:
        optimal_k, scores = find_optimal_clusters(features_matrix, max_clusters, min_clusters)
        n_clusters = optimal_k
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(features_matrix)
    
    location_to_cluster = {}
    for i, location_name in enumerate(location_names):
        location_to_cluster[location_name] = int(cluster_labels[i])
    
    silhouette_avg = silhouette_score(features_matrix, cluster_labels)
    print(f"✓ Silhouette score: {silhouette_avg:.3f}")
    
    cluster_sizes = {}
    for cluster_id in cluster_labels:
        cluster_sizes[cluster_id] = cluster_sizes.get(cluster_id, 0) + 1
    
    print("\n聚类大小分布:")
    for cluster_id, size in sorted(cluster_sizes.items()):
        print(f"  Cluster {cluster_id:02d}: {size} 个地点")
    
    result = {
        'cluster_labels': cluster_labels,
        'location_to_cluster': location_to_cluster,
        'cluster_centers': kmeans.cluster_centers_,
        'location_names': location_names,
        'n_clusters': n_clusters,
        'silhouette_score': silhouette_avg,
        'cluster_sizes': cluster_sizes
    }
    
    with open(output_path, 'wb') as f:
        pickle.dump(result, f)
    
    print(f"\n✓ Step 3 完成! 聚类结果已保存到 {output_path}")
    
    return cluster_labels, location_to_cluster, kmeans.cluster_centers_


# ============================================================================
# Step 4: 数据重组和CSV生成
# ============================================================================

def create_clustered_folder_structure(clustering_path: str, features_path: str, 
                                     source_dir: str, output_dir: str):
    """根据聚类结果创建文件夹结构"""
    print("\n" + "="*60)
    print("Step 4: 数据重组")
    print("="*60)
    
    with open(clustering_path, 'rb') as f:
        clustering_result = pickle.load(f)
    location_to_cluster = clustering_result['location_to_cluster']
    
    with open(features_path, 'rb') as f:
        location_features_dict = pickle.load(f)
    
    os.makedirs(output_dir, exist_ok=True)
    
    cluster_info = {}
    cluster_stats = {}
    
    for location_name, cluster_id in location_to_cluster.items():
        if cluster_id not in cluster_info:
            cluster_info[cluster_id] = []
            cluster_stats[cluster_id] = {'locations': 0, 'total_images': 0}
        
        cluster_info[cluster_id].append(location_name)
        cluster_stats[cluster_id]['locations'] += 1
        
        if location_name in location_features_dict:
            features, image_paths = location_features_dict[location_name]
            cluster_stats[cluster_id]['total_images'] += len(image_paths)
    
    total_copied = 0
    for cluster_id, locations in cluster_info.items():
        cluster_dir = os.path.join(output_dir, f"cluster_{cluster_id:02d}")
        os.makedirs(cluster_dir, exist_ok=True)
        
        stats = cluster_stats[cluster_id]
        print(f"创建 cluster_{cluster_id:02d}: {stats['locations']} 个地点, {stats['total_images']} 张图像")
        
        for location_name in locations:
            src_path = os.path.join(source_dir, location_name)
            dst_path = os.path.join(cluster_dir, location_name)
            
            if os.path.exists(src_path) and not os.path.exists(dst_path):
                try:
                    shutil.copytree(src_path, dst_path)
                    total_copied += 1
                except Exception as e:
                    print(f"  ✗ 复制失败 {location_name}: {e}")
            elif os.path.exists(dst_path):
                print(f"  - {location_name} 已存在，跳过")
    
    print(f"\n✓ 共复制 {total_copied} 个地点文件夹")
    
    return cluster_info, cluster_stats


def generate_csv_files(clustering_path: str, features_path: str, output_dir: str):
    """生成CSV文件"""
    print("\n" + "="*60)
    print("Step 5: 生成CSV文件")
    print("="*60)
    
    # 加载数据
    with open(clustering_path, 'rb') as f:
        clustering_result = pickle.load(f)
    
    with open(features_path, 'rb') as f:
        location_features_dict = pickle.load(f)
    
    location_to_cluster = clustering_result['location_to_cluster']
    
    # 1. 生成总体CSV：所有地点和对应的聚类
    overall_data = []
    for location_name, cluster_id in location_to_cluster.items():
        num_images = 0
        if location_name in location_features_dict:
            features, image_paths = location_features_dict[location_name]
            num_images = len(image_paths)
        
        overall_data.append({
            'location_id': location_name,
            'cluster_id': f'cluster_{cluster_id:02d}',
            'cluster_number': cluster_id,
            'num_images': num_images
        })
    
    overall_df = pd.DataFrame(overall_data)
    overall_csv_path = os.path.join(output_dir, 'clustering_overall.csv')
    overall_df.to_csv(overall_csv_path, index=False, encoding='utf-8-sig')
    print(f"✓ 总体CSV已保存: {overall_csv_path}")
    
    # 2. 为每个聚类生成单独的CSV文件
    cluster_info = {}
    for location_name, cluster_id in location_to_cluster.items():
        if cluster_id not in cluster_info:
            cluster_info[cluster_id] = []
        cluster_info[cluster_id].append(location_name)
    
    for cluster_id, locations in cluster_info.items():
        cluster_data = []
        for location_name in locations:
            num_images = 0
            if location_name in location_features_dict:
                features, image_paths = location_features_dict[location_name]
                num_images = len(image_paths)
            
            cluster_data.append({
                'location_id': location_name,
                'num_images': num_images
            })
        
        cluster_df = pd.DataFrame(cluster_data)
        cluster_dir = os.path.join(output_dir, f"cluster_{cluster_id:02d}")
        cluster_csv_path = os.path.join(cluster_dir, f"cluster_{cluster_id:02d}_locations.csv")
        cluster_df.to_csv(cluster_csv_path, index=False, encoding='utf-8-sig')
        print(f"✓ Cluster {cluster_id:02d} CSV已保存: {cluster_csv_path}")
    
    # 3. 生成聚类统计CSV
    cluster_stats_data = []
    for cluster_id in sorted(cluster_info.keys()):
        locations = cluster_info[cluster_id]
        total_images = sum([
            len(location_features_dict[loc][1]) if loc in location_features_dict else 0
            for loc in locations
        ])
        
        cluster_stats_data.append({
            'cluster_id': f'cluster_{cluster_id:02d}',
            'cluster_number': cluster_id,
            'num_locations': len(locations),
            'total_images': total_images,
            'avg_images_per_location': total_images / len(locations) if len(locations) > 0 else 0
        })
    
    stats_df = pd.DataFrame(cluster_stats_data)
    stats_csv_path = os.path.join(output_dir, 'clustering_statistics.csv')
    stats_df.to_csv(stats_csv_path, index=False, encoding='utf-8-sig')
    print(f"✓ 统计CSV已保存: {stats_csv_path}")
    
    print(f"\n✓ Step 5 完成! 共生成 {len(cluster_info) + 2} 个CSV文件")
    
    return overall_df, stats_df


# ============================================================================
# 主流程
# ============================================================================

def run_full_pipeline(config: ClusterConfig = None):
    """运行完整的聚类流程"""
    if config is None:
        config = ClusterConfig()
    
    print("="*60)
    print("FedGeo 完整聚类流程")
    print("="*60)
    print(f"源数据目录: {config.SOURCE_DIR}")
    print(f"特征保存目录: {config.FEATURES_DIR}")
    print(f"输出目录: {config.OUTPUT_DIR}")
    print("="*60)
    
    # 确保目录存在
    os.makedirs(config.FEATURES_DIR, exist_ok=True)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    # Step 1: 特征提取
    step1_path = os.path.join(config.FEATURES_DIR, "step1_features.pkl")
    if not os.path.exists(step1_path):
        location_features_dict = extract_all_locations_features(
            config.SOURCE_DIR, config.FEATURES_DIR
        )
    else:
        print(f"\n✓ Step 1 特征文件已存在，跳过特征提取")
        print(f"  如需重新提取，请删除: {step1_path}")
        with open(step1_path, 'rb') as f:
            location_features_dict = pickle.load(f)
    
    # Step 2: 代表选择
    step2_path = os.path.join(config.FEATURES_DIR, "step2_representatives.pkl")
    if not os.path.exists(step2_path):
        location_rep_features, location_representatives = compute_location_representative_features(
            step1_path, step2_path, config.N_REPRESENTATIVES, config.REPRESENTATIVE_METHOD
        )
    else:
        print(f"\n✓ Step 2 代表特征文件已存在，跳过代表选择")
        print(f"  如需重新选择，请删除: {step2_path}")
        with open(step2_path, 'rb') as f:
            result = pickle.load(f)
            location_rep_features = result['location_rep_features']
            location_representatives = result['location_representatives']
    
    # Step 3: 地点聚类
    step3_path = os.path.join(config.FEATURES_DIR, "step3_clustering.pkl")
    if not os.path.exists(step3_path):
        cluster_labels, location_to_cluster, cluster_centers = cluster_locations(
            step2_path, step3_path, config.N_CLUSTERS, 
            config.FIND_OPTIMAL_CLUSTERS, config.MIN_CLUSTERS, config.MAX_CLUSTERS
        )
    else:
        print(f"\n✓ Step 3 聚类结果文件已存在，跳过聚类")
        print(f"  如需重新聚类，请删除: {step3_path}")
        with open(step3_path, 'rb') as f:
            clustering_result = pickle.load(f)
            location_to_cluster = clustering_result['location_to_cluster']
    
    # Step 4: 数据重组
    cluster_info, cluster_stats = create_clustered_folder_structure(
        step3_path, step1_path, config.SOURCE_DIR, config.OUTPUT_DIR
    )
    
    # Step 5: 生成CSV文件
    overall_df, stats_df = generate_csv_files(step3_path, step1_path, config.OUTPUT_DIR)
    
    print("\n" + "="*60)
    print("✓ 完整流程执行完成!")
    print("="*60)
    print(f"输出目录: {config.OUTPUT_DIR}")
    print(f"聚类数量: {len(cluster_info)}")
    print(f"总地点数: {len(location_to_cluster)}")
    print("="*60)
    
    return {
        'location_features_dict': location_features_dict,
        'location_rep_features': location_rep_features,
        'location_to_cluster': location_to_cluster,
        'cluster_info': cluster_info,
        'cluster_stats': cluster_stats,
        'overall_df': overall_df,
        'stats_df': stats_df
    }


if __name__ == "__main__":
    # 运行完整流程
    results = run_full_pipeline()
    
    print("\n生成的文件:")
    print(f"  1. 特征文件: {os.path.join(ClusterConfig.FEATURES_DIR, 'step1_features.pkl')}")
    print(f"  2. 代表特征: {os.path.join(ClusterConfig.FEATURES_DIR, 'step2_representatives.pkl')}")
    print(f"  3. 聚类结果: {os.path.join(ClusterConfig.FEATURES_DIR, 'step3_clustering.pkl')}")
    print(f"  4. 聚类文件夹: {ClusterConfig.OUTPUT_DIR}/cluster_XX/")
    print(f"  5. CSV文件:")
    print(f"     - {os.path.join(ClusterConfig.OUTPUT_DIR, 'clustering_overall.csv')}")
    print(f"     - {os.path.join(ClusterConfig.OUTPUT_DIR, 'clustering_statistics.csv')}")
    print(f"     - {os.path.join(ClusterConfig.OUTPUT_DIR, 'cluster_XX/cluster_XX_locations.csv')}")

