import os
import shutil
import pickle


def create_clustered_folder_structure(clustering_path="step3_clustering.pkl",
                                      features_path="step1_features.pkl",
                                      source_dir=r"G:\Dataset\University-Release\train\drone",
                                      output_dir="clustered_locations"):
    """
    根据聚类结果创建文件夹结构

    Args:
        clustering_path: 步骤3保存的聚类结果文件
        features_path: 步骤1保存的特征文件（用于统计图像数量）
        source_dir: 原始数据目录
        output_dir: 输出目录

    Returns:
        cluster_info: 聚类信息统计
    """
    # 加载聚类结果
    with open(clustering_path, 'rb') as f:
        clustering_result = pickle.load(f)
    location_to_cluster = clustering_result['location_to_cluster']

    # 加载特征文件（用于统计）
    with open(features_path, 'rb') as f:
        location_features_dict = pickle.load(f)

    os.makedirs(output_dir, exist_ok=True)

    cluster_info = {}
    cluster_stats = {}

    # 按聚类组织
    for location_name, cluster_id in location_to_cluster.items():
        if cluster_id not in cluster_info:
            cluster_info[cluster_id] = []
            cluster_stats[cluster_id] = {'locations': 0, 'total_images': 0}

        cluster_info[cluster_id].append(location_name)
        cluster_stats[cluster_id]['locations'] += 1

        # 统计图像数量
        if location_name in location_features_dict:
            features, image_paths = location_features_dict[location_name]
            cluster_stats[cluster_id]['total_images'] += len(image_paths)

    # 创建聚类文件夹并复制数据
    total_copied = 0
    for cluster_id, locations in cluster_info.items():
        cluster_dir = os.path.join(output_dir, f"cluster_{cluster_id:02d}")
        os.makedirs(cluster_dir, exist_ok=True)

        stats = cluster_stats[cluster_id]
        print(f"Creating cluster_{cluster_id:02d}: {stats['locations']} locations, "
              f"{stats['total_images']} images")

        # 复制每个地点的文件夹
        for location_name in locations:
            src_path = os.path.join(source_dir, location_name)
            dst_path = os.path.join(cluster_dir, location_name)

            if os.path.exists(src_path) and not os.path.exists(dst_path):
                try:
                    shutil.copytree(src_path, dst_path)
                    total_copied += 1
                    print(f"  ✓ Copied {location_name}")
                except Exception as e:
                    print(f"  ✗ Error copying {location_name}: {e}")
            elif os.path.exists(dst_path):
                print(f"  - {location_name} already exists, skipping")
            else:
                print(f"  ✗ Source not found: {src_path}")

    print(f"\nTotal locations copied: {total_copied}")

    return cluster_info, cluster_stats


def save_clustering_results(clustering_path="step3_clustering.pkl",
                            cluster_info=None,
                            cluster_stats=None,
                            output_dir="clustered_locations"):
    """保存聚类结果和统计信息"""

    # 加载聚类结果
    with open(clustering_path, 'rb') as f:
        clustering_result = pickle.load(f)

    # 如果没有提供cluster_info，从聚类结果中生成
    if cluster_info is None:
        location_to_cluster = clustering_result['location_to_cluster']
        cluster_info = {}
        for location_name, cluster_id in location_to_cluster.items():
            if cluster_id not in cluster_info:
                cluster_info[cluster_id] = []
            cluster_info[cluster_id].append(location_name)

    # 创建完整的结果
    final_results = {
        'clustering_summary': {
            'total_clusters': len(cluster_info),
            'total_locations': len(clustering_result['location_to_cluster']),
            'silhouette_score': clustering_result['silhouette_score'],
            'avg_locations_per_cluster': len(clustering_result['location_to_cluster']) / len(cluster_info)
        },
        'cluster_info': cluster_info,
        'location_to_cluster': clustering_result['location_to_cluster'],
        'cluster_sizes': clustering_result['cluster_sizes']
    }

    if cluster_stats:
        final_results['cluster_stats'] = cluster_stats

    print(f"\nStep 4 complete! Results saved to {output_dir}")
    print(f"Summary: {len(cluster_info)} clusters, {len(clustering_result['location_to_cluster'])} locations")

    return final_results


if __name__ == "__main__":
    SOURCE_DIR = r"G:\Dataset\University-Release\train\drone"
    OUTPUT_DIR = r"D:\CVGL\FedGeo\output\clustered_locations"

    cluster_info, cluster_stats = create_clustered_folder_structure(
        clustering_path=r"D:\CVGL\FedGeo\features\dino_features\train\drone\step3_clustering.pkl",
        features_path=r"D:\CVGL\FedGeo\features\dino_features\train\drone\step1_features.pkl",
        source_dir=SOURCE_DIR,
        output_dir=OUTPUT_DIR
    )

    final_results = save_clustering_results(
        clustering_path=r"D:\CVGL\FedGeo\features\dino_features\train\drone\step3_clustering.pkl",
        cluster_info=cluster_info,
        cluster_stats=cluster_stats,
        output_dir=OUTPUT_DIR
    )
