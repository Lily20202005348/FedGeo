from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import numpy as np
import pickle


# second cluster with the selected representative features, find locations
def find_optimal_clusters(features, max_clusters=60, min_clusters=30):
    """寻找最优聚类数量"""
    scores = {}

    for k in range(min_clusters, min(max_clusters + 1, len(features))):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(features)

        silhouette_avg = silhouette_score(features, cluster_labels)
        scores[k] = silhouette_avg
        print(f"k={k}, silhouette score={silhouette_avg:.3f}")

    optimal_k = max(scores, key=scores.get)
    print(f"Optimal number of clusters: {optimal_k}")

    return optimal_k, scores


def cluster_locations(input_path="step2_representatives.pkl",
                      output_path="step3_clustering.pkl",
                      n_clusters=50,
                      find_optimal=False):
    """
    对地点进行聚类

    Args:
        input_path: 步骤2保存的代表特征文件
        output_path: 保存聚类结果的文件
        n_clusters: 聚类数量
        find_optimal: 是否自动寻找最优聚类数

    Returns:
        cluster_labels: 聚类标签
        location_to_cluster: {location_name: cluster_id}
        cluster_centers: 聚类中心
    """
    # 加载步骤2的结果
    with open(input_path, 'rb') as f:
        result = pickle.load(f)
    location_rep_features = result['location_rep_features']

    # 准备特征矩阵
    location_names = list(location_rep_features.keys())
    features_matrix = np.array([location_rep_features[name] for name in location_names])

    print(f"Clustering {len(location_names)} locations...")
    print(f"Feature dimension: {features_matrix.shape[1]}")

    # 寻找最优聚类数
    if find_optimal:
        optimal_k, scores = find_optimal_clusters(features_matrix)
        n_clusters = optimal_k

    # 执行聚类
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(features_matrix)

    # 创建地点到聚类的映射
    location_to_cluster = {}
    for i, location_name in enumerate(location_names):
        location_to_cluster[location_name] = int(cluster_labels[i])

    # 计算聚类质量
    silhouette_avg = silhouette_score(features_matrix, cluster_labels)
    print(f"Silhouette score for {n_clusters} clusters: {silhouette_avg:.3f}")

    # 分析聚类结果
    cluster_sizes = {}
    for cluster_id in cluster_labels:
        cluster_sizes[cluster_id] = cluster_sizes.get(cluster_id, 0) + 1

    print("\nCluster sizes:")
    for cluster_id, size in sorted(cluster_sizes.items()):
        print(f"  Cluster {cluster_id}: {size} locations")

    # 保存结果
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

    print(f"\nStep 3 complete! Clustering results saved to {output_path}")

    return cluster_labels, location_to_cluster, kmeans.cluster_centers_


def load_clustering_results(save_path="step3_clustering.pkl"):
    """加载保存的聚类结果"""
    with open(save_path, 'rb') as f:
        result = pickle.load(f)
    print(f"Loaded clustering results: {result['n_clusters']} clusters, "
          f"silhouette score: {result['silhouette_score']:.3f}")
    return result


# 独立运行示例
if __name__ == "__main__":
    import os

    save_path = r"D:\CVGL\FedGeo\features\dino_features\train\drone"
    load_path = os.path.join(save_path, "step2_representatives.pkl")
    out_path = r"D:\CVGL\FedGeo\features\dino_features\train\drone\step3_clustering.pkl"

    cluster_labels, location_to_cluster, cluster_centers = cluster_locations(
        input_path=load_path,
        output_path=out_path,
        n_clusters=50,
        find_optimal=False  # 设为True可以自动寻找最优聚类数
    )
