from sklearn.cluster import KMeans
import numpy as np
import pickle


# the default selected representative cluster features is 3
def select_representative_images(features, image_paths, n_representatives=3, method='dbscan'):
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

    # ----------------------- add DBSCAN method ???????? ------------------------------ #
    # need test to verify
    elif method == 'dbscan':
        """使用DBSCAN聚类选择代表图像 - 改进版本"""
        from sklearn.cluster import DBSCAN
        from sklearn.neighbors import NearestNeighbors

        # 自动估计DBSCAN参数
        if len(features) < 10:
            min_samples = max(2, len(features) // 5)
        else:
            min_samples = max(3, min(len(features) // 4, 5))

        # 估计eps参数
        nbrs = NearestNeighbors(n_neighbors=min_samples)
        nbrs.fit(features)
        distances, _ = nbrs.kneighbors(features)
        k_distances = np.sort(distances[:, min_samples - 1])
        eps = np.percentile(k_distances, 60)

        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        clusters = dbscan.fit_predict(features)

        # 只处理真正的聚类（排除噪声点）
        unique_clusters = [c for c in set(clusters) if c != -1]
        cluster_representatives = []

        print(f"DBSCAN found {len(unique_clusters)} clusters and {list(clusters).count(-1)} noise points")

        if len(unique_clusters) == 0:
            # 如果DBSCAN没有找到任何聚类，回退到其他方法
            print("No clusters found by DBSCAN, falling back to diverse selection")
            return select_representative_images(features, image_paths, n_representatives, method='diverse')

        # 从每个有效聚类中选择代表
        representatives_per_cluster = max(1, n_representatives // len(unique_clusters))

        for cluster_id in unique_clusters:
            cluster_indices = np.where(clusters == cluster_id)[0]
            if len(cluster_indices) == 0:
                continue

            # 计算聚类中心
            cluster_features = features[cluster_indices]
            cluster_center = np.mean(cluster_features, axis=0)

            # 从该聚类中选择多个代表（如果聚类足够大）
            n_from_this_cluster = min(representatives_per_cluster, len(cluster_indices))

            if n_from_this_cluster == 1:
                # 选择最接近中心的点
                distances = np.linalg.norm(cluster_features - cluster_center, axis=1)
                closest_idx = cluster_indices[np.argmin(distances)]
                cluster_representatives.append(closest_idx)
            else:
                # 选择多个代表：最接近中心的 + 一些多样性点
                distances = np.linalg.norm(cluster_features - cluster_center, axis=1)
                sorted_indices = np.argsort(distances)

                # 选择最接近中心的
                closest_idx = cluster_indices[sorted_indices[0]]
                cluster_representatives.append(closest_idx)

                # 如果需要更多代表，选择距离适中的点
                if n_from_this_cluster > 1 and len(cluster_indices) > 1:
                    # 选择距离中位数附近的点
                    median_distance = np.median(distances)
                    median_candidates = []

                    for idx in sorted_indices[1:]:  # 排除已选择的最近点
                        actual_idx = cluster_indices[idx]
                        if abs(distances[idx] - median_distance) < median_distance * 0.5:
                            median_candidates.append(actual_idx)

                    # 从候选中随机选择
                    additional_needed = n_from_this_cluster - 1
                    if len(median_candidates) >= additional_needed:
                        additional_reps = np.random.choice(median_candidates,
                                                           additional_needed,
                                                           replace=False)
                    else:
                        # 如果候选不够，从剩余点中选择
                        remaining = [cluster_indices[i] for i in sorted_indices[1:len(cluster_indices)]]
                        additional_reps = remaining[:additional_needed]

                    cluster_representatives.extend(additional_reps)

    elif method == 'diverse':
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

    # representative_paths = [image_paths[i] for i in representatives]
    representative_paths = [image_paths[i] for i in cluster_representatives]
    return cluster_representatives, representative_paths


def compute_location_representative_features(input_path="step1_features.pkl",
                                             output_path="step2_representatives.pkl",
                                             n_representatives=3):
    """
    为每个地点计算代表特征
    Returns:
        location_rep_features: {location_name: representative_feature_vector}
        location_representatives: {location_name: (rep_indices, rep_paths)}
    """
    # 加载步骤1的结果
    with open(input_path, 'rb') as f:
        location_features_dict = pickle.load(f)

    location_rep_features = {}
    location_representatives = {}

    for location_name, (features, image_paths) in location_features_dict.items():
        print(f"Selecting representatives for: {location_name}")

        rep_indices, rep_paths = select_representative_images(
            features, image_paths, n_representatives
        )

        # 计算代表特征（取平均值）
        rep_features = features[rep_indices]
        location_feature = np.mean(rep_features, axis=0)

        location_rep_features[location_name] = location_feature
        location_representatives[location_name] = (rep_indices, rep_paths)

        print(f"  Selected {len(rep_indices)} representatives")

    # 保存结果
    result = {
        'location_rep_features': location_rep_features,
        'location_representatives': location_representatives
    }

    with open(output_path, 'wb') as f:
        pickle.dump(result, f)

    print(f"\nStep 2 complete! Representatives saved to {output_path}")
    print(f"Computed representatives for {len(location_rep_features)} locations")

    return location_rep_features, location_representatives


def load_representatives(save_path="step2_representatives.pkl"):
    """加载保存的代表特征"""
    with open(save_path, 'rb') as f:
        result = pickle.load(f)
    location_rep_features = result['location_rep_features']
    location_representatives = result['location_representatives']
    print(f"Loaded representatives for {len(location_rep_features)} locations")
    return location_rep_features, location_representatives


if __name__ == "__main__":
    import os

    save_path = r"D:\CVGL\FedGeo\features\dino_features\train\drone"
    load_path = os.path.join(save_path, "step1_features.pkl")
    out_path = r"D:\CVGL\FedGeo\features\dino_features\train\drone\step2_representatives.pkl"
    location_rep_features, location_representatives = compute_location_representative_features(
        input_path=load_path,
        output_path=out_path,
        n_representatives=3
    )
