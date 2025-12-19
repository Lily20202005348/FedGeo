from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd
from PIL import Image
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import os
import random
import json


class NumpyEncoder(json.JSONEncoder):
    """自定义JSON编码器，处理NumPy数据类型"""

    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super(NumpyEncoder, self).default(obj)


def ensure_file_path(save_path, default_filename):
    """确保save_path是文件路径而不是目录"""
    save_path = Path(save_path)

    if save_path.is_dir():
        save_path = save_path / default_filename

    save_path.parent.mkdir(parents=True, exist_ok=True)

    return str(save_path)


def convert_numpy_types(obj):
    """递归转换字典中的NumPy类型为Python原生类型"""
    if isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, np.bool_):
        return bool(obj)
    else:
        return obj


def get_representative_image_for_location(location_name, location_representatives, location_features_dict):
    """获取每个地点的代表图像路径"""
    if location_name in location_representatives:
        rep_indices, rep_paths = location_representatives[location_name]
        if rep_paths:
            return rep_paths[0]

    if location_name in location_features_dict:
        features, image_paths = location_features_dict[location_name]
        if image_paths:
            return random.choice(image_paths)

    return None


def load_and_resize_image(image_path, size=(64, 64)):
    """加载并调整图像大小"""
    try:
        with Image.open(image_path) as img:
            if img.mode != 'RGB':
                img = img.convert('RGB')

            img.thumbnail(size, Image.Resampling.LANCZOS)

            background = Image.new('RGB', size, (255, 255, 255))
            x = (size[0] - img.size[0]) // 2
            y = (size[1] - img.size[1]) // 2
            background.paste(img, (x, y))

            return np.array(background)
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return np.full((*size[::-1], 3), 128, dtype=np.uint8)


def select_representative_clusters(cluster_labels, location_names, cluster_sizes,
                                   n_clusters_to_show=10, selection_method='balanced'):
    """选择代表性的聚类进行展示"""
    total_clusters = len(cluster_sizes)
    n_clusters_to_show = min(n_clusters_to_show, total_clusters)

    if selection_method == 'largest':
        sorted_clusters = sorted(cluster_sizes.items(), key=lambda x: x[1], reverse=True)
        selected_clusters = [cluster_id for cluster_id, _ in sorted_clusters[:n_clusters_to_show]]

    elif selection_method == 'balanced':
        sorted_clusters = sorted(cluster_sizes.items(), key=lambda x: x[1], reverse=True)

        large_clusters = sorted_clusters[:max(1, n_clusters_to_show // 3)]
        mid_start = len(sorted_clusters) // 3
        mid_end = 2 * len(sorted_clusters) // 3
        mid_clusters = sorted_clusters[mid_start:mid_end]
        mid_clusters = mid_clusters[:max(1, n_clusters_to_show // 3)]
        small_clusters = sorted_clusters[-max(1, n_clusters_to_show // 3):]

        selected_clusters = ([c[0] for c in large_clusters] +
                             [c[0] for c in mid_clusters] +
                             [c[0] for c in small_clusters])

        if len(selected_clusters) < n_clusters_to_show:
            remaining = set(cluster_sizes.keys()) - set(selected_clusters)
            additional = random.sample(list(remaining),
                                       min(n_clusters_to_show - len(selected_clusters), len(remaining)))
            selected_clusters.extend(additional)

    elif selection_method == 'diverse':
        sorted_clusters = sorted(cluster_sizes.items(), key=lambda x: x[0])
        step = max(1, len(sorted_clusters) // n_clusters_to_show)
        selected_clusters = [sorted_clusters[i * step][0] for i in range(n_clusters_to_show)]

    selected_mask = np.isin(cluster_labels, selected_clusters)

    print(f"Selected {len(selected_clusters)} clusters to display: {sorted(selected_clusters)}")
    for cluster_id in sorted(selected_clusters):
        print(f"  Cluster {cluster_id}: {cluster_sizes[cluster_id]} locations")

    return selected_clusters, selected_mask


def visualize_clusters_2d(features_matrix, cluster_labels, location_names,
                          method='tsne', save_path=None, figsize=(12, 8)):
    """使用2D降维可视化聚类结果（普通散点图）"""
    print(f"Creating 2D visualization using {method.upper()}...")

    if method == 'tsne':
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(features_matrix) - 1))
        coords_2d = reducer.fit_transform(features_matrix)
    elif method == 'pca':
        reducer = PCA(n_components=2, random_state=42)
        coords_2d = reducer.fit_transform(features_matrix)
        explained_variance = reducer.explained_variance_ratio_
        print(f"PCA explained variance: {explained_variance[0]:.3f}, {explained_variance[1]:.3f}")

    plt.figure(figsize=figsize)

    n_clusters = len(np.unique(cluster_labels))
    colors = plt.cm.Set3(np.linspace(0, 1, n_clusters))

    for cluster_id in np.unique(cluster_labels):
        mask = cluster_labels == cluster_id
        plt.scatter(coords_2d[mask, 0], coords_2d[mask, 1],
                    c=[colors[cluster_id]], label=f'Cluster {cluster_id}',
                    alpha=0.7, s=50)

    plt.xlabel(f'{method.upper()} Component 1')
    plt.ylabel(f'{method.upper()} Component 2')
    plt.title(f'Location Clustering Visualization ({method.upper()})')

    if n_clusters <= 20:
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"2D visualization saved to: {save_path}")

    plt.show()


def visualize_selected_clusters_with_thumbnails(features_matrix, cluster_labels, location_names,
                                                location_representatives, location_features_dict,
                                                n_clusters_to_show=10, selection_method='balanced',
                                                method='tsne', save_path=None, figsize=(16, 12),
                                                thumbnail_size=(40, 40), zoom=0.6,
                                                max_images_per_cluster=8):
    """可视化选定的几个聚类，显示更多代表图像"""
    print(f"Creating selective visualization with {n_clusters_to_show} representative clusters...")

    cluster_sizes = {}
    for cluster_id in cluster_labels:
        cluster_id = int(cluster_id)
        cluster_sizes[cluster_id] = cluster_sizes.get(cluster_id, 0) + 1

    selected_clusters, selected_mask = select_representative_clusters(
        cluster_labels, location_names, cluster_sizes,
        n_clusters_to_show, selection_method
    )

    selected_features = features_matrix[selected_mask]
    selected_labels = cluster_labels[selected_mask]
    selected_names = [name for name, mask in zip(location_names, selected_mask) if mask]

    if method == 'tsne':
        reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(selected_features) - 1))
        coords_2d = reducer.fit_transform(selected_features)
    elif method == 'pca':
        reducer = PCA(n_components=2, random_state=42)
        coords_2d = reducer.fit_transform(selected_features)
        explained_variance = reducer.explained_variance_ratio_
        print(f"PCA explained variance: {explained_variance[0]:.3f}, {explained_variance[1]:.3f}")

    fig, ax = plt.subplots(figsize=figsize)

    unique_selected = np.unique(selected_labels)
    colors = plt.cm.tab10(np.linspace(0, 1, len(unique_selected)))
    color_map = {cluster_id: colors[i] for i, cluster_id in enumerate(unique_selected)}

    print(f"Displaying up to {max_images_per_cluster} images per cluster...")

    cluster_to_coords = {}
    for cluster_id in unique_selected:
        cluster_to_coords[cluster_id] = []

    for i, (name, label) in enumerate(zip(selected_names, selected_labels)):
        cluster_to_coords[label].append((i, name, coords_2d[i]))

    displayed_count = 0
    for cluster_id, coords_list in cluster_to_coords.items():
        # 增加每个聚类显示的图像数量
        if len(coords_list) > max_images_per_cluster:
            selected_coords = random.sample(coords_list, max_images_per_cluster)
        else:
            selected_coords = coords_list

        cluster_color = color_map[cluster_id]

        # 显示该聚类的所有点（小圆点）
        cluster_coords = np.array([coord[2] for coord in coords_list])
        ax.scatter(cluster_coords[:, 0], cluster_coords[:, 1],
                   c=[cluster_color], alpha=0.3, s=20, edgecolors='none')

        # 为选中的点显示缩略图
        for idx, name, (x, y) in selected_coords:
            image_path = get_representative_image_for_location(
                name, location_representatives, location_features_dict
            )

            if image_path and os.path.exists(image_path):
                try:
                    image_array = load_and_resize_image(image_path, thumbnail_size)
                    imagebox = OffsetImage(image_array, zoom=zoom)

                    ab = AnnotationBbox(imagebox, (x, y),
                                        xycoords='data',
                                        frameon=True,
                                        boxcoords="offset points",
                                        pad=0.3)

                    ab.patch.set_edgecolor(cluster_color)
                    ab.patch.set_linewidth(2.5)
                    ab.patch.set_alpha(0.9)

                    ax.add_artist(ab)
                    displayed_count += 1

                except Exception as e:
                    print(f"Error displaying thumbnail for {name}: {e}")
                    ax.scatter(x, y, c=[cluster_color], s=60, alpha=0.8, edgecolors='white', linewidth=1)
            else:
                ax.scatter(x, y, c=[cluster_color], s=60, alpha=0.8, edgecolors='white', linewidth=1)

    print(f"Successfully displayed {displayed_count} thumbnails")

    margin = 0.15
    x_margin = (coords_2d[:, 0].max() - coords_2d[:, 0].min()) * margin
    y_margin = (coords_2d[:, 1].max() - coords_2d[:, 1].min()) * margin

    ax.set_xlim(coords_2d[:, 0].min() - x_margin, coords_2d[:, 0].max() + x_margin)
    ax.set_ylim(coords_2d[:, 1].min() - y_margin, coords_2d[:, 1].max() + y_margin)

    ax.set_xlabel(f'{method.upper()} Component 1', fontsize=12)
    ax.set_ylabel(f'{method.upper()} Component 2', fontsize=12)
    ax.set_title(f'{len(selected_clusters)} Representative Clusters with Thumbnails ({method.upper()})',
                 fontsize=14, fontweight='bold')

    legend_elements = []
    for cluster_id in sorted(unique_selected):
        size = cluster_sizes[cluster_id]
        legend_elements.append(plt.Rectangle((0, 0), 1, 1, facecolor=color_map[cluster_id],
                                             edgecolor='black', alpha=0.7,
                                             label=f'Cluster {cluster_id} ({size} locations)'))

    ax.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)

    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(True, alpha=0.2)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white',
                    edgecolor='none', pad_inches=0.2)
        print(f"Selective visualization saved to: {save_path}")

    plt.show()


def create_focused_thumbnail_grid(cluster_labels, location_names, location_representatives,
                                  location_features_dict, n_clusters_to_show=8,
                                  max_images_per_cluster=9, save_path=None):
    """创建聚焦的缩略图网格，显示更多图像"""
    cluster_sizes = {}
    for cluster_id in cluster_labels:
        cluster_id = int(cluster_id)
        cluster_sizes[cluster_id] = cluster_sizes.get(cluster_id, 0) + 1

    selected_clusters, _ = select_representative_clusters(
        cluster_labels, location_names, cluster_sizes,
        n_clusters_to_show, 'balanced'
    )

    cluster_to_locations = {}
    for location_name, cluster_id in zip(location_names, cluster_labels):
        if cluster_id in selected_clusters:
            if cluster_id not in cluster_to_locations:
                cluster_to_locations[cluster_id] = []
            cluster_to_locations[cluster_id].append(location_name)

    n_clusters = len(selected_clusters)
    cols = min(3, n_clusters)  # 减少列数以给每个聚类更多空间
    rows = (n_clusters + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 8))

    if rows == 1 and cols == 1:
        axes = [[axes]]
    elif rows == 1:
        axes = [axes]
    elif cols == 1:
        axes = [[ax] for ax in axes]

    for i, cluster_id in enumerate(sorted(selected_clusters)):
        row = i // cols
        col = i % cols

        if row < len(axes) and col < len(axes[row]):
            ax = axes[row][col]
        else:
            continue

        locations = cluster_to_locations[cluster_id]
        display_locations = locations[:max_images_per_cluster]

        # 计算子网格布局
        grid_cols = min(3, len(display_locations))
        grid_rows = (len(display_locations) + grid_cols - 1) // grid_cols

        # 创建子图网格
        for j, location_name in enumerate(display_locations):
            image_path = get_representative_image_for_location(
                location_name, location_representatives, location_features_dict
            )

            if image_path and os.path.exists(image_path):
                try:
                    image_array = load_and_resize_image(image_path, (80, 80))

                    sub_row = j // grid_cols
                    sub_col = j % grid_cols

                    # 计算在主子图中的位置
                    x_offset = sub_col * 0.33
                    y_offset = 1 - (sub_row + 1) * (0.8 / grid_rows)
                    width = 0.3
                    height = 0.7 / grid_rows

                    # 创建子轴
                    sub_ax = fig.add_axes([
                        ax.get_position().x0 + x_offset * ax.get_position().width,
                        ax.get_position().y0 + y_offset * ax.get_position().height,
                        width * ax.get_position().width,
                        height * ax.get_position().height
                    ])

                    sub_ax.imshow(image_array)
                    sub_ax.set_xticks([])
                    sub_ax.set_yticks([])
                    sub_ax.set_title(location_name, fontsize=8, pad=2)

                except Exception as e:
                    print(f"Error loading image for {location_name}: {e}")

        ax.set_title(f'Cluster {cluster_id}\n({len(locations)} locations)',
                     fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.axis('off')

    # 隐藏多余的子图
    for i in range(len(selected_clusters), rows * cols):
        row = i // cols
        col = i % cols
        if row < len(axes) and col < len(axes[row]):
            axes[row][col].axis('off')

    plt.suptitle(f'Representative Images from {len(selected_clusters)} Selected Clusters',
                 fontsize=18, fontweight='bold', y=0.95)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Focused thumbnail grid saved to: {save_path}")

    plt.show()


def visualize_cluster_sizes(cluster_sizes, save_path=None, figsize=(12, 8)):
    """可视化聚类大小分布"""
    plt.figure(figsize=figsize)

    clusters = list(cluster_sizes.keys())
    sizes = list(cluster_sizes.values())

    bars = plt.bar(clusters, sizes, alpha=0.7, color='skyblue', edgecolor='navy')

    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height + 0.1,
                 f'{int(height)}', ha='center', va='bottom', fontsize=8)

    plt.xlabel('Cluster ID')
    plt.ylabel('Number of Locations')
    plt.title('Distribution of Locations Across Clusters')
    plt.grid(axis='y', alpha=0.3)

    mean_size = np.mean(sizes)
    plt.axhline(y=mean_size, color='red', linestyle='--', alpha=0.7,
                label=f'Mean: {mean_size:.1f}')
    plt.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Cluster size distribution saved to: {save_path}")

    plt.show()


def plot_silhouette_analysis(features_matrix, cluster_labels, n_clusters, save_path=None):
    """绘制轮廓分析图"""
    silhouette_avg = silhouette_score(features_matrix, cluster_labels)
    sample_silhouette_values = silhouette_samples(features_matrix, cluster_labels)

    fig, ax = plt.subplots(figsize=(10, 6))

    y_lower = 10
    colors = plt.cm.nipy_spectral(np.linspace(0, 1, n_clusters))

    for i in range(n_clusters):
        cluster_silhouette_values = sample_silhouette_values[cluster_labels == i]
        cluster_silhouette_values.sort()

        size_cluster_i = cluster_silhouette_values.shape[0]
        y_upper = y_lower + size_cluster_i

        color = colors[i]
        ax.fill_betweenx(np.arange(y_lower, y_upper),
                         0, cluster_silhouette_values,
                         facecolor=color, edgecolor=color, alpha=0.7)

        ax.text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
        y_lower = y_upper + 10

    ax.set_xlabel('Silhouette coefficient values')
    ax.set_ylabel('Cluster label')
    ax.set_title(f'Silhouette Analysis (avg score: {silhouette_avg:.3f})')

    ax.axvline(x=silhouette_avg, color="red", linestyle="--",
               label=f'Average Score: {silhouette_avg:.3f}')
    ax.legend()

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Silhouette analysis saved to: {save_path}")

    plt.show()

    return silhouette_avg


def plot_cluster_heatmap(features_matrix, cluster_labels, location_names,
                         n_features_to_show=50, save_path=None):
    """绘制聚类中心特征热力图"""
    n_clusters = len(np.unique(cluster_labels))

    cluster_centers = []
    cluster_names = []

    for cluster_id in range(n_clusters):
        mask = cluster_labels == cluster_id
        cluster_center = np.mean(features_matrix[mask], axis=0)
        cluster_centers.append(cluster_center)
        cluster_names.append(f'Cluster {cluster_id}')

    cluster_centers = np.array(cluster_centers)

    feature_variances = np.var(cluster_centers, axis=0)
    top_features = np.argsort(feature_variances)[-n_features_to_show:]

    plt.figure(figsize=(12, max(6, n_clusters * 0.5)))

    heatmap_data = cluster_centers[:, top_features]

    sns.heatmap(heatmap_data,
                yticklabels=cluster_names,
                xticklabels=[f'Feature {i}' for i in top_features],
                cmap='RdYlBu_r',
                center=0,
                annot=False,
                fmt='.2f')

    plt.title(f'Cluster Centers Heatmap (Top {n_features_to_show} Most Discriminative Features)')
    plt.xlabel('Feature Dimensions')
    plt.ylabel('Clusters')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Cluster heatmap saved to: {save_path}")

    plt.show()


def create_cluster_summary(cluster_labels, location_names, cluster_sizes):
    """创建聚类摘要表格"""
    cluster_to_locations = {}
    for i, (location, cluster_id) in enumerate(zip(location_names, cluster_labels)):
        if cluster_id not in cluster_to_locations:
            cluster_to_locations[cluster_id] = []
        cluster_to_locations[cluster_id].append(location)

    summary_data = []
    for cluster_id in sorted(cluster_to_locations.keys()):
        locations = cluster_to_locations[cluster_id]
        summary_data.append({
            'Cluster_ID': cluster_id,
            'Size': len(locations),
            'Locations': ', '.join(locations[:5]) + ('...' if len(locations) > 5 else ''),
            'Sample_Locations': locations[:3]
        })

    summary_df = pd.DataFrame(summary_data)
    return summary_df


def create_individual_cluster_grids(cluster_labels, location_names, location_representatives,
                                    location_features_dict, cluster_sizes,
                                    n_clusters_to_show=8, max_images_per_cluster=12,
                                    save_dir=None):
    """为每个选中的聚类创建单独的详细缩略图网格"""

    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    # 选择代表性聚类
    selected_clusters, _ = select_representative_clusters(
        cluster_labels, location_names, cluster_sizes,
        n_clusters_to_show, 'balanced'
    )

    # 按聚类分组地点
    cluster_to_locations = {}
    for location_name, cluster_id in zip(location_names, cluster_labels):
        if cluster_id in selected_clusters:
            if cluster_id not in cluster_to_locations:
                cluster_to_locations[cluster_id] = []
            cluster_to_locations[cluster_id].append(location_name)

    print(f"Creating individual grids for {len(selected_clusters)} clusters...")

    for cluster_id in sorted(selected_clusters):
        locations = cluster_to_locations[cluster_id]
        display_locations = locations[:max_images_per_cluster]

        if not display_locations:
            continue

        # 计算网格大小
        n_images = len(display_locations)
        cols = min(4, n_images)
        rows = (n_images + cols - 1) // cols

        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.5))

        # 确保axes是2D数组
        if rows == 1 and cols == 1:
            axes = [[axes]]
        elif rows == 1:
            axes = [axes]
        elif cols == 1:
            axes = [[ax] for ax in axes]

        images_displayed = 0

        for i, location_name in enumerate(display_locations):
            row = i // cols
            col = i % cols

            if row >= len(axes) or col >= len(axes[row]):
                continue

            ax = axes[row][col]

            image_path = get_representative_image_for_location(
                location_name, location_representatives, location_features_dict
            )

            if image_path and os.path.exists(image_path):
                try:
                    image_array = load_and_resize_image(image_path, (150, 150))
                    ax.imshow(image_array)
                    ax.set_title(location_name, fontsize=10, pad=5)
                    ax.axis('off')
                    images_displayed += 1

                except Exception as e:
                    print(f"Error loading image for {location_name}: {e}")
                    ax.text(0.5, 0.5, f'{location_name}\n(Image Error)',
                            ha='center', va='center', transform=ax.transAxes)
                    ax.axis('off')
            else:
                ax.text(0.5, 0.5, f'{location_name}\n(No Image)',
                        ha='center', va='center', transform=ax.transAxes)
                ax.axis('off')

        # 隐藏多余的子图
        for i in range(len(display_locations), rows * cols):
            row = i // cols
            col = i % cols
            if row < len(axes) and col < len(axes[row]):
                axes[row][col].axis('off')

        plt.suptitle(f'Cluster {cluster_id} - {len(locations)} Total Locations\n'
                     f'(Showing {images_displayed} representative images)',
                     fontsize=14, fontweight='bold')
        plt.tight_layout()

        if save_dir:
            save_path = save_dir / f'cluster_{cluster_id}_detailed.png'
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"Individual cluster grid saved: {save_path}")

        plt.show()


def find_optimal_clusters(features_matrix, max_k=20, method='silhouette'):
    """寻找最优聚类数量"""
    print("Finding optimal number of clusters...")

    if method == 'silhouette':
        scores = []
        k_range = range(2, min(max_k + 1, len(features_matrix)))

        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(features_matrix)
            score = silhouette_score(features_matrix, labels)
            scores.append(score)
            print(f"  k={k}: silhouette score = {score:.3f}")

        optimal_k = k_range[np.argmax(scores)]
        print(f"Optimal k: {optimal_k} (silhouette score: {max(scores):.3f})")

        # 绘制轮廓分数曲线
        plt.figure(figsize=(10, 6))
        plt.plot(k_range, scores, 'bo-')
        plt.xlabel('Number of Clusters (k)')
        plt.ylabel('Silhouette Score')
        plt.title('Silhouette Score vs Number of Clusters')
        plt.grid(True, alpha=0.3)
        plt.axvline(x=optimal_k, color='red', linestyle='--',
                    label=f'Optimal k = {optimal_k}')
        plt.legend()
        plt.tight_layout()
        plt.show()

        return optimal_k, scores

    return None, None


def cluster_locations_with_comprehensive_visualization(input_path="step2_representatives.pkl",
                                                       features_path="step1_features.pkl",
                                                       output_path="step3_clustering.pkl",
                                                       n_clusters=50,
                                                       n_clusters_to_show=20,
                                                       max_images_per_cluster=15,
                                                       visualize=True,
                                                       vis_output_dir="cluster_visualizations_dbscan"):
    """
        input_path: 步骤2保存的代表特征文件
        features_path: 步骤1保存的特征文件
        output_path: 保存聚类结果的文件
        n_clusters: 聚类数量
        n_clusters_to_show: 显示的聚类数量
        max_images_per_cluster: 每个聚类显示的最大图像数量
        visualize: 是否生成可视化
        vis_output_dir: 可视化文件保存目录
    """
    # 确保路径正确
    input_path = ensure_file_path(input_path, "step2_representatives_dbscan.pkl")
    features_path = ensure_file_path(features_path, "step1_features.pkl")
    output_path = ensure_file_path(output_path, "step3_clustering_dbscan.pkl")

    if visualize:
        vis_output_dir = Path(vis_output_dir)
        vis_output_dir.mkdir(parents=True, exist_ok=True)

    # 加载步骤2的结果
    try:
        with open(input_path, 'rb') as f:
            result = pickle.load(f)
        location_rep_features = result['location_rep_features']
        location_representatives = result['location_representatives']
    except FileNotFoundError:
        print(f"Input file not found: {input_path}")
        return None, None, None
    except Exception as e:
        print(f"Error loading input file: {e}")
        return None, None, None

    # 加载步骤1的结果
    try:
        with open(features_path, 'rb') as f:
            location_features_dict = pickle.load(f)
    except FileNotFoundError:
        print(f"Features file not found: {features_path}")
        location_features_dict = {}
    except Exception as e:
        print(f"Error loading features file: {e}")
        location_features_dict = {}

    # 准备特征矩阵
    location_names = list(location_rep_features.keys())
    features_matrix = np.array([location_rep_features[name] for name in location_names])

    print(f"Clustering {len(location_names)} locations...")
    print(f"Feature dimension: {features_matrix.shape[1]}")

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
        cluster_id = int(cluster_id)
        cluster_sizes[cluster_id] = cluster_sizes.get(cluster_id, 0) + 1

    print("\nCluster sizes:")
    for cluster_id, size in sorted(cluster_sizes.items()):
        print(f"  Cluster {cluster_id}: {size} locations")

    # 可视化
    if visualize:
        print(f"\nGenerating comprehensive visualizations...")

        # 1. 普通t-SNE散点图
        try:
            visualize_clusters_2d(features_matrix, cluster_labels, location_names,
                                  method='tsne',
                                  save_path=vis_output_dir / 'clustering_tsne_points.png')
        except Exception as e:
            print(f"Error creating t-SNE point visualization: {e}")

        # 2. 普通PCA散点图
        try:
            visualize_clusters_2d(features_matrix, cluster_labels, location_names,
                                  method='pca',
                                  save_path=vis_output_dir / 'clustering_pca_points.png')
        except Exception as e:
            print(f"Error creating PCA point visualization: {e}")

        # 3. 选择性t-SNE可视化（带缩略图，更多图像）
        try:
            visualize_selected_clusters_with_thumbnails(
                features_matrix, cluster_labels, location_names,
                location_representatives, location_features_dict,
                n_clusters_to_show=n_clusters_to_show,
                selection_method='balanced',
                method='tsne',
                save_path=vis_output_dir / 'selective_clustering_tsne_thumbnails.png',
                thumbnail_size=(50, 50), zoom=0.7,
                max_images_per_cluster=max_images_per_cluster
            )
        except Exception as e:
            print(f"Error creating selective t-SNE thumbnail visualization: {e}")

        # 4. 选择性PCA可视化（带缩略图）
        # try:
        #     visualize_selected_clusters_with_thumbnails(
        #         features_matrix, cluster_labels, location_names,
        #         location_representatives, location_features_dict,
        #         n_clusters_to_show=n_clusters_to_show,
        #         selection_method='balanced',
        #         method='pca',
        #         save_path=vis_output_dir / 'selective_clustering_pca_thumbnails.png',
        #         thumbnail_size=(30, 30), zoom=0.7,
        #         max_images_per_cluster=max_images_per_cluster
        #     )
        # except Exception as e:
        #     print(f"Error creating selective PCA thumbnail visualization: {e}")

        # 5. 聚焦的缩略图网格（更多图像）
        try:
            create_focused_thumbnail_grid(
                cluster_labels, location_names, location_representatives,
                location_features_dict,
                n_clusters_to_show=min(8, n_clusters_to_show),
                max_images_per_cluster=9,  # 每个聚类显示9张图像
                save_path=vis_output_dir / 'focused_thumbnail_grid.png'
            )
        except Exception as e:
            print(f"Error creating focused thumbnail grid: {e}")

        # 6. 聚类大小分布
        try:
            visualize_cluster_sizes(cluster_sizes,
                                    save_path=vis_output_dir / 'cluster_sizes.png')
        except Exception as e:
            print(f"Error creating cluster size visualization: {e}")

        # 7. 轮廓分析
        try:
            plot_silhouette_analysis(features_matrix, cluster_labels, n_clusters,
                                     save_path=vis_output_dir / 'silhouette_analysis.png')
        except Exception as e:
            print(f"Error creating silhouette analysis: {e}")

        # 8. 聚类中心热力图
        try:
            plot_cluster_heatmap(features_matrix, cluster_labels, location_names,
                                 save_path=vis_output_dir / 'cluster_heatmap.png')
        except Exception as e:
            print(f"Error creating cluster heatmap: {e}")

        # 9. 创建并保存聚类摘要表格
        try:
            summary_df = create_cluster_summary(cluster_labels, location_names, cluster_sizes)
            summary_df.to_csv(vis_output_dir / 'cluster_summary.csv', index=False)
            print(f"Cluster summary saved to: {vis_output_dir / 'cluster_summary.csv'}")

            # 显示摘要表格的前几行
            print("\nCluster Summary (first 10 clusters):")
            print(summary_df.head(10).to_string(index=False))

        except Exception as e:
            print(f"Error creating cluster summary: {e}")

        # 10. 创建详细的缩略图展示（每个选中聚类单独一个图）
        try:
            create_individual_cluster_grids(
                cluster_labels, location_names, location_representatives,
                location_features_dict, cluster_sizes,
                n_clusters_to_show=n_clusters_to_show,
                max_images_per_cluster=12,  # 每个聚类最多12张图
                save_dir=vis_output_dir / 'individual_clusters'
            )
        except Exception as e:
            print(f"Error creating individual cluster grids: {e}")

        # 保存结果
        result = {
            'cluster_labels': [int(x) for x in cluster_labels],
            'location_to_cluster': location_to_cluster,
            'cluster_centers': kmeans.cluster_centers_.astype(float).tolist(),
            'location_names': location_names,
            'n_clusters': int(n_clusters),
            'silhouette_score': float(silhouette_avg),
            'cluster_sizes': cluster_sizes
        }

        try:
            with open(output_path, 'wb') as f:
                pickle.dump(result, f)
            print(f"\nStep 3 complete! Clustering results saved to {output_path}")
            if visualize:
                print(f"Visualizations saved to: {vis_output_dir}")
        except Exception as e:
            print(f"Error saving to {output_path}: {e}")
            fallback_path = "step3_clustering.pkl"
            with open(fallback_path, 'wb') as f:
                pickle.dump(result, f)
            print(f"Clustering results saved to fallback path: {fallback_path}")

        return cluster_labels, location_to_cluster, kmeans.cluster_centers_


# 独立运行示例
if __name__ == "__main__":
    # 设置随机种子以保证结果可重现
    random.seed(42)
    np.random.seed(42)

    input_path = r"G:\Model\FedGEO\dino_features\train\drone\step2_representatives_dbscan.pkl"
    output_path = r"G:\Model\FedGEO\dino_features\train\drone\step3_clustering_dbscan.pkl"
    features1 = r"G:\Model\FedGEO\dino_features\train\drone\step1_clustering.pkl"
    """主函数，运行完整的聚类和可视化流程"""
    cluster_labels, location_to_cluster, cluster_centers = cluster_locations_with_comprehensive_visualization(
        input_path=input_path,
        features_path=features1,
        output_path=output_path,
        n_clusters=50,
        n_clusters_to_show=20,  # 显示10个代表性聚类
        max_images_per_cluster=15,  # 每个聚类在散点图中显示8张缩略图
        visualize=True,
        vis_output_dir="cluster_visualizations_dbscan"
    )

    print("\n" + "=" * 50)
    print("CLUSTERING VISUALIZATION COMPLETE!")
    print("=" * 50)
    print("\nGenerated visualizations:")
    print("1. clustering_tsne_points.png - t-SNE散点图")
    print("2. clustering_pca_points.png - PCA散点图")
    print("3. selective_clustering_tsne_thumbnails.png - t-SNE缩略图版本")
    print("4. selective_clustering_pca_thumbnails.png - PCA缩略图版本")
    print("5. focused_thumbnail_grid.png - 聚焦缩略图网格")
    print("6. cluster_sizes.png - 聚类大小分布")
    print("7. silhouette_analysis.png - 轮廓分析")
    print("8. cluster_heatmap.png - 聚类中心热力图")
    print("9. cluster_summary.csv - 聚类摘要表格")
    print("10. individual_clusters/ - 每个聚类的详细图片网格")
