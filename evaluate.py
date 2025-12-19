import scipy.io
import torch
import numpy as np
import os
import argparse

parser = argparse.ArgumentParser(description='地理定位评估脚本')
parser.add_argument('--result_dir', default='.', type=str, help='结果文件目录')
parser.add_argument('--dataset', default='no_dataset', type=str, help='数据集名称')
args = parser.parse_args()

#######################################################################
# Evaluate - 地理定位评估（无人机图像匹配卫星图像）
def evaluate(qf, ql, gf, gl):
    """
    评估单个query图像的检索性能
    
    Args:
        qf: query特征向量 [feature_dim]
        ql: query地点ID (标量)
        gf: gallery特征矩阵 [N_gallery, feature_dim]
        gl: gallery地点ID列表 [N_gallery]
    
    Returns:
        ap: Average Precision
        cmc: Cumulative Matching Characteristics
    """
    # 计算相似度：query特征与所有gallery特征的余弦相似度
    query = qf.view(-1, 1)  # [feature_dim, 1]
    score = torch.mm(gf, query)  # [N_gallery, 1]
    score = score.squeeze(1).cpu()  # [N_gallery]
    score = score.numpy()
    
    # 按相似度从高到低排序
    index = np.argsort(score)  # from small to large
    index = index[::-1]  # from large to small (降序)
    
    # 找到匹配的地点ID（good_index）
    good_index = np.argwhere(gl == ql).flatten()  # 所有匹配该地点ID的gallery图像索引
    
    # 对于地理定位任务，不需要junk_index（没有无效样本）
    junk_index = np.array([])
    
    CMC_tmp = compute_mAP(index, good_index, junk_index)
    return CMC_tmp


def compute_mAP(index, good_index, junk_index):
    """
    计算Average Precision (mAP) 和 Cumulative Matching Characteristics (CMC)
    
    Args:
        index: 按相似度排序的gallery索引 [N_gallery]
        good_index: 匹配的gallery索引 [N_matches]
        junk_index: 无效的gallery索引（地理定位任务中通常为空）
    
    Returns:
        ap: Average Precision
        cmc: Cumulative Matching Characteristics
    """
    ap = 0.0
    cmc = torch.IntTensor(len(index)).zero_()
    
    if good_index.size == 0:  # 如果没有匹配项
        cmc[0] = -1
        return ap, cmc

    # 移除junk_index（如果有）
    if junk_index.size > 0:
        mask = np.in1d(index, junk_index, invert=True)
        index = index[mask]
    else:
        # 如果没有junk_index，直接使用原始index
        pass

    # 找到good_index在排序后的index中的位置
    ngood = len(good_index)
    mask = np.in1d(index, good_index)
    rows_good = np.argwhere(mask == True)
    rows_good = rows_good.flatten()
    
    if len(rows_good) == 0:
        cmc[0] = -1
        return ap, cmc
    
    # 计算CMC：从第一个匹配位置开始，后续位置都标记为1
    cmc[rows_good[0]:] = 1
    
    # 计算AP (Average Precision)
    for i in range(len(rows_good)):
        d_recall = 1.0 / ngood
        precision = (i + 1) * 1.0 / (rows_good[i] + 1)
        if rows_good[i] != 0:
            old_precision = i * 1.0 / rows_good[i]
        else:
            old_precision = 1.0
        ap = ap + d_recall * (old_precision + precision) / 2.0

    return ap, cmc

######################################################################
# 加载保存的结果文件
result_path = os.path.join(args.result_dir, 'pytorch_result.mat')
if not os.path.exists(result_path):
    print(f"错误: 结果文件不存在: {result_path}")
    exit(1)

result = scipy.io.loadmat(result_path)

# 提取特征和标签
query_feature = torch.FloatTensor(result['query_f'])
query_label = result['query_label'][0] if result['query_label'].ndim > 1 else result['query_label']
gallery_feature = torch.FloatTensor(result['gallery_f'])
gallery_label = result['gallery_label'][0] if result['gallery_label'].ndim > 1 else result['gallery_label']

# 确保标签是numpy数组
if isinstance(query_label, np.ndarray) and query_label.ndim > 1:
    query_label = query_label.flatten()
if isinstance(gallery_label, np.ndarray) and gallery_label.ndim > 1:
    gallery_label = gallery_label.flatten()

# 移动到GPU（如果可用）
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
query_feature = query_feature.to(device)
gallery_feature = gallery_feature.to(device)

print(f"Query特征形状: {query_feature.shape}")
print(f"Gallery特征形状: {gallery_feature.shape}")
print(f"Query标签数量: {len(query_label)}")
print(f"Gallery标签数量: {len(gallery_label)}")
print(f"使用设备: {device}")
print('-' * 60)

# 初始化CMC和AP
CMC = torch.IntTensor(len(gallery_label)).zero_()
ap = 0.0
valid_queries = 0

# 对每个query图像进行评估
for i in range(len(query_label)):
    ap_tmp, CMC_tmp = evaluate(
        query_feature[i], 
        query_label[i], 
        gallery_feature, 
        gallery_label
    )
    
    if CMC_tmp[0] == -1:  # 跳过没有匹配项的query
        continue
    
    CMC = CMC + CMC_tmp
    ap += ap_tmp
    valid_queries += 1

# 计算平均指标
if valid_queries > 0:
    CMC = CMC.float()
    CMC = CMC / valid_queries  # 平均CMC
    
    # 计算Rank@K指标
    rank1 = CMC[0].item() if len(CMC) > 0 else 0.0
    rank5 = CMC[4].item() if len(CMC) > 4 else 0.0
    rank10 = CMC[9].item() if len(CMC) > 9 else 0.0
    mean_ap = ap / valid_queries
    
    print(f"\n{'='*60}")
    print(f"数据集: {args.dataset}")
    print(f"有效Query数量: {valid_queries}/{len(query_label)}")
    print(f"{'='*60}")
    print(f"Rank@1:  {rank1*100:.2f}%")
    print(f"Rank@5:  {rank5*100:.2f}%")
    print(f"Rank@10: {rank10*100:.2f}%")
    print(f"mAP:     {mean_ap*100:.2f}%")
    print(f"{'='*60}\n")
else:
    print("错误: 没有有效的query进行评估")
