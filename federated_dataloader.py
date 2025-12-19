import os
import cv2
import copy
from tqdm import tqdm
from pathlib import Path
from random import choice, shuffle
import random
from tkinter import image_names
from typing import Dict, List, Tuple, Optional, Callable
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from collections import defaultdict



class UniversityDatasetTrain(Dataset):
    def __init__(
        self,
        sample_pair_list: List[Tuple[str, str, bool]],
        transform_query=None,
        transform_reference=None,
        prob_flip=0.5,
        prob_rotate=0.5,
        color_jitter=False,
        shuffle_batch_size=64
        ):
        """
        修改：11.04
        Args:
            *csv_path: 包含pair对信息的CSV文件路径
            sample_pair_list: 样本对列表，每个元素为 (query_img_path, reference_img_path, is_positive)
                - query_img_path: 无人机图像路径
                - reference_img_path: 卫星图像路径
                - is_positive: True表示正样本对，False表示负样本对
            transform_query: 查询图像变换函数
            transform_reference: 参考图像变换函数
            prob_flip: 翻转概率
            prob_rotate: 旋转概率
            color_jitter: 颜色抖动
            shuffle_batch_size: shuffle后每个batch的大小
        """

        # Initialize parameters
        self.transform_query = transform_query
        self.transform_reference = transform_reference
        self.prob_flip = prob_flip
        self.prob_rotate = prob_rotate
        self.color_jitter = color_jitter
        self.shuffle_batch_size = shuffle_batch_size

        # 使用列表索引作为index（0, 1, 2, ...）
        # sample_pair_list格式: [(query_path, reference_path, is_positive), ...]
        
        # 建立映射：index -> (query_path, reference_path, is_positive)
        self.idx2pair = {}
        self.idx2query = {}
        self.idx2reference = {}
        self.idx2label = {}
        train_ids_list = []
        
        for idx, (query_path, reference_path, is_positive) in enumerate(sample_pair_list):
            self.idx2pair[idx] = (idx, reference_path, query_path, is_positive)
            train_ids_list.append(idx)
            self.idx2query[idx] = (idx, query_path)
            self.idx2reference[idx] = (idx, reference_path)
        
        self.train_ids = train_ids_list
        self.samples = copy.deepcopy(self.train_ids)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        # 从idx2pair字典中获取样本的索引、卫星图像路径和无人机图像路径,is_positive标记是否配对
        idx, reference_path, query_path, is_positive = self.idx2pair[self.samples[index]]
        
        # 读取无人机图像（query）
        query_img = cv2.imread(str(query_path))
        if query_img is None:
            raise ValueError(f"无法读取图像: {query_path}")
        query_img = cv2.cvtColor(query_img, cv2.COLOR_BGR2RGB)
        
        # 读取卫星图像（reference）
        reference_img = cv2.imread(str(reference_path))
        if reference_img is None:
            raise ValueError(f"无法读取图像: {reference_path}")
        reference_img = cv2.cvtColor(reference_img, cv2.COLOR_BGR2RGB)
        
        # 同步翻转（在numpy数组上操作）
        if np.random.random() < self.prob_flip:
            query_img = cv2.flip(query_img, 1)
            reference_img = cv2.flip(reference_img, 1)
        
        # 转换为PIL Image（torchvision transform需要PIL格式）
        query_img = Image.fromarray(query_img)
        reference_img = Image.fromarray(reference_img)
        
        # 应用transform（PIL → Tensor）
        if self.transform_query is not None:
            query_img = self.transform_query(query_img)
        
        if self.transform_reference is not None:
            reference_img = self.transform_reference(reference_img)
        
        # 同步旋转（在tensor上操作，需要在transform之后）
        if np.random.random() < self.prob_rotate:
            angle = choice([1, 2, 3])
            query_img = torch.rot90(query_img, k=angle, dims=(1, 2))
            reference_img = torch.rot90(reference_img, k=angle, dims=(1, 2))
        
        # 将is_positive转换为tensor
        label = torch.tensor(1 if is_positive else 0, dtype=torch.long)
        
        return query_img, reference_img, label

    def shuffle(self):

        positive_list = []
        negative_list = []

        for idx in self.train_ids:
            _,_,_, is_positive = self.idx2pair[idx]
            if is_positive:
                positive_list.append(idx)
            else:
                negative_list.append(idx)

        random.shuffle(positive_list)
        random.shuffle(negative_list)
        batch_size = self.shuffle_batch_size
        pos_per_batch = batch_size // 2
        neg_per_batch = batch_size // 2

        num_batches = min(
            len(positive_list) // pos_per_batch,
            len(negative_list) // neg_per_batch
        )

        shuffled_list = []
        for i in range(num_batches):
            batch_pos = positive_list[i * pos_per_batch:(i+1) * pos_per_batch]
            batch_neg = negative_list[i * neg_per_batch:(i+1) * neg_per_batch]
            batch = batch_pos + batch_neg
            random.shuffle(batch)
            shuffled_list.extend(batch)
        
        self.samples = shuffled_list

        if len(shuffled_list) > 0:
            first_batch = shuffled_list[:batch_size]
            pos_count = sum(1 for idx in first_batch if self.idx2pair[idx][3])
            neg_count = batch_size - pos_count
            print(f"Shuffle 后第一个 batch - 正样本: {pos_count}, 负样本: {neg_count}")


class UniversityDatasetEval(Dataset):
    def __init__(
        self,
        data_dir: str,
        img_type: str = "query_drone",
        transforms=None,
        sample_ratio: int = 1 # sample参数，控制测试集数量
        ):
        """
        Args:
            data_dir: 测试数据根目录，如 "G:/Dataset/University-Release/test"
            img_type: 图像类型，可选: "query_drone", "query_satellite", "gallery_drone", "gallery_satellite"
            transforms: 
        """
        super().__init__()
        
        self.data_dir = Path(data_dir)
        self.img_type = img_type
        self.transforms = transforms
        
        # 构建完整路径：data_dir / img_type
        self.img_folder = self.data_dir / img_type
        
        if not self.img_folder.exists():
            raise FileNotFoundError(f"测试数据目录不存在: {self.img_folder}")
        
        # 收集所有图像路径和对应的地点ID
        self.images = []
        self.sample_ids = []
        
        # 遍历所有地点文件夹
        for location_dir in sorted(self.img_folder.iterdir()):
            if not location_dir.is_dir():
                continue

            location_id = location_dir.name  # 地点ID，如 "0000", "0001"
            
            # 收集该地点下的所有图像文件
            image_files = []
            for ext in ['.jpg', '.jpeg', '.png']:
                image_files.extend(list(location_dir.glob(f'*{ext}')))
                image_files.extend(list(location_dir.glob(f'*{ext.upper()}')))

            if not image_files:
                continue

            for img_path in sorted(image_files):
                self.images.append(str(img_path))
                self.sample_ids.append(location_id)
        
        if sample_ratio > 1:
            sampled_indices = list(range(0, len(self.images), sample_ratio))
            self.images = [self.images[i] for i in sampled_indices]
            self.sample_ids = [self.sample_ids[i] for i in sampled_indices]
        
        print(f"✓ 加载 {img_type}: {len(self.images)} 张图像, {len(set(self.sample_ids))} 个地点")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, index: int):
        img_path = self.images[index]
        sample_id = self.sample_ids[index]
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"无法读取图像: {img_path}")
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)
        if self.transforms is not None:
            img = self.transforms(img)

        label = int(sample_id)
        return img, label
    
    def get_sample_ids(self):
        return set(self.sample_ids)
    


class FederatedDataLoader:
    """联邦学习数据加载器主类"""
    
    def __init__(
        self,
        clustered_data_dir: str = "output/clustered_locations",
        train_split: float = 0.8,
        image_size: Tuple[int, int] = (518, 518),
        batch_size: int = 16,
        batches_per_epoch: int = 10,
        num_workers: int = 4,
        color_jitter: bool = False,
        seed: int = 42
    ):
        """
        Args:
            clustered_data_dir: 聚类数据目录路径
            train_split: 训练集比例（0-1之间）
            image_size: 图像尺寸 (height, width)
            batch_size: 批次大小
            batches_per_epoch: 每个epoch生成的batch数量
            num_workers: DataLoader工作进程数
            color_jitter: 颜色抖动
            seed: 随机种子
        """
        self.clustered_data_dir = Path(clustered_data_dir)
        self.train_split = train_split
        self.image_size = image_size
        self.batch_size = batch_size
        self.batches_per_epoch = batches_per_epoch
        self.num_workers = num_workers
        self.color_jitter = color_jitter
        self.seed = seed
        # 参考data_utils.py中的Data类，建立datasets字典，key为client_id，value为Dataset对象
        self.datasets = defaultdict(list)
        for ds in sorted(self.clustered_data_dir.iterdir()):
            if ds.is_dir() and ds.name.startswith('cluster_'):
                idx = int(ds.name.split('_')[1])
                self.datasets[idx].append(ds)

        # 设置随机种子
        np.random.seed(seed)
        torch.manual_seed(seed)
    
    def classify(self, cluster_id: str, batch_size: int = 16, max_drone_num: int = 54) -> List[Tuple[str, str, bool]]:
        """
        为指定cluster生成正负样本对列表
        
        在生成dataloader时进行shuffle，生成batch数一半的正样本对和一半的负样本对：
        - 正样本：从同一地址目录随机取无人机图和卫星图
        - 负样本：从不同地址随机取一个无人机图像和卫星图像
        
        Args:
            cluster_id: cluster ID，格式如 "cluster_00"
            batch_size: batch大小，必须为偶数
            max_drone_num: 每个地址的无人机图最大编号，默认为54
            
        Returns:
            sample_pair_list: 样本对列表，每个元素为 (query_img_path, reference_img_path, is_positive)
                - query_img_path: 无人机图像路径
                - reference_img_path: 卫星图像路径
                - is_positive: True表示正样本对，False表示负样本对
        """
        if batch_size % 2 != 0:
            raise ValueError(f"batch_size必须是偶数，当前值: {batch_size}")

        # 获取cluster地址
        cluster_path = self.clustered_data_dir / cluster_id
        if not cluster_path.exists():
            raise FileNotFoundError(f"Cluster {cluster_id} not found at {cluster_path}")
        
        # 获取所有地址目录（过滤掉非目录项和CSV文件）
        address_list = []
        for item in cluster_path.iterdir():
            if item.is_dir() and not item.name.endswith('.csv'):
                # 检查该地址是否有drone和satellite子目录
                drone_dir = item / "drone"
                satellite_dir = item / "satellite"
                satellite_img = satellite_dir / f"satellite_{item.name}.jpg"
                
                if drone_dir.exists() and satellite_dir.exists() and satellite_img.exists():
                    address_list.append(item.name)
        
        if not address_list:
            raise ValueError(f"Cluster {cluster_id} 中没有找到有效的地址数据")
        
        if len(address_list) < 2:
            raise ValueError(f"Cluster {cluster_id} 中至少需要2个地址才能生成负样本，当前只有{len(address_list)}个")
        
        sample_pair_list = []
        num_positives = batch_size // 2
        num_negatives = batch_size // 2
        
        # 生成正样本对：从同一地址随机取无人机图和卫星图
        # 确保每个正样本使用不同的地址（如果地址数足够），否则允许重复
        if num_positives <= len(address_list):
            # 地址数足够，使用random.sample确保不重复
            positive_addresses = random.sample(address_list, num_positives)
        else:
            # 地址数不足，允许重复，但尽量分散
            positive_addresses = []
            for _ in range(num_positives):
                positive_addresses.append(random.choice(address_list))
        
        for address in positive_addresses:
            address_path = cluster_path / address
            
            # 随机生成无人机图编号（1到max_drone_num）
            drone_num = random.randint(1, max_drone_num)
            
            # 尝试不同的文件扩展名 - 优化修改成适合当前文件夹形式
            drone_img = None
            for ext in ['.jpeg', '.jpg', '.png']:
                drone_path = address_path / "drone" / f"drone_{address}_{drone_num:02d}{ext}"
                if drone_path.exists():
                    drone_img = drone_path
                    break
            
            # 卫星图路径（固定格式）
            satellite_img = address_path / "satellite" / f"satellite_{address}.jpg"
            
            if drone_img and satellite_img.exists():
                sample_pair_list.append((str(drone_img), str(satellite_img), True))
        
        # 生成负样本对：从不同地址随机取无人机图和卫星图
        for _ in range(num_negatives):
            # 随机选择两个不同的地址
            selected_addresses = random.sample(address_list, 2)
            query_address = selected_addresses[0]
            reference_address = selected_addresses[1]
            
            query_address_path = cluster_path / query_address
            reference_address_path = cluster_path / reference_address
            
            # 从query_address随机生成无人机图编号
            drone_num = random.randint(1, max_drone_num)
            
            # 尝试不同的文件扩展名
            drone_img = None
            for ext in ['.jpeg', '.jpg', '.png']:
                drone_path = query_address_path / "drone" / f"drone_{query_address}_{drone_num:02d}{ext}"
                if drone_path.exists():
                    drone_img = drone_path
                    break
            
            # 从reference_address获取卫星图（固定格式）
            satellite_img = reference_address_path / "satellite" / f"satellite_{reference_address}.jpg"
            
            if drone_img and satellite_img.exists():
                sample_pair_list.append((str(drone_img), str(satellite_img), False))
        
        # 对列表进行shuffle
        random.shuffle(sample_pair_list)
        
        return sample_pair_list
        
    
    def transform(self):
        transform_train = [
            transforms.Resize(self.image_size, interpolation=3),
            transforms.Pad(10),
            transforms.RandomCrop(self.image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]
        
        transform_test = [
            transforms.Resize(self.image_size, interpolation=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]
        
        
        if self.color_jitter:
            transform_train = [
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0)
            ] + transform_train
        
        self.data_transforms = {
            'train': transforms.Compose(transform_train),
            'test': transforms.Compose(transform_test),
        }
        
        print(f"Transform initialized")
    
    
    def preprocess_one_train_client(
        self,
        client_id: int
        ):
        """ 
        功能：生成一个cluster对应的client的训练数据加载器
        参数：client_id: int 
        返回：train_loader: DataLoader对象
        作者：Lily
        版本：1.0
        说明：预处理训练数据
        修改时间：12.10
        修改内容：参考preprocess_one_train_dataset方法修改，结合cvcities代码调整，通过传入shuffle好的筛选图地址字典生成dataloader
        """

        # 使用实例变量作为默认值
        batch_size = self.batch_size
        batches_per_epoch = self.batches_per_epoch
        
        # 确保transform已初始化
        if not hasattr(self, 'data_transforms'):
            self.transform()
        
        transform_query = self.data_transforms['train']
        transform_reference = self.data_transforms['train']
        
        # 转换为cluster_id字符串格式
        cluster_id = f'cluster_{client_id:02d}'
        
        # 生成多个batch的样本对
        all_sample_pairs = []
        for _ in range(batches_per_epoch):
            batch_pairs = self.classify(cluster_id, batch_size=batch_size)
            all_sample_pairs.extend(batch_pairs)

        random.shuffle(all_sample_pairs)
        
        # 创建Dataset
        dataset = UniversityDatasetTrain(
            sample_pair_list=all_sample_pairs,
            transform_query=transform_query,
            transform_reference=transform_reference,
            prob_flip=0.5,
            prob_rotate=0.5,
            color_jitter=self.color_jitter,
            shuffle_batch_size=batch_size
        )
        
        # 创建DataLoader
        train_loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        return train_loader, dataset
    
    
    def preprocess_train(self):
        """
        功能：预处理训练模块
        参数：None
        返回：None
        作者：Lily
        版本：1.0
        说明：预处理训练数据
        修改时间：12.12
        修改内容：参考preprocess_train方法修改
        """

        self.train_loaders = {}
        self.train_dataset_sizes = {}
        self.train_class_sizes = {}
        self.client_list = []
        
        for cluster_dir in sorted(self.clustered_data_dir.iterdir()):
            # 直接从目录名提取client_id (cluster_00 -> 0, cluster_01 -> 1, ...)
            if not cluster_dir.is_dir() or not cluster_dir.name.startswith('cluster_'):
                continue
            
            client_id = int(cluster_dir.name.split('_')[1])
            self.client_list.append(client_id)

            train_loader, datasets = self.preprocess_one_train_client(client_id)

            self.train_loaders[client_id] = train_loader
            self.train_dataset_sizes[client_id] = len(datasets)
            # self.train_class_sizes[client_id] = len(datasets.classes)
        
        print('Train dataset sizes:', self.train_dataset_sizes)
        # print('Train class sizes:', self.train_class_sizes)
        


    def preprocess_test(self, test_data_dir: str = "G:/Dataset/University-Release/test"):
        """
        预处理测试数据，构建测试集DataLoader
        
        Args:
            test_data_dir: 测试数据根目录路径
        """
        # 确保transform已初始化
        if not hasattr(self, 'data_transforms'):
            self.transform()
        
        self.test_loaders = {}
        self.gallery_meta = {}
        self.query_meta = {}
        
        # 检查测试数据目录是否存在
        test_data_path = Path(test_data_dir)
        if not test_data_path.exists():
            print(f"警告: 测试数据目录不存在: {test_data_path}")
            print("跳过测试数据预处理")
            return
        
        # 创建query数据集（无人机图像）
        query_dataset = UniversityDatasetEval(
            data_dir=str(test_data_path),
            img_type="query_drone",
            transforms=self.data_transforms['test'],
            sample_ratio=10
        )

        # 创建gallery数据集（卫星图像）
        gallery_dataset = UniversityDatasetEval(
            data_dir=str(test_data_path),
            img_type="gallery_satellite",
            transforms=self.data_transforms['test']
        )
        
        # 创建DataLoader
        query_loader = DataLoader(
            query_dataset,
            batch_size=64, # 临时调整
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        gallery_loader = DataLoader(
            gallery_dataset,
            batch_size=64,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        # 存储DataLoader
        self.test_loaders = {
            'query': query_loader,
            'gallery': gallery_loader
        }
        
        # 提取元数据
        # Query元数据
        query_labels = query_dataset.sample_ids
        self.query_meta = {
            'sizes': len(query_dataset),
            'labels': [int(label) for label in query_labels],
            'unique_locations': len(set(query_labels))
        }
        
        # Gallery元数据
        gallery_labels = gallery_dataset.sample_ids
        self.gallery_meta = {
            'sizes': len(gallery_dataset),
            'labels': [int(label) for label in gallery_labels],
            'unique_locations': len(set(gallery_labels))
        }
        
        print(f"\n测试数据预处理完成:")
        print(f"  Query数据集: {self.query_meta['sizes']} 张图像, {self.query_meta['unique_locations']} 个地点")
        print(f"  Gallery数据集: {self.gallery_meta['sizes']} 张图像, {self.gallery_meta['unique_locations']} 个地点")
    
    def get_test_dataloader(self, mode: str = 'query'):
        if not hasattr(self, 'test_loaders') or not self.test_loaders:
            raise ValueError("测试数据尚未预处理，请先调用 preprocess_test()")
        
        if mode not in ['query', 'gallery']:
            raise ValueError(f"mode必须是'query'或'gallery'，当前值: {mode}")
        
        return self.test_loaders[mode]
    
    
    
    def preprocess(self):
        """预处理所有数据（训练和测试）"""
        self.transform()
        
        # 预处理所有clients的训练数据
        self.preprocess_train()
        
        # 预处理测试数据（可选，如果测试数据目录存在）
        self.preprocess_test()
        
        print("\n" + "="*80)
        print("✓ 联邦学习数据加载器初始化完成")
        print("="*80 + "\n")


if __name__ == "__main__":
    # 运行测试
    def test_federated_dataloader():
        """测试联邦学习数据加载器"""
        print("开始测试联邦学习数据加载器...\n")
        
        # 初始化数据加载器
        fed_loader = FederatedDataLoader(
            clustered_data_dir="output/clustered_locations",
            train_split=0.8,
            batch_size=4,
            num_workers=0  # Windows下建议设为0
        )
        
        # 预处理数据
        fed_loader.preprocess()
        
        # 预处理测试数据
        fed_loader.preprocess_test()
        
        print("\n" + "="*80)
        print("✓ 所有测试通过！")
        print("="*80)
    
    test_federated_dataloader()

