import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from scipy.io import loadmat


class CWRUDataset(Dataset):
    """CWRU轴承故障数据集。"""

    def __init__(self, data, labels):
        self.data = torch.FloatTensor(data).unsqueeze(1)  # (N, 1, 2048)
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def load_cwru_data(data_dir, sample_length=1024, overlap=0.5,
                   train_signal_ratio=0.7, num_samples_per_class=None,
                   file_keys=None):
    """
    加载CWRU轴承数据集。
    10类: Normal, IR007, IR014, IR021, OR007, OR014, OR021, Ball007, Ball014, Ball021

    核心设计：对每个 .mat 文件的信号按绝对时间位置分离 train/test 区域，
    确保 train 和 test 窗口零数据点重叠。

    参数:
        data_dir: .mat 文件目录
        sample_length: 每个样本的采样点数 (默认 1024)
        overlap: 训练窗口的重叠比例 (默认 0.5, 即步长 = sample_length * 0.5)
        train_signal_ratio: 训练区域占信号的比例 (默认 0.7)
        num_samples_per_class: 每类目标采样数 (None 表示取全部可用窗口)
        file_keys: 可选, 类索引→(文件名, 信号键) 的映射字典。
                   默认为 None, 使用 1HP 工况的文件映射。

    返回:
        all_data:  [N, sample_length] float32, 已逐样本 Z-score 标准化
        all_labels: [N] int64
        all_splits: [N] str, 'train' 或 'test'
    """
    train_stride = max(1, int(sample_length * (1.0 - overlap)))
    test_stride = sample_length  # 测试窗口完全无重叠

    if file_keys is None:
        file_keys = {
            0: ('98',  'X098_DE_time'),
            1: ('106', 'X106_DE_time'),
            2: ('170', 'X170_DE_time'),
            3: ('210', 'X210_DE_time'),
            4: ('131', 'X131_DE_time'),
            5: ('198', 'X198_DE_time'),
            6: ('235', 'X235_DE_time'),
            7: ('119', 'X119_DE_time'),
            8: ('186', 'X186_DE_time'),
            9: ('223', 'X223_DE_time'),
        }

    all_data = []
    all_labels = []
    all_splits = []

    for class_idx, (filename, signal_key) in file_keys.items():
        filepath = os.path.join(data_dir, f'{filename}.mat')
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Cannot find file for class {class_idx}: {filepath}")

        mat_data = loadmat(filepath)
        if signal_key not in mat_data:
            raise KeyError(f"Key '{signal_key}' not found in {filepath}. Available: "
                           f"{[k for k in mat_data.keys() if not k.startswith('__')]}")
        signal = mat_data[signal_key].flatten()
        if len(signal) < sample_length:
            raise ValueError(f"Signal for class {class_idx} is too short: "
                             f"{len(signal)} < {sample_length}")

        total_len = len(signal)
        train_end = int(total_len * train_signal_ratio)

        # -------- 训练窗口：从前 70% 信号中重叠采样 --------
        train_signal = signal[:train_end]
        train_available = max(0, (len(train_signal) - sample_length) // train_stride + 1)
        if num_samples_per_class is not None and train_available > num_samples_per_class:
            train_available = num_samples_per_class

        for i in range(train_available):
            start = i * train_stride
            sample = train_signal[start:start + sample_length]
            all_data.append(sample)
            all_labels.append(class_idx)
            all_splits.append('train')

        # -------- 测试窗口：从后 30% 信号中无重叠采样 --------
        test_signal = signal[train_end:]
        test_available = max(0, (len(test_signal) - sample_length) // test_stride + 1)
        # 测试集无需目标数量限制，有多少取多少

        for i in range(test_available):
            start = i * test_stride
            sample = test_signal[start:start + sample_length]
            all_data.append(sample)
            all_labels.append(class_idx)
            all_splits.append('test')

        print(f"  类别{class_idx} ({filename}.mat): train={train_available}, test={test_available}, "
              f"信号长={total_len}点, train区域={train_end}点, test区域={total_len-train_end}点")

    all_data = np.array(all_data, dtype=np.float32)
    all_labels = np.array(all_labels, dtype=np.int64)
    all_splits = np.array(all_splits)  # 'train' 或 'test'

    # 逐样本 Z-score 标准化
    for i in range(len(all_data)):
        mean = all_data[i].mean()
        std = all_data[i].std() + 1e-8
        all_data[i] = (all_data[i] - mean) / std

    print(f"总样本: {len(all_data)} (train={int(np.sum(all_splits == 'train'))}, "
          f"test={int(np.sum(all_splits == 'test'))}), "
          f"标签分布: {dict(zip(*np.unique(all_labels, return_counts=True)))}")
    return all_data, all_labels, all_splits


def create_non_iid_partition(labels, splits, num_clients=3, task='D', num_classes=10):
    """
    创建non-IID数据划分，遵循论文4级标签分布偏移。

    对 train 和 test 样本分别按 Task 规则分配，
    确保 test 窗口与 train 窗口来自信号的不同区域（零重叠）。

    参数:
        labels: 全局样本标签数组
        splits: 每个样本的 split 标记 ('train' 或 'test')
        num_clients: 客户端数量
        task: 数据划分任务 ('A' / 'B' / 'C' / 'D')
        num_classes: 总类别数

    返回:
        client_train_indices: 各客户端训练样本索引列表
        client_test_indices:  各客户端测试样本索引列表
    """
    train_mask = (splits == 'train')
    test_mask = (splits == 'test')

    train_class_indices = {c: np.where((labels == c) & train_mask)[0] for c in range(num_classes)}
    test_class_indices = {c: np.where((labels == c) & test_mask)[0] for c in range(num_classes)}

    def _allocate(class_indices, task, num_clients, num_classes):
        """将 class_indices 按 task 规则分配到各客户端。"""
        if task == 'A':
            client_idx = [[] for _ in range(num_clients)]
            for c in range(num_classes):
                indices = class_indices[c].copy()
                np.random.shuffle(indices)
                splits_arr = np.array_split(indices, num_clients)
                for k in range(num_clients):
                    client_idx[k].extend(splits_arr[k].tolist())

        elif task == 'B':
            shared_classes = list(range(8))
            unique_classes = [8, 9, 7]
            client_idx = [[] for _ in range(num_clients)]
            for c in shared_classes:
                indices = class_indices[c].copy()
                np.random.shuffle(indices)
                splits_arr = np.array_split(indices, num_clients)
                for k in range(num_clients):
                    client_idx[k].extend(splits_arr[k].tolist())
            for k in range(min(2, num_clients)):
                c = unique_classes[k]
                indices = class_indices[c].copy()
                client_idx[k].extend(indices.tolist())
            if num_clients > 2:
                for c in [8, 9]:
                    indices = class_indices[c].copy()
                    np.random.shuffle(indices)
                    split = indices[:len(indices) // 3]
                    client_idx[2].extend(split.tolist())

        elif task == 'C':
            class_map = {
                0: [0, 1, 2, 3, 4, 5, 6],
                1: [0, 1, 2, 7, 8, 9, 3],
                2: [0, 1, 2, 4, 5, 6, 7, 8, 9],
            }
            client_idx = [[] for _ in range(num_clients)]
            for k in range(num_clients):
                for c in class_map[k]:
                    indices = class_indices[c].copy()
                    np.random.shuffle(indices)
                    num_sharing = sum(1 for kk in range(num_clients) if c in class_map[kk])
                    split_size = len(indices) // num_sharing
                    sharing_idx = [kk for kk in range(num_clients) if c in class_map[kk]].index(k)
                    start = sharing_idx * split_size
                    end = start + split_size if sharing_idx < num_sharing - 1 else len(indices)
                    client_idx[k].extend(indices[start:end].tolist())

        elif task == 'D':
            class_map = {
                0: [0, 1, 2, 3],
                1: [0, 4, 5, 6],
                2: [0, 7, 8, 9],
            }
            client_idx = [[] for _ in range(num_clients)]

            # 类别0: 先 shuffle 一次，再用 array_split 互斥切分
            class0_indices = class_indices[0].copy()
            np.random.shuffle(class0_indices)
            class0_splits = np.array_split(class0_indices, num_clients)

            for k in range(num_clients):
                for c in class_map[k]:
                    if c == 0:
                        client_idx[k].extend(class0_splits[k].tolist())
                    else:  # 故障类独占
                        indices = class_indices[c].copy()
                        client_idx[k].extend(indices.tolist())

        elif task == 'E':
            # 9 个客户端，各独占 1 类故障 + 共享 Normal
            assert num_clients == 9, f"Task E 需要 9 个客户端，当前传入 {num_clients}"
            class_map = {k: [0, k + 1] for k in range(9)}
            client_idx = [[] for _ in range(num_clients)]

            # Normal 类：shuffle 后 array_split 均分 9 份
            class0_indices = class_indices[0].copy()
            np.random.shuffle(class0_indices)
            class0_splits = np.array_split(class0_indices, num_clients)

            for k in range(num_clients):
                for c in class_map[k]:
                    if c == 0:
                        client_idx[k].extend(class0_splits[k].tolist())
                    else:  # 故障类独占——某类故障全部样本归一个客户端
                        indices = class_indices[c].copy()
                        client_idx[k].extend(indices.tolist())
        else:
            raise ValueError(f"Unknown task: {task}")

        for k in range(num_clients):
            np.random.shuffle(client_idx[k])

        return client_idx

    # 对训练和测试分别执行相同的分配规则
    client_train_indices = _allocate(train_class_indices, task, num_clients, num_classes)
    client_test_indices = _allocate(test_class_indices, task, num_clients, num_classes)

    return client_train_indices, client_test_indices


def get_client_dataloaders(data, labels, client_train_indices, client_test_indices,
                           batch_size=64, val_ratio=0.15):
    """
    为每个客户端创建 train/val/test 数据加载器。

    train/test 索引在源头（load_cwru_data）已按信号时间区域分离，
    保证 train 与 test 窗口零数据点重叠。

    参数:
        data: 全局数据数组
        labels: 全局标签数组
        client_train_indices: 各客户端的训练样本索引
        client_test_indices: 各客户端的测试样本索引
        batch_size: 批大小
        val_ratio: 验证集占训练集的比例 (默认 0.15)
    """
    client_loaders = []
    rng = np.random.default_rng(42)

    for k in range(len(client_train_indices)):
        # 训练集：shuffle 后划出一部分做验证
        train_all = np.array(client_train_indices[k])
        rng.shuffle(train_all)
        n_val = max(1, int(len(train_all) * val_ratio))
        val_idx = train_all[:n_val]
        train_idx = train_all[n_val:]

        # 测试集：直接使用（已在 load_cwru_data 中从信号后 30% 区域生成）
        test_idx = np.array(client_test_indices[k])
        rng.shuffle(test_idx)

        train_dataset = CWRUDataset(data[train_idx], labels[train_idx])
        val_dataset = CWRUDataset(data[val_idx], labels[val_idx])
        test_dataset = CWRUDataset(data[test_idx], labels[test_idx])

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        # 用训练集类别作为 client 的本地类别
        train_only_labels = labels[train_idx]

        client_loaders.append({
            'train': train_loader,
            'val': val_loader,
            'test': test_loader,
            'classes': sorted(list(set(train_only_labels.tolist())))
        })

        print(f"Client {k}: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}, "
              f"classes={client_loaders[-1]['classes']}")

    return client_loaders


