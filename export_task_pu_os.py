"""Export PU bearing open-set fault diagnosis data for Chapter 3 federated experiments.

Generates BALANCED partitions for 3 open-set tasks from Paderborn University bearing dataset.

Tasks:
    PU-OS-I:   known=[NO, IF],      unknown=[OF, Mixed],    K=2, openness=0.50
    PU-OS-II:  known=[NO, OF],      unknown=[IF, Mixed],    K=2, openness=0.50
    PU-OS-III: known=[NO, IF, OF],  unknown=[Mixed],        K=3, openness=0.25

Usage:
    python export_task_pu_os.py
    python export_task_pu_os.py --tasks pu_os_i pu_os_ii pu_os_iii
"""
from __future__ import annotations

import argparse
import json
from math import gcd
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

# ============================================================
# 可配置参数
# ============================================================
SAMPLE_LENGTH = 1024
TRAIN_SIGNAL_RATIO = 0.7
TRAIN_OVERLAP = 0.5
TRAIN_STRIDE = 512  # 50% overlap
TEST_STRIDE = 1024  # no overlap
NUM_CLIENTS = 3
SAMPLES_PER_CLASS_PER_CLIENT = 100
VAL_RATIO = 0.2
TEST_SAMPLES_PER_CLASS = 30
SOURCE_SAMPLING_RATE = 64000
DEFAULT_TARGET_SAMPLING_RATE = 12000
RANDOM_SEED = 42

# PU 原始类别固定映射（不可自动排序）
CLASS_ID_TO_FILE_PREFIX = {
    0: "N15_M07_F10_K001",  # NO - Normal
    1: "N15_M07_F10_KI21",  # IF - Inner race fatigue
    2: "N15_M07_F10_KA04",  # OF - Outer race fatigue
    3: "N15_M07_F10_KB23",  # Mixed - Inner+Outer compound
}

CLASS_NAMES = {
    0: "NO",
    1: "IF",
    2: "OF",
    3: "Mixed",
}


def discover_class_files(data_root: Path, class_id: int) -> List[Path]:
    """Find repeated PU measurements and sort them by numeric repetition id."""
    prefix = CLASS_ID_TO_FILE_PREFIX[class_id]
    paths = list(data_root.glob(f"{prefix}_*.mat"))

    def repetition_key(path: Path) -> Tuple[int, str]:
        suffix = path.stem[len(prefix) + 1:]
        try:
            return int(suffix), path.name
        except ValueError:
            return 10**9, path.name

    return sorted(paths, key=repetition_key)

# 任务定义
TASK_CONFIGS = {
    "pu_os_i": {
        "known_classes": [0, 1],
        "unknown_classes": [2, 3],
        "openness": 0.50,
        "label": "PU-OS-I",
    },
    "pu_os_ii": {
        "known_classes": [0, 2],
        "unknown_classes": [1, 3],
        "openness": 0.50,
        "label": "PU-OS-II",
    },
    "pu_os_iii": {
        "known_classes": [0, 1, 2],
        "unknown_classes": [3],
        "openness": 0.25,
        "label": "PU-OS-III",
    },
}


# ============================================================
# PU MAT 文件读取
# ============================================================

def load_pu_vibration_signal(mat_path: Path) -> np.ndarray:
    """加载PU MAT文件中的振动信号。
    
    文件结构：
        顶层变量名 = 文件名（去掉.mat）
        顶层['Y'] 是结构体数组，包含多个通道
        查找 Name == 'vibration_1' 的通道
        读取该通道的 Data 并展开为一维
    
    参数:
        mat_path: MAT文件路径
    
    返回:
        vibration_signal: 一维振动信号，float64
    """
    if not mat_path.exists():
        raise FileNotFoundError(f"找不到MAT文件: {mat_path}")
    
    # 使用新版scipy，simplify_cells=True可自动展开cell结构
    try:
        mat_data = loadmat(str(mat_path), simplify_cells=True)
    except TypeError:
        # 旧版scipy不支持simplify_cells，需要手动处理
        mat_data = loadmat(str(mat_path))
    
    # 顶层变量名 = 文件名（去.mat）
    var_name = mat_path.stem
    if var_name not in mat_data:
        available_keys = [k for k in mat_data.keys() if not k.startswith('__')]
        raise KeyError(
            f"MAT文件中找不到顶层变量 '{var_name}'。"
            f"可用变量: {available_keys}"
        )
    
    top_struct = mat_data[var_name]
    
    # 检查是否有Y字段
    if isinstance(top_struct, dict):
        if 'Y' not in top_struct:
            raise KeyError(f"MAT文件 '{var_name}' 中找不到 'Y' 字段")
        y_struct = top_struct['Y']
    else:
        # 结构体数组形式
        if not hasattr(top_struct, 'dtype') or 'Y' not in top_struct.dtype.names:
            raise KeyError(f"MAT文件 '{var_name}' 的顶层结构中找不到 'Y'")
        y_struct = top_struct['Y'][0, 0] if top_struct.ndim == 2 else top_struct['Y']
    
    # Y是结构体数组，查找Name=='vibration_1'的通道
    # 处理多种可能的数据结构
    vibration_data = None
    
    if isinstance(y_struct, np.ndarray):
        # 结构体数组形式
        for i in range(len(y_struct)):
            channel = y_struct[i]
            if isinstance(channel, np.void):
                # numpy结构体
                if 'Name' in channel.dtype.names and 'Data' in channel.dtype.names:
                    name = channel['Name']
                    if isinstance(name, np.ndarray):
                        name = str(name[0]) if name.size > 0 else str(name)
                    else:
                        name = str(name)
                    
                    if 'vibration_1' in name or name == 'vibration_1':
                        vibration_data = channel['Data']
                        break
            elif isinstance(channel, dict):
                # 字典形式
                if channel.get('Name') == 'vibration_1':
                    vibration_data = channel['Data']
                    break
    elif isinstance(y_struct, list):
        # 列表形式（simplify_cells=True后）
        for channel in y_struct:
            if isinstance(channel, dict) and channel.get('Name') == 'vibration_1':
                vibration_data = channel['Data']
                break
    
    if vibration_data is None:
        # 最后尝试：如果Y本身是dict，直接检查通道
        if isinstance(y_struct, dict):
            for key, val in y_struct.items():
                if isinstance(val, dict) and val.get('Name') == 'vibration_1':
                    vibration_data = val['Data']
                    break
        
        if vibration_data is None:
            raise ValueError(
                f"在MAT文件 '{var_name}' 的Y结构中找不到 Name=='vibration_1' 的通道。"
                f"请检查MAT文件结构。"
            )
    
    # 展开为一维
    signal = np.asarray(vibration_data, dtype=np.float64).reshape(-1)
    
    if signal.size < SAMPLE_LENGTH:
        raise ValueError(
            f"信号长度 {signal.size} < 样本长度 {SAMPLE_LENGTH}，无法滑窗"
        )
    
    return signal


def sliding_window_with_overlap(
    signal: np.ndarray,
    window_length: int,
    stride: int,
) -> np.ndarray:
    """对信号进行滑窗切分。
    
    返回:
        windows: [N, window_length] float32
    """
    signal = np.asarray(signal, dtype=np.float64)
    n_windows = (len(signal) - window_length) // stride + 1
    if n_windows <= 0:
        return np.empty((0, window_length), dtype=np.float32)
    
    windows = []
    for i in range(n_windows):
        start = i * stride
        end = start + window_length
        if end > len(signal):
            break
        window = signal[start:end]
        # 逐样本Z-score
        mean = window.mean()
        std = window.std()
        window = (window - mean) / (std + 1e-8)
        windows.append(window)
    
    return np.array(windows, dtype=np.float32)


def resample_vibration_signal(
    signal: np.ndarray,
    source_sampling_rate: int,
    target_sampling_rate: int,
) -> np.ndarray:
    """Anti-aliased polyphase resampling used before train/test splitting."""
    if source_sampling_rate <= 0 or target_sampling_rate <= 0:
        raise ValueError("sampling rates must be positive")
    signal = np.asarray(signal, dtype=np.float64).reshape(-1)
    if source_sampling_rate == target_sampling_rate:
        return signal
    common = gcd(int(source_sampling_rate), int(target_sampling_rate))
    up = int(target_sampling_rate) // common
    down = int(source_sampling_rate) // common
    return np.asarray(resample_poly(signal, up, down), dtype=np.float64)


# ============================================================
# 数据划分与导出
# ============================================================

def split_train_test_regions(
    signal: np.ndarray,
    train_ratio: float,
    train_stride: int,
    test_stride: int,
    window_length: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """严格按时间区域分离训练和测试窗口。
    
    返回:
        train_windows: [N_train, window_length]
        test_windows: [N_test, window_length]
    """
    total_len = len(signal)
    train_end = int(total_len * train_ratio)
    
    train_signal = signal[:train_end]
    test_signal = signal[train_end:]
    
    train_windows = sliding_window_with_overlap(train_signal, window_length, train_stride)
    test_windows = sliding_window_with_overlap(test_signal, window_length, test_stride)
    
    return train_windows, test_windows


def allocate_client_samples(
    pool: np.ndarray,
    num_clients: int,
    samples_per_client: int,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """无放回分配样本给各客户端。
    
    pool中的窗口已经过shuffle，直接切分即可。
    """
    total_needed = num_clients * samples_per_client
    available = pool.shape[0]
    
    if available < total_needed:
        raise ValueError(
            f"类别样本池不足: 需要 {total_needed} (={num_clients}*{samples_per_client})，"
            f"可用 {available}。请减少 --samples_per_class 或增加训练信号比例。"
        )
    
    # shuffle后切分
    indices = rng.permutation(available)[:total_needed]
    shuffled = pool[indices]
    
    client_samples = []
    for i in range(num_clients):
        start = i * samples_per_client
        end = start + samples_per_client
        client_samples.append(shuffled[start:end])
    
    return client_samples


def export_task(
    task_name: str,
    task_config: dict,
    data_root: Path,
    out_dir: Path,
    rng: np.random.Generator,
    source_sampling_rate: int,
    target_sampling_rate: int,
) -> None:
    """导出单个任务的全部数据。"""
    known_classes = task_config["known_classes"]
    unknown_classes = task_config["unknown_classes"]
    num_known = len(known_classes)
    
    print(f"\n{'='*70}")
    print(f"导出任务: {task_config['label']} ({task_name})")
    print(f"  已知类: {[CLASS_NAMES[c] for c in known_classes]} -> 映射为 0..{num_known-1}")
    print(f"  未知类: {[CLASS_NAMES[c] for c in unknown_classes]} -> 映射为 {num_known}")
    print(f"  开放度: {task_config['openness']}")
    print(f"{'='*70}")
    
    # 标签重映射
    label_map = {orig: new for new, orig in enumerate(sorted(known_classes))}
    inverse_label_map = {new: orig for orig, new in label_map.items()}
    
    # 加载全部4个类别的数据
    all_train_pools: Dict[int, np.ndarray] = {}
    all_test_pools: Dict[int, np.ndarray] = {}
    
    class_source_files: Dict[int, List[Path]] = {}
    for class_id in sorted(CLASS_ID_TO_FILE_PREFIX):
        mat_paths = discover_class_files(data_root, class_id)
        if not mat_paths:
            raise FileNotFoundError(
                f"找不到 {CLASS_NAMES[class_id]} 的重复采集文件: "
                f"{CLASS_ID_TO_FILE_PREFIX[class_id]}_*.mat"
            )
        class_source_files[class_id] = mat_paths
        train_parts, test_parts = [], []
        print(f"\n加载 {CLASS_NAMES[class_id]}: {len(mat_paths)} 次重复采集")
        for mat_path in mat_paths:
            signal = load_pu_vibration_signal(mat_path)
            source_length = len(signal)
            signal = resample_vibration_signal(
                signal, source_sampling_rate, target_sampling_rate
            )
            train_windows, test_windows = split_train_test_regions(
                signal, TRAIN_SIGNAL_RATIO, TRAIN_STRIDE, TEST_STRIDE, SAMPLE_LENGTH
            )
            train_parts.append(train_windows)
            test_parts.append(test_windows)
            print(
                f"  {mat_path.name}: {source_sampling_rate} Hz/{source_length} 点 -> "
                f"{target_sampling_rate} Hz/{len(signal)} 点; "
                f"train={len(train_windows)}, test={len(test_windows)}"
            )

        all_train_pools[class_id] = np.concatenate(train_parts, axis=0)
        all_test_pools[class_id] = np.concatenate(test_parts, axis=0)
        print(
            f"  {CLASS_NAMES[class_id]} 合并窗口: "
            f"train={len(all_train_pools[class_id])}, "
            f"test={len(all_test_pools[class_id])}"
        )
    
    # ================================================================
    # 客户端数据分配
    # ================================================================
    print(f"\n分配客户端数据（每客户端每已知类 {SAMPLES_PER_CLASS_PER_CLIENT} 个样本）...")
    
    # 为每个已知类分配给3个客户端
    client_train_data: List[List[np.ndarray]] = [[] for _ in range(NUM_CLIENTS)]
    client_train_labels: List[List[int]] = [[] for _ in range(NUM_CLIENTS)]
    client_val_data: List[List[np.ndarray]] = [[] for _ in range(NUM_CLIENTS)]
    client_val_labels: List[List[int]] = [[] for _ in range(NUM_CLIENTS)]
    
    manifest_records = []
    
    for orig_class_id in known_classes:
        pool = all_train_pools[orig_class_id]
        mapped_label = label_map[orig_class_id]
        
        # shuffle + 分配
        client_samples = allocate_client_samples(
            pool, NUM_CLIENTS, SAMPLES_PER_CLASS_PER_CLIENT, rng
        )
        
        for cid, samples in enumerate(client_samples):
            # 80:20 划分
            n_train = int(SAMPLES_PER_CLASS_PER_CLIENT * (1 - VAL_RATIO))
            n_val = SAMPLES_PER_CLASS_PER_CLIENT - n_train
            
            train_part = samples[:n_train]
            val_part = samples[n_train:n_train+n_val]
            
            client_train_data[cid].append(train_part)
            client_train_labels[cid].extend([mapped_label] * n_train)
            client_val_data[cid].append(val_part)
            client_val_labels[cid].extend([mapped_label] * n_val)
            
            # 记录到manifest（示例：只记录索引信息）
            for idx in range(n_train):
                manifest_records.append({
                    "task": task_name,
                    "split": "train",
                    "client_id": cid,
                    "source_file": f"{CLASS_ID_TO_FILE_PREFIX[orig_class_id]}_*.mat",
                    "original_class_id": int(orig_class_id),
                    "original_class_name": CLASS_NAMES[orig_class_id],
                    "mapped_label": int(mapped_label),
                    "is_known": 1,
                    "signal_region": "train_region",
                })
            for idx in range(n_val):
                manifest_records.append({
                    "task": task_name,
                    "split": "val",
                    "client_id": cid,
                    "source_file": f"{CLASS_ID_TO_FILE_PREFIX[orig_class_id]}_*.mat",
                    "original_class_id": int(orig_class_id),
                    "original_class_name": CLASS_NAMES[orig_class_id],
                    "mapped_label": int(mapped_label),
                    "is_known": 1,
                    "signal_region": "train_region",
                })
        
        print(f"  {CLASS_NAMES[orig_class_id]} -> 每客户端 {n_train} train + {n_val} val")
    
    # 导出客户端NPZ
    out_dir.mkdir(parents=True, exist_ok=True)
    for cid in range(NUM_CLIENTS):
        x_train = np.concatenate(client_train_data[cid], axis=0)
        y_train = np.array(client_train_labels[cid], dtype=np.int64)
        x_val = np.concatenate(client_val_data[cid], axis=0)
        y_val = np.array(client_val_labels[cid], dtype=np.int64)
        
        # shuffle
        idx_train = rng.permutation(len(x_train))
        idx_val = rng.permutation(len(x_val))
        x_train = x_train[idx_train]
        y_train = y_train[idx_train]
        x_val = x_val[idx_val]
        y_val = y_val[idx_val]
        
        np.savez_compressed(
            out_dir / f"client{cid}_train.npz",
            x=x_train, y=y_train
        )
        np.savez_compressed(
            out_dir / f"client{cid}_val.npz",
            x=x_val, y=y_val
        )
        
        print(f"  Client {cid}: train={len(x_train)}, val={len(x_val)}")
    
    # ================================================================
    # 全局测试集（全部4个类，每类30个）
    # ================================================================
    print(f"\n构建全局测试集（每类 {TEST_SAMPLES_PER_CLASS} 个样本）...")
    
    test_data_parts = []
    test_label_parts = []
    test_is_known_parts = []
    
    for class_id in range(4):
        pool = all_test_pools[class_id]
        n_available = pool.shape[0]
        n_take = min(TEST_SAMPLES_PER_CLASS, n_available)
        
        if n_take < TEST_SAMPLES_PER_CLASS:
            print(f"  [警告] {CLASS_NAMES[class_id]} 测试窗口仅 {n_available}，"
                  f"< 目标 {TEST_SAMPLES_PER_CLASS}，取 {n_take} 个")
        
        indices = rng.choice(n_available, size=n_take, replace=False)
        samples = pool[indices]
        
        is_known = 1 if class_id in known_classes else 0
        if class_id in known_classes:
            mapped_label = label_map[class_id]
        else:
            mapped_label = num_known  # 未知类统一为K
        
        test_data_parts.append(samples)
        test_label_parts.append(np.full(n_take, mapped_label, dtype=np.int64))
        test_is_known_parts.append(np.full(n_take, is_known, dtype=np.int64))
        
        for idx in range(n_take):
            manifest_records.append({
                "task": task_name,
                "split": "test",
                "client_id": None,
                "source_file": f"{CLASS_ID_TO_FILE_PREFIX[class_id]}_*.mat",
                "original_class_id": int(class_id),
                "original_class_name": CLASS_NAMES[class_id],
                "mapped_label": int(mapped_label),
                "is_known": int(is_known),
                "signal_region": "test_region",
            })
    
    x_test = np.concatenate(test_data_parts, axis=0)
    y_test = np.concatenate(test_label_parts, axis=0)
    is_known_test = np.concatenate(test_is_known_parts, axis=0)
    
    # shuffle
    idx_test = rng.permutation(len(x_test))
    x_test = x_test[idx_test]
    y_test = y_test[idx_test]
    is_known_test = is_known_test[idx_test]
    
    np.savez_compressed(
        out_dir / "global_test.npz",
        x=x_test, y=y_test, is_known=is_known_test
    )
    
    n_known_test = int(is_known_test.sum())
    n_unknown_test = len(is_known_test) - n_known_test
    print(f"  全局测试集: {len(x_test)} 样本 (已知={n_known_test}, 未知={n_unknown_test})")
    
    # ================================================================
    # task_config.json
    # ================================================================
    mapped_class_names = {label_map[c]: CLASS_NAMES[c] for c in known_classes}
    
    config = {
        "task_type": "open_set",
        "task_name": task_name,
        "partition": "balanced",
        "balanced": True,
        "data_source": "Paderborn University Bearing Dataset",
        "operating_condition": "N15_M07_F10",
        "source_files": [
            path.name
            for class_id in sorted(class_source_files)
            for path in class_source_files[class_id]
        ],
        "source_files_per_class": {
            str(class_id): [path.name for path in class_source_files[class_id]]
            for class_id in sorted(class_source_files)
        },
        "channel_name": "vibration_1",
        "source_sampling_rate": source_sampling_rate,
        "sampling_rate": target_sampling_rate,
        "resampling_method": "scipy.signal.resample_poly",
        "original_class_ids": list(range(4)),
        "class_names": CLASS_NAMES,
        "known_classes": known_classes,
        "unknown_classes": unknown_classes,
        "label_map": {str(k): v for k, v in label_map.items()},
        "inverse_label_map": {str(k): v for k, v in inverse_label_map.items()},
        "mapped_class_names": {str(k): v for k, v in mapped_class_names.items()},
        "num_known": num_known,
        "num_unknown": len(unknown_classes),
        "openness": task_config["openness"],
        "num_clients": NUM_CLIENTS,
        "num_all_classes": 4,
        "sample_length": SAMPLE_LENGTH,
        "train_signal_ratio": TRAIN_SIGNAL_RATIO,
        "train_overlap": TRAIN_OVERLAP,
        "train_stride": TRAIN_STRIDE,
        "test_stride": TEST_STRIDE,
        "samples_per_class_per_client": SAMPLES_PER_CLASS_PER_CLIENT,
        "test_samples_per_class": TEST_SAMPLES_PER_CLASS,
        "test_total_known": n_known_test,
        "test_total_unknown": n_unknown_test,
        "train_val_split": f"{int((1-VAL_RATIO)*100)}:{int(VAL_RATIO*100)}",
        "random_seed": RANDOM_SEED,
    }
    
    with open(out_dir / "task_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    
    # ================================================================
    # sample_manifest.json
    # ================================================================
    with open(out_dir / "sample_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest_records, f, ensure_ascii=False, indent=2)
    
    print(f"\n任务 {task_name} 导出完成 -> {out_dir}")
    
    # ================================================================
    # 验证
    # ================================================================
    print(f"\n验证导出结果...")
    
    # 检查文件完整性
    required_files = [
        "client0_train.npz", "client0_val.npz",
        "client1_train.npz", "client1_val.npz",
        "client2_train.npz", "client2_val.npz",
        "global_test.npz",
        "task_config.json",
        "sample_manifest.json",
    ]
    for fname in required_files:
        if not (out_dir / fname).exists():
            raise FileNotFoundError(f"缺少文件: {fname}")
    
    # 验证数量
    for cid in range(NUM_CLIENTS):
        train_data = np.load(out_dir / f"client{cid}_train.npz")
        val_data = np.load(out_dir / f"client{cid}_val.npz")
        
        expected_train = num_known * int(SAMPLES_PER_CLASS_PER_CLIENT * (1 - VAL_RATIO))
        expected_val = num_known * int(SAMPLES_PER_CLASS_PER_CLIENT * VAL_RATIO)
        
        assert train_data['x'].shape[0] == expected_train, \
            f"Client {cid} train 数量错误: {train_data['x'].shape[0]} != {expected_train}"
        assert val_data['x'].shape[0] == expected_val, \
            f"Client {cid} val 数量错误: {val_data['x'].shape[0]} != {expected_val}"
        
        # 检查标签范围
        assert train_data['y'].max() < num_known, \
            f"Client {cid} train 含非法标签: {train_data['y'].max()} >= {num_known}"
        assert val_data['y'].max() < num_known, \
            f"Client {cid} val 含非法标签: {val_data['y'].max()} >= {num_known}"
    
    test_data = np.load(out_dir / "global_test.npz")
    assert test_data['x'].shape[0] <= 4 * TEST_SAMPLES_PER_CLASS, \
        f"测试集样本数过多: {test_data['x'].shape[0]}"
    assert 'is_known' in test_data, "测试集缺少 is_known 字段"
    assert test_data['is_known'].sum() == n_known_test, \
        f"is_known 统计错误: {test_data['is_known'].sum()} != {n_known_test}"
    
    # 检查数据完整性
    for cid in range(NUM_CLIENTS):
        for split in ['train', 'val']:
            data = np.load(out_dir / f"client{cid}_{split}.npz")
            assert not np.isnan(data['x']).any(), f"Client {cid} {split} 含 NaN"
            assert not np.isinf(data['x']).any(), f"Client {cid} {split} 含 Inf"
    
    test_data = np.load(out_dir / "global_test.npz")
    assert not np.isnan(test_data['x']).any(), "测试集含 NaN"
    assert not np.isinf(test_data['x']).any(), "测试集含 Inf"
    
    print("  [OK] 所有验证通过")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="导出 PU 数据集联邦开放集任务数据"
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=Path(__file__).resolve().parent / "data" / "raw" / "pu",
        help="Directory containing the original Paderborn MAT files",
    )
    parser.add_argument(
        "--out_root",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "processed",
        help="Parent directory for the generated Paderborn tasks",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        choices=list(TASK_CONFIGS.keys()),
        default=list(TASK_CONFIGS.keys()),
        help="要导出的任务（默认全部3个）",
    )
    parser.add_argument(
        "--num_clients",
        type=int,
        default=NUM_CLIENTS,
    )
    parser.add_argument(
        "--samples_per_class",
        type=int,
        default=SAMPLES_PER_CLASS_PER_CLIENT,
    )
    parser.add_argument(
        "--test_samples_per_class",
        type=int,
        default=TEST_SAMPLES_PER_CLASS,
    )
    parser.add_argument(
        "--target_sampling_rate",
        type=int,
        default=DEFAULT_TARGET_SAMPLING_RATE,
        help="降采样后的采样率；默认12000 Hz，与CWRU实验一致",
    )
    args = parser.parse_args()
    
    data_root = Path(args.data_root)
    
    if not data_root.exists():
        raise FileNotFoundError(
            f"找不到PU数据目录: {data_root}\n"
            f"请确保目录存在，或使用 --data_root 参数指定正确路径"
        )
    
    print(f"PU 数据目录: {data_root}")
    
    # 检查MAT文件完整性
    for class_id in sorted(CLASS_ID_TO_FILE_PREFIX):
        mat_paths = discover_class_files(data_root, class_id)
        if not mat_paths:
            raise FileNotFoundError(
                f"缺少 {CLASS_NAMES[class_id]} 的MAT文件: "
                f"{CLASS_ID_TO_FILE_PREFIX[class_id]}_*.mat"
            )
        print(f"  {CLASS_NAMES[class_id]}: 发现 {len(mat_paths)} 个重复采集文件")
    
    rng = np.random.default_rng(RANDOM_SEED)
    target_sampling_rate = int(args.target_sampling_rate)
    if target_sampling_rate <= 0 or target_sampling_rate > SOURCE_SAMPLING_RATE:
        raise ValueError(
            f"target_sampling_rate 必须在 1..{SOURCE_SAMPLING_RATE} Hz 范围内"
        )
    rate_suffix = (
        f"_{target_sampling_rate // 1000}k"
        if target_sampling_rate % 1000 == 0
        else f"_{target_sampling_rate}hz"
    )
    
    for task_name in args.tasks:
        task_config = TASK_CONFIGS[task_name]
        
        # 输出目录名
        if task_name == "pu_os_i":
            out_dir_name = f"pu_os_task_i_npz_1024{rate_suffix}"
        elif task_name == "pu_os_ii":
            out_dir_name = f"pu_os_task_ii_npz_1024{rate_suffix}"
        elif task_name == "pu_os_iii":
            out_dir_name = f"pu_os_task_iii_npz_1024{rate_suffix}"
        else:
            out_dir_name = f"{task_name}_npz_1024{rate_suffix}"
        
        out_dir = args.out_root / out_dir_name
        
        export_task(
            task_name, task_config, data_root, out_dir, rng,
            source_sampling_rate=SOURCE_SAMPLING_RATE,
            target_sampling_rate=target_sampling_rate,
        )
    
    print(f"\n{'='*70}")
    print("全部任务导出完成！")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
