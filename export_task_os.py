"""Export CWRU open-set fault diagnosis data for Chapter 3 federated experiments.

Generates BALANCED partitions where all clients share the same known classes
and every known class contributes the SAME number of samples per client
(数量均衡：消除 Quantity Skew 变量)。

Usage:
    python export_task_os.py --known_classes 0,1,2,7 --out_dir os_task_a_npz_1024
    python export_task_os.py --known_classes 0,1,2,4,7,8 --out_dir os_task_c_npz_1024

Open-set tasks:
    OS-A: known=[0,1,2,7] (4 classes), unknown=[3,4,5,6,8,9] (6 classes), openness=0.6
    OS-C: known=[0,1,2,4,7,8] (6 classes), unknown=[3,5,6,9] (4 classes), openness=0.4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import load_cwru_data, CWRUDataset

# ============================================================
# 可配置参数
# ============================================================
# 数据路径
DATA_DIR = Path(__file__).resolve().parent / "data" / "raw" / "cwru" / "1hp"

# 采样参数
SAMPLE_LENGTH = 1024
OVERLAP = 0.5
NUM_CLIENTS = 3
BATCH_SIZE = 64
NUM_ALL_CLASSES = 10
SAMPLES_PER_CLASS = 100        # 每客户端、每已知类的样本数（均衡，所有类相同）
TEST_SAMPLES_PER_CLASS = 30    # 全局测试集每原始类样本数（10类各取N个，已知:未知=K:10-K）
VAL_RATIO = 0.2                 # 验证集占 20%
RANDOM_SEED = 42

# 10 类 CWRU 名称
CLASS_NAMES = [
    "Normal", "IR007", "IR014", "IR021", "OR007",
    "OR014", "OR021", "Ball007", "Ball014", "Ball021",
]


def build_balanced_proportions(
    known_classes: List[int],
    seed: int = RANDOM_SEED,
) -> Dict[int, Dict[int, float]]:
    """为已知类构建均衡比例表（每类占比相同 = 1/K）。

    消除 Quantity Skew：所有客户端、所有已知类使用相同占比，
    从而保证每客户端每已知类的样本数一致。保留该表仅用于
    task_config.json 记录与打印，实际抽样按固定预算执行。

    返回: {client_id: {class_idx: proportion}}
    """
    n_cls = len(known_classes)
    prop = 1.0 / n_cls
    dist = {}
    for cid in range(NUM_CLIENTS):
        dist[cid] = {cls: prop for cls in sorted(known_classes)}
    return dist


def sample_client_data(
    class_pools: Dict[int, np.ndarray],
    known_classes: List[int],
    proportions: Dict[int, float],
    label_map: Dict[int, int],
    rng: np.random.Generator,
    total_budget: int = SAMPLES_PER_CLASS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """为一个客户端做均衡抽样 train/val。

    均衡策略：每个已知类固定抽取 total_budget 个样本（若类池不足则取满池，
    此时会打印告警）。标签通过 label_map 重映射为连续的 0..K-1。

    参数:
        class_pools: {原始类索引: 该类训练数据池}
        known_classes: 已知类的原始索引列表
        proportions: {原始类索引: 占比}（均衡模式下仅用于记录，不参与计数）
        label_map: {原始类索引: 重映射后标签 0..K-1}
        rng: 随机数生成器
        total_budget: 每个已知类的目标样本数（均衡）

    返回: (x_train, y_train, x_val, y_val) 标签已重映射
    """
    x_train_parts, y_train_parts = [], []
    x_val_parts, y_val_parts = [], []

    for cls in sorted(known_classes):
        pool = class_pools[cls]

        # 均衡：每个已知类取相同数量 total_budget（受类池大小上限约束）
        n_total_cls = min(total_budget, pool.shape[0])
        if n_total_cls < total_budget:
            print(f"    [警告] 类 {cls}({CLASS_NAMES[cls]}) 训练窗口仅 {pool.shape[0]} 个，"
                  f"< 目标 {total_budget}，该类将取满池 {n_total_cls} 个（可能破坏均衡）。")

        n_val_cls = max(1, int(n_total_cls * VAL_RATIO))
        n_train_cls = n_total_cls - n_val_cls

        if n_train_cls < 1:
            n_train_cls = 1
            n_val_cls = max(0, n_total_cls - 1)

        indices = rng.choice(pool.shape[0], size=n_total_cls, replace=False)
        sampled = pool[indices]

        mapped_label = label_map[cls]

        x_train_parts.append(sampled[:n_train_cls])
        y_train_parts.append(np.full(n_train_cls, mapped_label, dtype="int64"))
        x_val_parts.append(sampled[n_train_cls:n_train_cls + n_val_cls])
        y_val_parts.append(np.full(n_val_cls, mapped_label, dtype="int64"))

    x_train = np.concatenate(x_train_parts, axis=0)
    y_train = np.concatenate(y_train_parts, axis=0)
    x_val = np.concatenate(x_val_parts, axis=0)
    y_val = np.concatenate(y_val_parts, axis=0)

    # shuffle
    idx_train = rng.permutation(x_train.shape[0])
    idx_val = rng.permutation(x_val.shape[0])
    return x_train[idx_train], y_train[idx_train], x_val[idx_val], y_val[idx_val]


def build_global_test(
    all_data: np.ndarray,
    all_labels: np.ndarray,
    all_splits: np.ndarray,
    known_classes: List[int],
    label_map: Dict[int, int],
    rng: np.random.Generator,
    test_samples_per_class: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构建全局测试集：10 原始类每类固定数量 + is_known 掩码。

    每原始类取 test_samples_per_class 个测试窗口（0=取全部）。
    已知类标签重映射为 0..K-1，未知类标签统一为 num_known。

    返回: (x_test, y_test, is_known)
    """
    test_mask = (all_splits == 'test')
    known_set = set(known_classes)
    num_known = len(known_classes)

    x_parts, y_parts, isk_parts = [], [], []
    for c in range(NUM_ALL_CLASSES):
        pool = all_data[(all_labels == c) & test_mask]
        n_avail = pool.shape[0]

        if test_samples_per_class > 0:
            n_take = min(test_samples_per_class, n_avail)
            if n_take < test_samples_per_class:
                print(f"    [警告] 测试类 {c}({CLASS_NAMES[c]}) 可用窗口仅 {n_avail}，"
                      f"< 目标 {test_samples_per_class}，取满池 {n_take} 个")
            idx = rng.choice(n_avail, size=n_take, replace=False)
            samples = pool[idx]
        else:
            samples = pool
            n_take = n_avail

        is_known_val = 1 if c in known_set else 0
        mapped_label = label_map[c] if c in known_set else num_known

        x_parts.append(samples)
        y_parts.append(np.full(n_take, mapped_label, dtype="int64"))
        isk_parts.append(np.full(n_take, is_known_val, dtype="int64"))

    x = np.concatenate(x_parts, axis=0)
    y = np.concatenate(y_parts, axis=0)
    is_known = np.concatenate(isk_parts, axis=0)
    return x, y, is_known


def dump_npz(x: np.ndarray, y: np.ndarray, out_path: Path, **extra) -> None:
    """保存 NPZ 文件。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"x": x.astype("float32"), "y": y.astype("int64")}
    kwargs.update({k: v.astype("int64") if isinstance(v, np.ndarray) else v for k, v in extra.items()})
    np.savez_compressed(out_path, **kwargs)
    print(f"  Saved {out_path.name}: x={x.shape}, y={y.shape}" +
          (f", extra={list(extra.keys())}" if extra else ""))


def main() -> None:
    global NUM_CLIENTS, SAMPLES_PER_CLASS, TEST_SAMPLES_PER_CLASS

    parser = argparse.ArgumentParser(description="导出 CWRU 联邦开放集任务数据（数量均衡）")
    parser.add_argument("--known_classes", type=str, required=True,
                        help="已知类索引，逗号分隔，如 '0,1,2,7' (OS-A)")
    parser.add_argument("--out_dir", type=str, required=True,
                        help="输出目录名，如 'os_task_a_npz_1024'")
    parser.add_argument("--data_root", type=Path, default=DATA_DIR,
                        help="Directory containing the original CWRU 1 hp MAT files")
    parser.add_argument("--num_clients", type=int, default=NUM_CLIENTS)
    parser.add_argument("--samples_per_class", type=int, default=SAMPLES_PER_CLASS,
                        help="每客户端每已知类的样本数（均衡，所有类相同）")
    parser.add_argument("--test_samples_per_class", type=int, default=TEST_SAMPLES_PER_CLASS,
                        help="全局测试集每原始类样本数（10 类各取 N 个；0=取全部可用窗口）")
    args = parser.parse_args()

    NUM_CLIENTS = args.num_clients
    SAMPLES_PER_CLASS = args.samples_per_class
    TEST_SAMPLES_PER_CLASS = args.test_samples_per_class

    known_classes = [int(x.strip()) for x in args.known_classes.split(",")]
    unknown_classes = [c for c in range(NUM_ALL_CLASSES) if c not in known_classes]
    num_known = len(known_classes)

    # 构建标签重映射: 原始类索引 → 连续 0..K-1
    label_map = {orig: new for new, orig in enumerate(sorted(known_classes))}
    inverse_label_map = {new: orig for orig, new in label_map.items()}

    rng = np.random.default_rng(RANDOM_SEED)
    out_dir = Path(__file__).resolve().parent / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # ================================================================
    # 加载全量 CWRU 1HP 数据
    # ================================================================
    print(f"加载 CWRU 1HP 数据: {args.data_root}")
    all_data, all_labels, all_splits = load_cwru_data(
        args.data_root, sample_length=SAMPLE_LENGTH, overlap=OVERLAP,
    )

    # ================================================================
    # 按训练区域构建各类别池
    # ================================================================
    train_mask = (all_splits == 'train')
    class_pools: Dict[int, np.ndarray] = {}
    for c in known_classes:
        cls_mask = (all_labels == c) & train_mask
        pool = all_data[cls_mask]
        class_pools[c] = pool
        print(f"  已知类 {c} ({CLASS_NAMES[c]}) → 映射标签 {label_map[c]}: "
              f"{pool.shape[0]} 个训练窗口可用")

    # ================================================================
    # 构建均衡比例（每类相同 = 1/K），仅用于记录/打印
    # ================================================================
    proportions = build_balanced_proportions(known_classes)
    print(f"\n均衡分配 (每客户端每已知类固定 {SAMPLES_PER_CLASS} 个样本):")
    for cid in range(args.num_clients):
        cls_dist = {f"{CLASS_NAMES[c]}({label_map[c]})": f"{p:.1%}" for c, p in proportions[cid].items()}
        print(f"  Client {cid}: {cls_dist}")

    # ================================================================
    # 为每个客户端生成 train/val NPZ
    # ================================================================
    for cid in range(args.num_clients):
        x_train, y_train, x_val, y_val = sample_client_data(
            class_pools, known_classes, proportions[cid], label_map, rng,
            total_budget=SAMPLES_PER_CLASS,
        )

        train_dist = {label_map[c]: int(np.sum(y_train == label_map[c])) for c in known_classes}
        val_dist = {label_map[c]: int(np.sum(y_val == label_map[c])) for c in known_classes}
        print(f"\n  Client {cid}: train={x_train.shape[0]}, val={x_val.shape[0]}")
        print(f"    Train 分布 (映射后标签): {train_dist}")
        print(f"    Val   分布 (映射后标签): {val_dist}")

        dump_npz(x_train, y_train, out_dir / f"client{cid}_train.npz")
        dump_npz(x_val, y_val, out_dir / f"client{cid}_val.npz")

    # ================================================================
    # 构建全局测试集（全部 10 类 + is_known 掩码）
    # ================================================================
    x_test, y_test, is_known = build_global_test(
        all_data, all_labels, all_splits, known_classes, label_map,
        rng, test_samples_per_class=TEST_SAMPLES_PER_CLASS,
    )

    # 打乱
    idx = rng.permutation(x_test.shape[0])
    x_test = x_test[idx]
    y_test = y_test[idx]
    is_known = is_known[idx]

    dump_npz(x_test, y_test, out_dir / "global_test.npz", is_known=is_known)
    print(f"\n全局测试集: {x_test.shape[0]} 样本 (每原始类目标 "
          f"{TEST_SAMPLES_PER_CLASS if TEST_SAMPLES_PER_CLASS > 0 else '全部'} 个)")
    # 映射后标签分布
    mapped_labels = sorted(set(y_test.tolist()))
    test_cls_dist = {int(c): int(np.sum(y_test == c)) for c in mapped_labels}
    print(f"  测试标签分布 (映射后): {test_cls_dist}")
    print(f"  已知类样本数: {int(is_known.sum())}, 未知类样本数: {int((1-is_known).sum())}")
    print(f"  已知类({num_known}): {known_classes} → 映射为 {list(range(num_known))}")
    print(f"  未知类({len(unknown_classes)}): {unknown_classes} → 统一标签 {num_known}")

    # ================================================================
    # 保存任务配置
    # ================================================================
    config = {
        "task_type": "open_set",
        "partition": "balanced",
        "balanced": True,
        "known_classes": known_classes,
        "unknown_classes": unknown_classes,
        "label_map": {str(k): v for k, v in label_map.items()},
        "inverse_label_map": {str(k): v for k, v in inverse_label_map.items()},
        "class_names": {i: CLASS_NAMES[i] for i in range(NUM_ALL_CLASSES)},
        "mapped_class_names": {label_map[c]: CLASS_NAMES[c] for c in known_classes},
        "num_known": num_known,
        "num_unknown": len(unknown_classes),
        "openness": round(len(unknown_classes) / NUM_ALL_CLASSES, 2),
        "num_clients": args.num_clients,
        "num_all_classes": NUM_ALL_CLASSES,
        "sample_length": SAMPLE_LENGTH,
        "overlap": OVERLAP,
        "samples_per_class_per_client": SAMPLES_PER_CLASS,
        "test_samples_per_class": TEST_SAMPLES_PER_CLASS,
        "test_total_known": num_known * TEST_SAMPLES_PER_CLASS if TEST_SAMPLES_PER_CLASS > 0 else None,
        "test_total_unknown": len(unknown_classes) * TEST_SAMPLES_PER_CLASS if TEST_SAMPLES_PER_CLASS > 0 else None,
        "train_val_split": f"{int((1-VAL_RATIO)*100)}:{int(VAL_RATIO*100)}",
        "class_proportions": {str(k): {str(kk): vv for kk, vv in v.items()} for k, v in proportions.items()},
        "random_seed": RANDOM_SEED,
        "data_source": "CWRU 1HP",
    }
    with open(out_dir / "task_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print(f"\n导出完成 → {out_dir}")


if __name__ == "__main__":
    main()
