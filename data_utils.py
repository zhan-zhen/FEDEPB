"""Data utilities for DKFLWT-lite.

Preferred input format: one NPZ file per client and split, e.g.
  client0_train.npz, client0_val.npz, client0_test.npz
Each file must contain arrays x and y. Accepted aliases:
  x / X / data / samples
  y / Y / label / labels / target / targets
x can be [N, L], [N, C, L], or [N, L, C].

新增：可配置的输入域变换（time / fft_mag），在数据加载阶段统一应用于
train/val/test，不修改磁盘上的原始 NPZ。
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split


X_KEYS = ("x", "X", "data", "samples", "features")
Y_KEYS = ("y", "Y", "label", "labels", "target", "targets")
D_KEYS = ("d", "D", "domain", "domains", "is_known")


# ============================================================
# 输入域变换配置（time / fft_mag）
# ============================================================

@dataclass
class SignalTransformConfig:
    """输入信号变换配置。

    input_domain:
        "time"    -> 不变换，保持时域基线
        "fft_mag" -> 单边 FFT 幅值谱
    fft_window:      "hann" | "none"
    fft_remove_dc:   是否删除直流分量（DC，第 0 个频点）
    fft_log1p:       是否对幅值谱取 log1p
    fft_normalize:   "sample_zscore" | "none"（逐样本沿频率轴标准化）
    sampling_rate:   采样率（Hz），仅用于频率坐标绘图
    """
    input_domain: str = "time"
    fft_window: str = "hann"
    fft_remove_dc: bool = True
    fft_log1p: bool = True
    fft_normalize: str = "sample_zscore"
    sampling_rate: int = 12000

    def is_identity(self) -> bool:
        return self.input_domain == "time"

    def to_dict(self) -> dict:
        return {
            "input_domain": self.input_domain,
            "fft_window": self.fft_window,
            "fft_remove_dc": bool(self.fft_remove_dc),
            "fft_log1p": bool(self.fft_log1p),
            "fft_normalize": self.fft_normalize,
            "sampling_rate": int(self.sampling_rate),
        }


# Hann 窗按 (length, device, dtype) 缓存，避免重复创建/搬运
_HANN_WINDOW_CACHE: Dict[tuple, torch.Tensor] = {}


def _get_hann_window(length: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (int(length), str(device), str(dtype))
    w = _HANN_WINDOW_CACHE.get(key)
    if w is None:
        # periodic=True 为 FFT/谱分析的标准 DFT-even 窗
        w = torch.hann_window(length, periodic=True, device=device, dtype=dtype)
        _HANN_WINDOW_CACHE[key] = w
    return w


def compute_fft_output_length(input_length: int, remove_dc: bool) -> int:
    """rfft 单边谱长度；删除 DC 后减一。

    输入: input_length (原始时域长度 L)
    输出: 频域长度 F
        L=1024 -> 513；删除 DC -> 512
    """
    n_freq = int(input_length) // 2 + 1
    if remove_dc:
        n_freq -= 1
    return int(n_freq)


def apply_signal_transform(x: torch.Tensor, cfg: Optional[SignalTransformConfig]) -> torch.Tensor:
    """对 [N, C, L] 张量按配置做输入域变换。

    输入:
        x:   [N, C, L] float32
        cfg: SignalTransformConfig 或 None
    输出:
        time    -> [N, C, L]（原样返回）
        fft_mag -> [N, C, F]，F = compute_fft_output_length(L, remove_dc)

    说明:
        - FFT 沿最后一维（时间维）执行，通道相互独立，不混合传感器通道；
        - 逐样本标准化沿频率轴（dim=-1），每个通道各自标准化；
        - 对 NaN/Inf 做兜底替换，std 有 clamp_min 防除零。
    """
    if cfg is None or cfg.input_domain == "time":
        return x
    if cfg.input_domain != "fft_mag":
        raise ValueError(f"Unknown input_domain: {cfg.input_domain!r}")
    if x.ndim != 3:
        raise ValueError(f"apply_signal_transform expects [N,C,L], got {tuple(x.shape)}")

    L = int(x.shape[-1])
    if L < 2:
        raise ValueError(f"FFT 要求时域长度 L>=2，当前 L={L}。请检查样本长度。")

    x = x.to(torch.float32)

    if cfg.fft_window == "hann":
        w = _get_hann_window(L, x.device, x.dtype)
        x_windowed = x * w
    elif cfg.fft_window == "none":
        x_windowed = x
    else:
        raise ValueError(f"Unknown fft_window: {cfg.fft_window!r}")

    spectrum_complex = torch.fft.rfft(x_windowed, dim=-1, norm="ortho")
    spectrum = torch.abs(spectrum_complex)  # [N, C, L//2+1]

    if cfg.fft_remove_dc:
        if spectrum.shape[-1] <= 1:
            raise ValueError(
                f"删除 DC 后频谱为空（L={L}，频点数={spectrum.shape[-1]}）。"
                f"请增大样本长度或关闭 --fft_remove_dc。"
            )
        spectrum = spectrum[..., 1:]

    if cfg.fft_log1p:
        spectrum = torch.log1p(spectrum)

    if cfg.fft_normalize == "sample_zscore":
        mean = spectrum.mean(dim=-1, keepdim=True)
        std = spectrum.std(dim=-1, keepdim=True).clamp_min(1e-8)
        spectrum = (spectrum - mean) / std
    elif cfg.fft_normalize == "none":
        pass
    else:
        raise ValueError(f"Unknown fft_normalize: {cfg.fft_normalize!r}")

    if not torch.isfinite(spectrum).all():
        spectrum = torch.nan_to_num(spectrum, nan=0.0, posinf=0.0, neginf=0.0)

    return spectrum.contiguous()


def print_transform_summary(cfg: SignalTransformConfig,
                            pre_shape: tuple, post_shape: tuple) -> None:
    """按固定格式打印一次变换摘要。"""
    if cfg.input_domain == "time":
        print(f"Input domain: time (no transform), shape=[{pre_shape[0]}, "
              f"{pre_shape[1]}, {pre_shape[2]}]")
        return
    print(f"Input domain: {cfg.input_domain}")
    print(f"Original shape: [{pre_shape[0]}, {pre_shape[1]}, {pre_shape[2]}]")
    print(f"Transformed shape: [{post_shape[0]}, {post_shape[1]}, {post_shape[2]}]")
    print(f"FFT window: {cfg.fft_window}")
    print(f"Remove DC: {cfg.fft_remove_dc}")
    print(f"Log magnitude: {cfg.fft_log1p}")
    print(f"Frequency normalization: {cfg.fft_normalize}")


class ArrayDataset(Dataset):
    def __init__(self, x: np.ndarray | torch.Tensor, y: np.ndarray | torch.Tensor,
                 d: np.ndarray | torch.Tensor | None = None,
                 transform_cfg: Optional[SignalTransformConfig] = None):
        x = torch.as_tensor(x, dtype=torch.float32)
        y = torch.as_tensor(y, dtype=torch.long)
        if x.ndim == 2:
            x = x.unsqueeze(1)  # [N, L] -> [N, 1, L]
        elif x.ndim == 3:
            # If user saved [N, L, C] and C is small, convert to [N, C, L].
            if x.shape[1] > x.shape[2] and x.shape[2] <= 64:
                x = x.permute(0, 2, 1).contiguous()
        else:
            raise ValueError(f"x must be [N,L], [N,C,L], or [N,L,C], got shape {tuple(x.shape)}")

        # 记录变换前形状，应用输入域变换
        self.pre_transform_shape = tuple(x.shape)
        self.transform_cfg = transform_cfg
        if transform_cfg is not None and transform_cfg.input_domain != "time":
            x = apply_signal_transform(x, transform_cfg)
        self.post_transform_shape = tuple(x.shape)

        if x.size(0) != y.numel():
            raise ValueError(f"x/y sample mismatch: x has {x.size(0)}, y has {y.numel()}")
        self.x = x
        self.y = y.view(-1)
        self.d = None
        if d is not None:
            d = torch.as_tensor(d, dtype=torch.long)
            if d.numel() != x.size(0):
                raise ValueError(f"x/d sample mismatch: x has {x.size(0)}, d has {d.numel()}")
            self.d = d.view(-1)

    def __len__(self) -> int:
        return self.y.numel()

    def __getitem__(self, idx: int):
        if self.d is not None:
            return self.x[idx], self.y[idx], self.d[idx]
        return self.x[idx], self.y[idx]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def _find_key(npz: np.lib.npyio.NpzFile, candidates: Iterable[str]) -> str:
    for key in candidates:
        if key in npz.files:
            return key
    raise KeyError(f"Cannot find any key from {candidates}. Existing keys: {npz.files}")


def load_npz_file(path: str | Path,
                  transform_cfg: Optional[SignalTransformConfig] = None) -> ArrayDataset:
    path = Path(path)
    data = np.load(path, allow_pickle=True)
    x_key = _find_key(data, X_KEYS)
    y_key = _find_key(data, Y_KEYS)
    d_key = None
    for key in D_KEYS:
        if key in data.files:
            d_key = key
            break
    return ArrayDataset(data[x_key], data[y_key],
                        data[d_key] if d_key else None,
                        transform_cfg=transform_cfg)


def load_global_test_npz(root: str | Path,
                         transform_cfg: Optional[SignalTransformConfig] = None) -> ArrayDataset:
    """加载 global_test.npz（开放集全量测试集），应用与训练相同的输入域变换。"""
    path = Path(root) / "global_test.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"找不到全局测试集文件: {path}。请确保目录下存在 global_test.npz，"
            f"或为每个客户端提供 client{{i}}_test.npz。"
        )
    data = np.load(path, allow_pickle=True)
    x_key = _find_key(data, X_KEYS)
    y_key = _find_key(data, Y_KEYS)

    d = None
    if "is_known" in data.files:
        d = data["is_known"]
    else:
        for key in D_KEYS:
            if key in data.files:
                d = data[key]
                break

    return ArrayDataset(data[x_key], data[y_key], d, transform_cfg=transform_cfg)


def _candidate_paths(root: Path, client_id: int, split: str) -> List[Path]:
    return [
        root / f"client{client_id}_{split}.npz",
        root / f"client_{client_id}_{split}.npz",
        root / f"client-{client_id}-{split}.npz",
        root / f"client{client_id}" / f"{split}.npz",
        root / f"client_{client_id}" / f"{split}.npz",
    ]


def find_client_split_file(root: Path, client_id: int, split: str) -> Optional[Path]:
    for path in _candidate_paths(root, client_id, split):
        if path.exists():
            return path
    return None


def load_client_npz_dir(
    root: str | Path,
    num_clients: int,
    batch_size: int,
    num_workers: int = 0,
    val_ratio_if_missing: float = 0.1,
    seed: int = 42,
    transform_cfg: Optional[SignalTransformConfig] = None,
    verbose_transform: bool = True,
) -> List[Dict[str, DataLoader]]:
    root = Path(root)
    has_global_test = (root / "global_test.npz").exists()
    clients: List[Dict[str, DataLoader]] = []
    gen = torch.Generator().manual_seed(seed)
    printed_transform = False

    for cid in range(num_clients):
        train_path = find_client_split_file(root, cid, "train")
        val_path = find_client_split_file(root, cid, "val") or find_client_split_file(root, cid, "valid")
        test_path = None if has_global_test else find_client_split_file(root, cid, "test")

        if train_path is None:
            raise FileNotFoundError(
                f"Missing train file for client {cid}. Tried patterns like "
                f"client{cid}_train.npz under {root}"
            )
        if test_path is None and not has_global_test:
            raise FileNotFoundError(
                f"Missing test file for client {cid} and no global_test.npz found. "
                f"Tried patterns like client{cid}_test.npz under {root}"
            )

        train_ds = load_npz_file(train_path, transform_cfg=transform_cfg)

        # 仅打印一次变换摘要（用第一个客户端的 train 文件）
        if verbose_transform and not printed_transform and transform_cfg is not None:
            print_transform_summary(transform_cfg,
                                    train_ds.pre_transform_shape,
                                    train_ds.post_transform_shape)
            printed_transform = True

        if val_path is not None:
            val_ds = load_npz_file(val_path, transform_cfg=transform_cfg)
        else:
            val_len = max(1, int(len(train_ds) * val_ratio_if_missing))
            train_len = len(train_ds) - val_len
            train_ds, val_ds = random_split(train_ds, [train_len, val_len], generator=gen)

        client_loaders: Dict[str, DataLoader] = {
            "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True),
            "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True),
        }
        if test_path is not None:
            test_ds = load_npz_file(test_path, transform_cfg=transform_cfg)
            client_loaders["test"] = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

        clients.append(client_loaders)
    return clients


def infer_shape_and_classes(clients: List[Dict[str, DataLoader]]) -> tuple[int, int, int]:
    """Return in_channels, input_length, num_classes inferred from all splits.

    注意：若已应用 fft_mag 变换，这里返回的 input_length 就是频域长度 F，
    模型据此自动推断，不硬编码。
    """
    first_batch = next(iter(clients[0]["train"]))
    first_x = first_batch[0]  # 兼容 (x,y) 和 (x,y,d)
    in_channels = int(first_x.shape[1])
    input_length = int(first_x.shape[2])
    labels = []
    for c in clients:
        for split in c.keys():
            ds = c[split].dataset
            if hasattr(ds, "y"):
                labels.append(torch.as_tensor(ds.y).view(-1))
            elif hasattr(ds, "dataset") and hasattr(ds.dataset, "y"):
                idx = torch.as_tensor(ds.indices, dtype=torch.long)
                labels.append(torch.as_tensor(ds.dataset.y)[idx].view(-1))
            else:
                for batch in c[split]:
                    labels.append(batch[1].view(-1))
    all_y = torch.cat(labels)
    num_classes = int(all_y.max().item()) + 1
    return in_channels, input_length, num_classes


def save_example_npz(root: str | Path = "example_npz", num_clients: int = 3) -> None:
    """Create tiny fake files so users can verify the pipeline syntax."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for cid in range(num_clients):
        local_fault = cid + 1
        for split, n in [("train", 96), ("val", 32), ("test", 32)]:
            y = rng.choice([0, local_fault], size=n, replace=True)
            x = rng.normal(size=(n, 1, 1024)).astype("float32")
            x += (y[:, None, None].astype("float32") * 0.05)
            np.savez(root / f"client{cid}_{split}.npz", x=x, y=y)