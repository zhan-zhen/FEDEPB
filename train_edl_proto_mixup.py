"""STMAE + EDL + 原型对齐 + Latent 边界 Mixup 联邦开放集故障诊断。

在 train_edl_proto_阈值.py 基础上新增：
  - Latent 边界 Mixup（P1）：batch 内跨类插值特征 z，得到落在已知簇之间的
    "边界伪未知"，用 KL(Dir(α)||Dir(1)) 把其证据推向 0（均匀 Dirichlet、高 vacuity）。
    这是 EDL 原生形式的 feature-mixup，区别于 FOSFD(MSSP 2026) 的
    "标签插值 + 判别器 + Weibull-EVT" 机制：不加判别器、不改聚合、不改拒识。
  - 伪未知模型选择：用合成边界特征在验证集上算开放集 AUROC 作为选择准则，
    修复原脚本 best_round 恒等于 kl_warmup 的问题（闭集 val 早早饱和到 1.0）。

用法（示例）:
    python train_edl_proto_mixup.py --client_npz_dir os_task_c_npz_1024 \
        --input_domain fft_mag --fft_window hann --fft_remove_dc --fft_log1p \
        --sampling_rate 12000 --comm_rounds 100 \
        --mixup_weight 0.5 --mixup_alpha 2.0 --mixup_lam_min 0.3 --mixup_lam_max 0.7 \
        --mixup_warmup 20 --select_metric val_openset

    # 关闭 mixup 退化为基线（用于消融对照）:
    python train_edl_proto_mixup.py ... --mixup_weight 0.0 --select_metric val_acc
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'KaiTi']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.integrate import trapezoid
from torch.utils.data import DataLoader, TensorDataset

from data_utils import (
    SignalTransformConfig,
    X_KEYS,
    Y_KEYS,
    compute_fft_output_length,
    find_client_split_file,
    infer_shape_and_classes,
    load_client_npz_dir,
    load_global_test_npz,
    save_example_npz,
    set_seed,
)
# scipy GPD 导入（类级EVT 阈值所需）
try:
    from scipy.stats import genpareto as _genpareto
    _HAS_SCIPY_GPD = True
except Exception:
    _HAS_SCIPY_GPD = False

from knowledge_model import (
    EDLHead,
    TemporalMemoryAutoEncoder1D,
)


# ============================================================
# 基础指标工具
# ============================================================

@torch.no_grad()
def macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    f1s = []
    for c in range(num_classes):
        tp = np.logical_and(y_true == c, y_pred == c).sum()
        fp = np.logical_and(y_true != c, y_pred == c).sum()
        fn = np.logical_and(y_true == c, y_pred != c).sum()
        if tp + fp + fn == 0:
            continue
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1s.append(2 * precision * recall / max(precision + recall, 1e-12))
    return float(np.mean(f1s)) if f1s else 0.0


@torch.no_grad()
def accuracy_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((y_true == y_pred).mean()) if y_true.size else 0.0


def confusion_matrix_np(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true.reshape(-1), y_pred.reshape(-1)):
        if 0 <= int(t) < num_classes and 0 <= int(p) < num_classes:
            cm[int(t), int(p)] += 1
    return cm


def compute_auroc(vacuities: np.ndarray, is_known: np.ndarray) -> float:
    try:
        from sklearn.metrics import roc_auc_score
        if len(np.unique(is_known)) < 2:
            return 0.0
        return float(roc_auc_score(1 - is_known, vacuities))
    except (ValueError, ImportError):
        return 0.0


def compute_oscr(
    y_true: np.ndarray,
    is_known_true: np.ndarray,
    vacuities: np.ndarray,
    known_preds: np.ndarray,
    num_known: int,
    n_thresholds: int = 50,
) -> float:
    """精确计算 OSCR，不依赖等距阈值网格。

    分数越大越像未知。按分数从小到大逐组接纳样本，并在每个唯一分数
    处计算 FAR（被接纳的未知比例）和 CCR（被正确分类且接纳的已知比例）。
    旧实现使用 50 个线性等距阈值；当分数高度偏斜或集中在 1e-12 附近时，
    会漏掉绝大多数有效排序点，从而显著低估 OSCR。

    n_thresholds 参数仅为兼容旧调用保留，不再参与计算。
    """
    known_mask = (is_known_true == 1)
    unknown_mask = (is_known_true == 0)
    N_known = known_mask.sum()
    N_unknown = unknown_mask.sum()
    if N_known == 0 or N_unknown == 0:
        return 0.0

    scores = np.asarray(vacuities, dtype=np.float64).reshape(-1)
    finite = np.isfinite(scores)
    if not finite.all():
        scores = scores[finite]
        known_mask = known_mask[finite]
        unknown_mask = unknown_mask[finite]
        y_true = y_true[finite]
        known_preds = known_preds[finite]
        N_known = known_mask.sum()
        N_unknown = unknown_mask.sum()
    if scores.size == 0 or N_known == 0 or N_unknown == 0:
        return 0.0

    correct_known = known_mask & (y_true == known_preds)
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    cum_unknown = np.cumsum(unknown_mask[order], dtype=np.float64)
    cum_correct = np.cumsum(correct_known[order], dtype=np.float64)

    # 相同分数必须作为同一个阈值组同时接纳，取每组最后一个位置。
    group_end = np.r_[sorted_scores[1:] != sorted_scores[:-1], True]
    far = cum_unknown[group_end] / float(N_unknown)
    ccr = cum_correct[group_end] / float(N_known)

    # 阈值低于最小分数时没有样本被接纳，对应原点。
    far = np.concatenate([[0.0], far])
    ccr = np.concatenate([[0.0], ccr])
    return float(trapezoid(ccr, far))


def get_vacuity_threshold(vacuities: np.ndarray, percentile: float = 95.0) -> float:
    if len(vacuities) == 0:
        return 0.5
    return float(np.percentile(vacuities, percentile))


def get_vacuity_threshold_iqr(vacuities: np.ndarray, margin: float = 1.0) -> float:
    """IQR 上须阈值（Tukey 1.5*IQR 规则下的最大非离群值），可乘安全裕度 margin。"""
    if len(vacuities) == 0:
        return 0.5
    q1 = float(np.percentile(vacuities, 25))
    q3 = float(np.percentile(vacuities, 75))
    iqr = q3 - q1
    whisker = q3 + 1.5 * iqr
    below = vacuities[vacuities <= whisker]
    upper_whisker = float(below.max()) if below.size > 0 else float(vacuities.max())
    return float(upper_whisker * margin)


def get_per_class_vacuity_thresholds_evt(class_vacuities: Dict[int, np.ndarray],
    tail_fraction: float = 0.15,
    target_fpr: float = 0.05,
    fallback_percentile: float = 95.0,
) -> Dict[int, float]:
    """类级 EVT（POT-GPD）vacuity 阈值。
    对每个已知类的vacuity 上尾做广义帕累托分布（GPD）拟合，
    通过控制已知类误拒率（FPR ≤ target_fpr）确定类专属阈值。
    """
    thresholds: Dict[int, float] = {}

    for cls_id, vacs in class_vacuities.items():
        vacs = np.asarray(vacs, dtype=np.float64)
        vacs = vacs[np.isfinite(vacs)]
        n = len(vacs)

        if n < 20 or not _HAS_SCIPY_GPD:
            thresholds[cls_id] = float(np.percentile(vacs, fallback_percentile)) if n > 0 else 0.5
            continue

        vacs_sorted = np.sort(vacs)
        n_tail = max(10, int(n * tail_fraction))
        tail_data = vacs_sorted[-n_tail:]
        u = float(tail_data[0])
        exceedances = tail_data - u

        if exceedances.max() < 1e-10:
            thresholds[cls_id] = float(np.clip(vacs_sorted[-1] + 1e-4, 0.0, 1.0))
            continue

        try:
            c, _, scale = _genpareto.fit(exceedances, floc=0)
            if not (np.isfinite(c) and np.isfinite(scale) and scale > 1e-12):
                raise ValueError("GPD 参数无效")
            tail_prob = n_tail / n
            cond_survival = np.clip(target_fpr / tail_prob, 1e-8, 1.0)
            if abs(c) < 1e-8:
                excess = -scale * np.log(cond_survival)
            else:
                excess = (scale / c) * (cond_survival ** (-c) - 1.0)
            threshold = float(np.clip(u + excess, 0.0, 1.0))
        except Exception:
            threshold = float(np.percentile(vacs, fallback_percentile))

        thresholds[cls_id] = threshold

    return thresholds


def get_kl_weight(round_idx: int, warmup: int, lambda_min: float, decay_rounds: int) -> float:
    """KL 权重调度。
    - warmup 阶段：从 0 线性升至 1.0
    - warmup 之后：若 lambda_min < 1.0，线性衰减至 lambda_min；否则保持 1.0
    """
    if round_idx <= warmup:
        return float(round_idx) / max(warmup, 1)
    if lambda_min >= 1.0:
        return 1.0
    progress = min(1.0, (round_idx - warmup) / max(decay_rounds, 1))
    return 1.0 - (1.0 - lambda_min) * progress


def expected_calibration_error(confidences: np.ndarray, correct: np.ndarray,
                               n_bins: int = 15) -> float:
    confidences = np.asarray(confidences, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    N = confidences.shape[0]
    if N == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        m = int(mask.sum())
        if m > 0:
            acc = correct[mask].mean()
            conf = confidences[mask].mean()
            ece += (m / N) * abs(acc - conf)
    return float(ece)


def save_confusion_matrix_plot(cm: np.ndarray, out_path: Path, title: str = "Confusion Matrix",
                               class_names: list = None, cmap: str = 'Blues') -> None:
    num_classes = cm.shape[0]
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('True', fontsize=12)
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    for i in range(num_classes):
        for j in range(num_classes):
            text_color = 'white' if cm[i, j] > cm.max() / 2 else 'black'
            ax.text(j, i, int(cm[i, j]), ha='center', va='center', fontsize=8, color=text_color)
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_vacuity_histogram(vacuities_known: np.ndarray, vacuities_unknown: np.ndarray,
                           threshold: float, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0, 1, 51)
    ax.hist(vacuities_known, bins=bins, alpha=0.6, color='#4CAF50', label='Known', density=True)
    ax.hist(vacuities_unknown, bins=bins, alpha=0.6, color='#F44336', label='Unknown', density=True)
    ax.axvline(threshold, color='black', linestyle='--', linewidth=1.5,
               label=f'Threshold ({threshold:.3f})')
    ax.set_xlabel('Vacuity (Uncertainty)')
    ax.set_ylabel('Density')
    ax.set_title('Vacuity Distribution: Known vs Unknown')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ============================================================
# 全局原型模块
# ============================================================

@torch.no_grad()
def compute_local_prototypes(
    model: TemporalMemoryAutoEncoder1D,
    loader: DataLoader,
    num_classes: int,
    latent_dim: int,
    device: torch.device,
) -> Dict[int, Tuple[torch.Tensor, int]]:
    model.to(device).eval()
    sums = defaultdict(lambda: torch.zeros(latent_dim, device=device))
    counts = defaultdict(int)
    for batch in loader:
        x = batch[0].to(device)
        y = batch[1]
        z = model.encode(x)
        for c in range(num_classes):
            mask = (y == c)
            if mask.any():
                sums[c] += z[mask].sum(dim=0)
                counts[c] += mask.sum().item()
    prototypes: Dict[int, Tuple[torch.Tensor, int]] = {}
    for c in range(num_classes):
        if counts[c] > 0:
            prototypes[c] = (sums[c] / counts[c], counts[c])
    return prototypes


@torch.no_grad()
def update_global_prototypes_ema(
    global_prototypes: torch.Tensor,
    client_prototype_dicts: List[Dict[int, Tuple[torch.Tensor, int]]],
    momentum: float = 0.95,
    initialized: torch.Tensor = None,
) -> torch.Tensor:
    C, D = global_prototypes.shape
    device = global_prototypes.device
    class_sums: Dict[int, torch.Tensor] = defaultdict(lambda: torch.zeros(D, device=device))
    class_counts: Dict[int, int] = defaultdict(int)
    for proto_dict in client_prototype_dicts:
        for c, (proto_vec, count) in proto_dict.items():
            class_sums[c] += proto_vec.to(device) * count
            class_counts[c] += count
    new_prototypes = global_prototypes.clone()
    for c in range(C):
        if class_counts[c] > 0:
            p_intermediate = class_sums[c] / class_counts[c]
            if initialized is not None and not bool(initialized[c]):
                new_prototypes[c] = p_intermediate
                initialized[c] = True
            else:
                new_prototypes[c] = momentum * global_prototypes[c] + (1.0 - momentum) * p_intermediate
    return new_prototypes


def prototype_alignment_loss(z: torch.Tensor, y: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
    if prototypes.device != z.device:
        prototypes = prototypes.to(z.device)
    z_n = F.normalize(z, dim=1)
    p_n = F.normalize(prototypes[y], dim=1)
    return ((z_n - p_n) ** 2).sum(dim=1).mean()


# ============================================================
# Latent 边界 Mixup（P1 核心新增）
# ============================================================

def generate_boundary_features(
    z: torch.Tensor,
    y: torch.Tensor,
    lam_min: float = 0.3,
    lam_max: float = 0.7,
    alpha: float = 2.0,
) -> Optional[torch.Tensor]:
    """在 batch 内对不同类别的特征做插值，生成"落在已知簇之间"的边界伪未知特征。

    - 只保留跨类配对（y_i != y_j），同类配对被丢弃（同类插值仍在簇内，无意义）；
    - λ ~ Beta(alpha, alpha) 并截断到 [lam_min, lam_max]，往 0.5 集中，
      避免过于靠近某个真实类的点被强行拉成均匀而伤害闭集；
    - 保留计算图（不 detach），使梯度回传到编码器，令编码器主动把
      "离开原型的区域"塑造成低证据区。

    输入:  z [B, D], y [B]
    输出:  z_mix [M, D]（M = 跨类配对数）；若无有效配对返回 None
    """
    B = z.size(0)
    if B < 2:
        return None
    perm = torch.randperm(B, device=z.device)
    diff = (y != y[perm])
    if int(diff.sum()) == 0:
        return None
    beta = torch.distributions.Beta(
        torch.tensor(float(alpha), device=z.device),
        torch.tensor(float(alpha), device=z.device),
    )
    lam = beta.sample((B,)).clamp(lam_min, lam_max).unsqueeze(1)  # [B,1]
    z_mix = lam * z + (1.0 - lam) * z[perm]
    return z_mix[diff]


def boundary_uniform_loss(
    edl_head: EDLHead,
    z_mix: torch.Tensor,
    evidence_weight: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """把边界特征推向均匀 Dirichlet / 低总证据。

    主项:  KL( Dir(α_mix) || Dir(1) )，α→1 时为 0，等价于总证据→0、
           期望概率→均匀、vacuity→1。复用 EDLHead.kl_dirichlet_uniform。
    可选:  evidence_weight>0 时额外显式惩罚总证据 Σe（与主项作用重叠，
           通常保持 0 即可，仅在需要更强压制时开启）。

    返回: (loss 标量, 边界特征的 vacuity[ M ]) —— vacuity 供日志/诊断。
    """
    _, alpha, e, vac = edl_head(z_mix)
    kl = edl_head.kl_dirichlet_uniform(alpha).mean()
    loss = kl
    if evidence_weight > 0.0:
        loss = loss + evidence_weight * e.sum(dim=1).mean()
    return loss, vac.detach()


# ============================================================
# FedAvg 聚合
# ============================================================

def fedavg_aggregate(
    client_models: List[TemporalMemoryAutoEncoder1D],
    client_edl_heads: List[EDLHead],
    client_sample_counts: List[int],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    total_samples = sum(client_sample_counts)
    weights = [n / total_samples for n in client_sample_counts]
    encoder_states = []
    for m in client_models:
        enc = {k: v for k, v in m.state_dict().items() if k.startswith("encoder.")}
        encoder_states.append(enc)
    avg_encoder = {}
    for key in encoder_states[0]:
        avg_encoder[key] = sum(w * s[key].float() for w, s in zip(weights, encoder_states)).detach().clone()
    edl_states = [e.state_dict() for e in client_edl_heads]
    avg_edl = {}
    for key in edl_states[0]:
        avg_edl[key] = sum(w * s[key].float() for w, s in zip(weights, edl_states)).detach().clone()
    return avg_encoder, avg_edl


def distribute_global_params(
    client_models: List[TemporalMemoryAutoEncoder1D],
    client_edl_heads: List[EDLHead],
    avg_encoder: Dict[str, torch.Tensor],
    avg_edl: Dict[str, torch.Tensor],
) -> None:
    for model in client_models:
        current = model.state_dict()
        new_state = {}
        for key in current:
            if key in avg_encoder:
                new_state[key] = avg_encoder[key].clone()
            else:
                new_state[key] = current[key]
        model.load_state_dict(new_state)
    for edl in client_edl_heads:
        edl.load_state_dict({k: v.clone() for k, v in avg_edl.items()})


def kl_annealing_coeff(round_idx: int, warmup_rounds: int = 10) -> float:
    return min(1.0, round_idx / warmup_rounds)


def mixup_annealing_coeff(round_idx: int, warmup_rounds: int, weight: float) -> float:
    """Mixup 权重线性退火：0 → weight，历经 warmup_rounds 轮。

    与 KL 退火独立，避免早期在已知样本证据尚未建立时就压制边界，
    连带把闭集裕度一起削弱。"""
    if warmup_rounds <= 0:
        return weight
    return weight * min(1.0, round_idx / warmup_rounds)


# ============================================================
# 客户端本地训练（新增 mixup 项）
# ============================================================

def train_client_local(
    cid: int,
    model: TemporalMemoryAutoEncoder1D,
    edl_head: EDLHead,
    train_loader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    log_every: int,
    global_prototypes: torch.Tensor,
    num_classes: int,
    recon_weight: float = 1.0,
    proto_weight: float = 0.5,
    edl_weight: float = 0.3,
    lambda_kl: float = 0.0,
    mixup_weight: float = 0.0,
    mixup_alpha: float = 2.0,
    mixup_lam_min: float = 0.3,
    mixup_lam_max: float = 0.7,
    mixup_evidence_weight: float = 0.0,
) -> Dict[str, float]:
    """L_total = recon_w·MSE + proto_w·L_proto + edl_w·L_EDL + mixup_w·L_boundary

    L_boundary 仅作用于跨类插值出的边界伪未知特征，把它们推向均匀 Dirichlet。
    mixup_weight 由外层按轮次退火后传入（=0 时完全退化为原基线）。
    """
    model.to(device)
    edl_head.to(device)
    global_prototypes = global_prototypes.to(device)
    params = list(model.parameters()) + list(edl_head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    total_rec, total_proto, total_edl_cls, total_mix, total_n = 0.0, 0.0, 0.0, 0.0, 0
    total_bvac_sum, total_bvac_n = 0.0, 0
    model.train()
    edl_head.train()

    for epoch in range(1, epochs + 1):
        epoch_rec, epoch_proto, epoch_edl, epoch_mix = 0.0, 0.0, 0.0, 0.0
        epoch_n = 0
        for batch in train_loader:
            x = batch[0].to(device, non_blocking=True)
            y = batch[1].to(device, non_blocking=True)
            recon, z = model(x)
            loss_rec = F.mse_loss(recon, x)
            loss_proto = prototype_alignment_loss(z, y, global_prototypes)
            _, alpha, _, _ = edl_head(z)
            loss_edl = edl_head.edl_loss(alpha, y, lambda_kl)

            loss = recon_weight * loss_rec + proto_weight * loss_proto + edl_weight * loss_edl

            loss_mix_val = 0.0
            if mixup_weight > 0.0:
                z_mix = generate_boundary_features(
                    z, y, lam_min=mixup_lam_min, lam_max=mixup_lam_max, alpha=mixup_alpha
                )
                if z_mix is not None and z_mix.size(0) > 0:
                    loss_mix, bvac = boundary_uniform_loss(
                        edl_head, z_mix, evidence_weight=mixup_evidence_weight
                    )
                    loss = loss + mixup_weight * loss_mix
                    loss_mix_val = float(loss_mix.item())
                    total_bvac_sum += float(bvac.sum().item())
                    total_bvac_n += int(bvac.numel())

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            opt.step()

            bs = x.size(0)
            epoch_rec += loss_rec.item() * bs
            epoch_proto += loss_proto.item() * bs
            epoch_edl += loss_edl.item() * bs
            epoch_mix += loss_mix_val * bs
            epoch_n += bs
        total_rec += epoch_rec
        total_proto += epoch_proto
        total_edl_cls += epoch_edl
        total_mix += epoch_mix
        total_n += epoch_n
        if log_every > 0 and (epoch == 1 or epoch % log_every == 0 or epoch == epochs):
            print(f"  [Client {cid}] E{epoch:03d}/{epochs} "
                  f"REC={epoch_rec/max(epoch_n,1):.4f} "
                  f"PROTO={epoch_proto/max(epoch_n,1):.4f} "
                  f"EDL={epoch_edl/max(epoch_n,1):.4f} "
                  f"MIX={epoch_mix/max(epoch_n,1):.4f}")
    model.cpu()
    edl_head.cpu()
    mean_bvac = (total_bvac_sum / total_bvac_n) if total_bvac_n > 0 else -1.0
    return {
        "final_rec": total_rec / max(total_n, 1),
        "final_proto": total_proto / max(total_n, 1),
        "final_edl": total_edl_cls / max(total_n, 1),
        "final_mix": total_mix / max(total_n, 1),
        "boundary_mean_vacuity": mean_bvac,
    }


# ============================================================
# 伪未知模型选择：验证集开放集 AUROC
# ============================================================

@torch.no_grad()
def compute_val_openset_auroc(
    model: TemporalMemoryAutoEncoder1D,
    edl_head: EDLHead,
    val_loader: DataLoader,
    device: torch.device,
    mixup_alpha: float = 2.0,
    mixup_lam_min: float = 0.3,
    mixup_lam_max: float = 0.7,
) -> float:
    """用合成边界特征作"伪未知"，与真实已知验证样本一起算 vacuity AUROC。

    known 样本 is_known=1（期望低 vacuity），合成边界 is_known=0（期望高 vacuity）。
    仅用于模型选择，不接触测试集。注意该信号偏乐观（伪未知正是训练目标），
    但足以区分不同轮次、修复 best_round 卡死问题，真实指标仍以 global_test 为准。
    """
    model.to(device).eval()
    edl_head.to(device).eval()
    vac_list, isk_list = [], []
    for batch in val_loader:
        x = batch[0].to(device)
        y = batch[1].to(device)
        z = model.encode(x)
        _, _, _, vac = edl_head(z)
        vac_list.append(vac.cpu())
        isk_list.append(torch.ones(vac.size(0), dtype=torch.long))
        z_mix = generate_boundary_features(
            z, y, lam_min=mixup_lam_min, lam_max=mixup_lam_max, alpha=mixup_alpha
        )
        if z_mix is not None and z_mix.size(0) > 0:
            _, _, _, vmix = edl_head(z_mix)
            vac_list.append(vmix.cpu())
            isk_list.append(torch.zeros(vmix.size(0), dtype=torch.long))
    if not vac_list:
        return 0.0
    vacs = torch.cat(vac_list).numpy()
    isk = torch.cat(isk_list).numpy()
    return compute_auroc(vacs, isk)


# ============================================================
# 评估（开放集）
# ============================================================

@torch.no_grad()
def evaluate_open_set(
    model: TemporalMemoryAutoEncoder1D,
    edl_head: EDLHead,
    loader: DataLoader,
    num_known: int,
    device: torch.device,
    vacuity_threshold: float = None,
    per_class_thresholds: Optional[Dict[int, float]] = None,
) -> Dict[str, object]:
    model.to(device).eval()
    edl_head.to(device).eval()
    all_labels, all_is_known, all_vacuities, all_known_preds = [], [], [], []
    for batch in loader:
        x = batch[0].to(device, non_blocking=True)
        y = batch[1]
        z = model.encode(x)
        p, _, _, vacuity = edl_head(z)
        edl_pred = p.argmax(dim=1).cpu()
        vacuity = vacuity.cpu()
        all_labels.append(y)
        if len(batch) >= 3:
            all_is_known.append(batch[2].cpu())
        else:
            all_is_known.append(torch.ones_like(y))
        all_vacuities.append(vacuity)
        all_known_preds.append(edl_pred)

    y_true = torch.cat(all_labels).numpy()
    is_known_true = torch.cat(all_is_known).numpy()
    vacuities = torch.cat(all_vacuities).numpy()
    known_preds = torch.cat(all_known_preds).numpy()

    known_mask = (is_known_true == 1)
    if vacuity_threshold is None:
        if per_class_thresholds is not None:
            vacuity_threshold = float(np.mean(list(per_class_thresholds.values())))
        elif known_mask.sum() > 0:
            vacuity_threshold = get_vacuity_threshold(vacuities[known_mask], percentile=95.0)
        else:
            vacuity_threshold = 0.5

    # 逐样本阈值：EVT 类级阈值 or 全局阈值
    if per_class_thresholds is not None:
        sample_thresholds = np.array([
            per_class_thresholds.get(int(pred), vacuity_threshold)
            for pred in known_preds
        ])
        y_pred = np.where(vacuities > sample_thresholds, num_known, known_preds)
    else:
        y_pred = np.where(vacuities > vacuity_threshold, num_known, known_preds)

    if known_mask.sum() > 0:
        closed_acc = accuracy_np(y_true[known_mask], y_pred[known_mask])
    else:
        closed_acc = -1.0

    unknown_mask = (is_known_true == 0)
    if unknown_mask.sum() > 0:
        detection_rate = float((y_pred[unknown_mask] == num_known).mean())
    else:
        detection_rate = -1.0

    auroc = compute_auroc(vacuities, is_known_true)
    oscr = compute_oscr(y_true, is_known_true, vacuities, known_preds, num_known)
    cm = confusion_matrix_np(y_true, y_pred, num_known + 1)

    if known_mask.sum() > 0:
        known_y_true = y_true[known_mask]
        known_y_pred = y_pred[known_mask]
        f1s = []
        for c in range(num_known):
            tp = np.logical_and(known_y_true == c, known_y_pred == c).sum()
            fp = np.logical_and(known_y_true != c, known_y_pred == c).sum()
            fn = np.logical_and(known_y_true == c, known_y_pred != c).sum()
            if tp + fp + fn == 0:
                continue
            precision = tp / max(tp + fp, 1)
            recall = tp / max(tp + fn, 1)
            f1s.append(2 * precision * recall / max(precision + recall, 1e-12))
        f1 = float(np.mean(f1s)) if f1s else 0.0
    else:
        f1 = -1.0

    per_class_acc = {}
    for c in range(num_known):
        cls_mask = (y_true == c)
        per_class_acc[c] = float((y_pred[cls_mask] == c).mean()) if cls_mask.sum() > 0 else -1.0

    model.cpu()
    edl_head.cpu()
    return {
        "acc": closed_acc,
        "closed_acc": closed_acc,
        "detection_rate": detection_rate,
        "macro_f1": f1,
        "auroc": auroc,
        "oscr": oscr,
        "vacuity_threshold": vacuity_threshold,
        "per_class_acc": per_class_acc,
        "cm": cm,
        "y_true": y_true,
        "y_pred": y_pred,
        "vacuities": vacuities,
        "is_known_true": is_known_true,
    }


# ============================================================
# EDL 证据分析 + 特征可分性 + t-SNE + 频谱
# ============================================================

@torch.no_grad()
def collect_edl_outputs(model, edl_head, loader, device) -> Dict[str, np.ndarray]:
    model.to(device).eval()
    edl_head.to(device).eval()
    zs, es, alphas, ps, vacs, ys, isk = [], [], [], [], [], [], []
    for batch in loader:
        x = batch[0].to(device)
        y = batch[1]
        z = model.encode(x)
        p, alpha, e, vac = edl_head(z)
        zs.append(z.cpu()); es.append(e.cpu()); alphas.append(alpha.cpu())
        ps.append(p.cpu()); vacs.append(vac.cpu()); ys.append(y)
        isk.append(batch[2] if len(batch) >= 3 else torch.ones_like(y))
    model.cpu(); edl_head.cpu()
    return {
        "z": torch.cat(zs).numpy(),
        "evidence": torch.cat(es).numpy(),
        "alpha": torch.cat(alphas).numpy(),
        "p": torch.cat(ps).numpy(),
        "vacuity": torch.cat(vacs).numpy(),
        "y_true": torch.cat(ys).numpy(),
        "is_known": torch.cat(isk).numpy(),
    }


def compute_evidence_statistics(d: Dict[str, np.ndarray], num_known: int) -> Dict[str, object]:
    p = d["p"]; e = d["evidence"]; vac = d["vacuity"]
    y = d["y_true"].astype(int); isk = d["is_known"].astype(int)
    known = isk == 1
    unknown = isk == 0
    pred = p.argmax(axis=1)
    total_e = e.sum(axis=1)

    out: Dict[str, object] = {
        "known_mean_vacuity": None,
        "unknown_mean_vacuity": None,
        "vacuity_gap": None,
        "known_mean_total_evidence": None,
        "correct_known_mean_true_evidence": None,
        "incorrect_known_mean_max_evidence": None,
        "ece": None,
        "brier": None,
        "nll": None,
    }

    if known.any():
        out["known_mean_vacuity"] = float(vac[known].mean())
        out["known_mean_total_evidence"] = float(total_e[known].mean())
    if unknown.any():
        out["unknown_mean_vacuity"] = float(vac[unknown].mean())
    if out["known_mean_vacuity"] is not None and out["unknown_mean_vacuity"] is not None:
        out["vacuity_gap"] = float(out["unknown_mean_vacuity"] - out["known_mean_vacuity"])

    if known.any():
        yk = y[known]; ek = e[known]; pk = p[known]
        predk = pred[known]
        correct_mask = (predk == yk)
        true_e = ek[np.arange(ek.shape[0]), yk]
        if correct_mask.any():
            out["correct_known_mean_true_evidence"] = float(true_e[correct_mask].mean())
        if (~correct_mask).any():
            out["incorrect_known_mean_max_evidence"] = float(ek[~correct_mask].max(axis=1).mean())
        conf = pk.max(axis=1)
        correct = (predk == yk).astype(np.float64)
        out["ece"] = expected_calibration_error(conf, correct)
        onehot = np.eye(num_known)[yk]
        out["brier"] = float(((pk - onehot) ** 2).sum(axis=1).mean())
        p_true = np.clip(pk[np.arange(pk.shape[0]), yk], 1e-12, 1.0)
        out["nll"] = float((-np.log(p_true)).mean())
    return out


def save_evidence_distribution_plot(d: Dict[str, np.ndarray], out_path: Path) -> None:
    p = d["p"]; e = d["evidence"]; vac = d["vacuity"]
    y = d["y_true"].astype(int); isk = d["is_known"].astype(int)
    pred = p.argmax(axis=1)
    total_e = e.sum(axis=1)
    known = isk == 1
    unknown = isk == 0
    kc = known & (pred == y)
    ki = known & (pred != y)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    groups = [
        ("Known correct", total_e[kc], '#4CAF50'),
        ("Known incorrect", total_e[ki], '#FF9800'),
        ("Unknown", total_e[unknown], '#F44336'),
    ]
    all_vals = np.concatenate([g[1] for g in groups if g[1].size > 0]) if any(g[1].size for g in groups) else np.array([0.0, 1.0])
    bins = np.linspace(float(all_vals.min()), float(all_vals.max()) + 1e-6, 40)
    for name, vals, color in groups:
        if vals.size > 0:
            ax.hist(vals, bins=bins, alpha=0.55, color=color, label=f"{name} (n={vals.size})", density=True)
    ax.set_xlabel("Total Evidence (Σ e_k)")
    ax.set_ylabel("Density")
    ax.set_title("Total Evidence Distribution")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    vbins = np.linspace(0, 1, 41)
    for name, mask, color in [("Known correct", kc, '#4CAF50'),
                              ("Known incorrect", ki, '#FF9800'),
                              ("Unknown", unknown, '#F44336')]:
        if mask.sum() > 0:
            ax.hist(vac[mask], bins=vbins, alpha=0.55, color=color,
                    label=f"{name} (n={int(mask.sum())})", density=True)
    ax.set_xlabel("Vacuity")
    ax.set_ylabel("Density")
    ax.set_title("Vacuity Distribution by Group")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _mean_pairwise_distance(P: np.ndarray):
    n = P.shape[0]
    if n < 2:
        return None
    diff = P[:, None, :] - P[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    iu = np.triu_indices(n, k=1)
    return float(dist[iu].mean())


def compute_separability_metrics(d: Dict[str, np.ndarray], prototypes_np: np.ndarray,
                                 num_known: int) -> Dict[str, object]:
    z = d["z"]; y = d["y_true"].astype(int); isk = d["is_known"].astype(int)
    known = isk == 1
    unknown = isk == 0
    out: Dict[str, object] = {
        "silhouette": None,
        "intra_distance": None,
        "inter_prototype_distance": None,
        "inter_intra_ratio": None,
        "known_to_own_proto_mean": None,
        "unknown_to_nearest_known_proto_mean": None,
    }
    zk = z[known]; yk = y[known]

    try:
        from sklearn.metrics import silhouette_score
        uc = np.unique(yk)
        if len(uc) >= 2 and zk.shape[0] > len(uc):
            out["silhouette"] = float(silhouette_score(zk, yk))
    except Exception:
        pass

    intra_vals = []
    for c in range(num_known):
        m = yk == c
        if m.sum() >= 1:
            zc = zk[m]
            cen = zc.mean(axis=0)
            intra_vals.append(np.sqrt(((zc - cen) ** 2).sum(axis=1)).mean())
    if intra_vals:
        out["intra_distance"] = float(np.mean(intra_vals))

    inter = _mean_pairwise_distance(prototypes_np)
    out["inter_prototype_distance"] = inter
    if inter is not None and out["intra_distance"]:
        out["inter_intra_ratio"] = float(inter / max(out["intra_distance"], 1e-12))

    d_own = []
    for c in range(num_known):
        m = yk == c
        if m.sum() >= 1:
            zc = zk[m]
            d_own.append(np.sqrt(((zc - prototypes_np[c]) ** 2).sum(axis=1)).mean())
    if d_own:
        out["known_to_own_proto_mean"] = float(np.mean(d_own))

    if unknown.any():
        zu = z[unknown]
        dd = np.sqrt(((zu[:, None, :] - prototypes_np[None, :, :]) ** 2).sum(axis=-1))
        out["unknown_to_nearest_known_proto_mean"] = float(dd.min(axis=1).mean())

    return out


def save_latent_tsne(d: Dict[str, np.ndarray], num_known: int, out_path: Path,
                     max_samples: int = 2000, seed: int = 42,
                     class_names: List[str] = None) -> None:
    try:
        from sklearn.manifold import TSNE
    except Exception:
        print("  [t-SNE] 未安装 sklearn，跳过 latent_tsne.png")
        return
    z = d["z"]; y = d["y_true"].astype(int); isk = d["is_known"].astype(int)
    N = z.shape[0]
    rng = np.random.default_rng(seed)
    if N > max_samples:
        idx = rng.choice(N, size=max_samples, replace=False)
        z = z[idx]; y = y[idx]; isk = isk[idx]
        N = max_samples
    if N < 3:
        print("  [t-SNE] 样本过少，跳过")
        return
    perplexity = max(5, min(30, N - 1))
    try:
        emb = TSNE(n_components=2, random_state=seed, init="pca",
                   perplexity=perplexity).fit_transform(z)
    except Exception as ex:
        print(f"  [t-SNE] 运行失败: {ex}")
        return

    if class_names is None:
        class_names = [f"C{i}" for i in range(num_known)]
    fig, ax = plt.subplots(figsize=(9, 7))
    cmap = plt.get_cmap("tab10")
    for c in range(num_known):
        m = (isk == 1) & (y == c)
        if m.sum() > 0:
            ax.scatter(emb[m, 0], emb[m, 1], s=12, alpha=0.7,
                       color=cmap(c % 10), label=class_names[c])
    mu = (isk == 0)
    if mu.sum() > 0:
        ax.scatter(emb[mu, 0], emb[mu, 1], s=16, alpha=0.6, marker='x',
                   color='black', label='Unknown')
    ax.set_title("Latent Feature t-SNE")
    ax.legend(fontsize=8, markerscale=1.2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_class_mean_spectrum(client_npz_dir: str, num_clients: int, num_known: int,
                             cfg: SignalTransformConfig, out_path: Path,
                             class_names: List[str] = None) -> None:
    root = Path(client_npz_dir)
    per_class: Dict[int, List[np.ndarray]] = defaultdict(list)
    orig_len = None
    for cid in range(num_clients):
        vp = find_client_split_file(root, cid, "val") or find_client_split_file(root, cid, "valid")
        if vp is None:
            continue
        data = np.load(vp, allow_pickle=True)
        xk = next((k for k in X_KEYS if k in data.files), None)
        yk = next((k for k in Y_KEYS if k in data.files), None)
        if xk is None or yk is None:
            continue
        x = np.asarray(data[xk], dtype=np.float32)
        y = np.asarray(data[yk]).reshape(-1)
        if x.ndim == 2:
            x = x[:, None, :]
        elif x.ndim == 3 and x.shape[1] > x.shape[2] and x.shape[2] <= 64:
            x = np.transpose(x, (0, 2, 1))
        if orig_len is None:
            orig_len = x.shape[-1]
        for c in range(num_known):
            m = (y == c)
            if m.any():
                per_class[c].append(x[m, 0, :])

    if orig_len is None or not per_class:
        print("  [Spectrum] 无可用验证数据，跳过 class_mean_spectrum.png")
        return

    L = int(orig_len)
    freqs = np.fft.rfftfreq(L, d=1.0 / cfg.sampling_rate)
    window = np.hanning(L) if cfg.fft_window == "hann" else np.ones(L, dtype=np.float64)
    if cfg.fft_remove_dc:
        freqs_use = freqs[1:]
    else:
        freqs_use = freqs

    if class_names is None:
        class_names = [f"C{i}" for i in range(num_known)]

    fig, ax = plt.subplots(figsize=(10, 6))
    cmap = plt.get_cmap("tab10")
    for c in range(num_known):
        if c not in per_class:
            continue
        sig = np.concatenate(per_class[c], axis=0).astype(np.float64)
        spec = np.abs(np.fft.rfft(sig * window[None, :], axis=1, norm="ortho"))
        if cfg.fft_remove_dc:
            spec = spec[:, 1:]
        logmag = np.log1p(spec)
        mean = logmag.mean(axis=0)
        std = logmag.std(axis=0)
        color = cmap(c % 10)
        ax.plot(freqs_use, mean, color=color, linewidth=1.3, label=class_names[c])
        ax.fill_between(freqs_use, mean - std, mean + std, color=color, alpha=0.15)
    ax.set_xlabel("Frequency / Hz")
    ax.set_ylabel("Log Magnitude  log1p(|X(f)|)")
    ax.set_title("Class Mean Spectrum (val known classes)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ============================================================
# 全局 DataLoader
# ============================================================

def build_global_loader_from_clients(
    clients: List[Dict[str, DataLoader]],
    num_classes: int,
    split: str = "val",
    batch_size: int = 64,
) -> DataLoader:
    all_x, all_y = [], []
    for loaders in clients:
        for batch in loaders[split]:
            all_x.append(batch[0])
            all_y.append(batch[1])
    x_cat = torch.cat(all_x, dim=0)
    y_cat = torch.cat(all_y, dim=0)
    ds = TensorDataset(x_cat.float(), y_cat.long())
    return DataLoader(ds, batch_size=batch_size, shuffle=False)


def get_client_local_classes(loader: DataLoader) -> List[int]:
    labels = []
    for batch in loader:
        labels.append(batch[1])
    return sorted(torch.cat(labels, dim=0).unique().tolist())


# ============================================================
# 主流程
# ============================================================

def run_single_scenario(args) -> Dict[str, float]:
    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    transform_cfg = SignalTransformConfig(
        input_domain=args.input_domain,
        fft_window=args.fft_window,
        fft_remove_dc=bool(args.fft_remove_dc),
        fft_log1p=bool(args.fft_log1p),
        fft_normalize=args.fft_normalize,
        sampling_rate=args.sampling_rate,
    )

    if args.make_example_data:
        example_dir = out_dir / "example_npz"
        save_example_npz(example_dir, num_clients=args.num_clients)
        print(f"示例数据已保存到: {example_dir}")
        if args.client_npz_dir is None:
            args.client_npz_dir = str(example_dir)

    if args.client_npz_dir is None:
        raise ValueError("请传入 --client_npz_dir，或使用 --make_example_data 生成测试数据。")

    clients = load_client_npz_dir(
        args.client_npz_dir,
        num_clients=args.num_clients,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        transform_cfg=transform_cfg,
        verbose_transform=True,
    )
    in_channels, input_length, inferred_classes = infer_shape_and_classes(clients)

    if transform_cfg.input_domain == "fft_mag":
        print(f"  [FFT] 模型输入长度自动推断为 F={input_length}")

    client_npz_root = Path(args.client_npz_dir)
    task_config_path = client_npz_root / "task_config.json"
    task_config = None
    if task_config_path.exists():
        with open(task_config_path, "r", encoding="utf-8") as f:
            task_config = json.load(f)
        num_known = task_config["num_known"]
        print(f"从 task_config.json 读取: num_known={num_known}, "
              f"known_classes={task_config.get('known_classes')}")
    elif args.num_classes > 0:
        num_known = args.num_classes
    else:
        num_known = inferred_classes

    print(f"加载 {args.num_clients} 个客户端 | C={in_channels}, L={input_length}, 已知类别数={num_known}")

    client_local_classes: List[List[int]] = []
    for cid, loaders in enumerate(clients):
        local_cls = get_client_local_classes(loaders["train"])
        client_local_classes.append(local_cls)
        print(f"  客户端{cid} 本地类别 (映射后): {local_cls}")

    client_sample_counts: List[int] = []
    for loaders in clients:
        n = sum(batch[0].size(0) for batch in loaders["train"])
        client_sample_counts.append(n)
    print(f"  各客户端样本数: {client_sample_counts}")

    client_models: List[TemporalMemoryAutoEncoder1D] = []
    client_edl_heads: List[EDLHead] = []
    for _ in range(args.num_clients):
        model = TemporalMemoryAutoEncoder1D(
            input_length=input_length,
            in_channels=in_channels,
            hidden_channels=args.hidden_channels,
            latent_dim=args.latent_dim,
            memory_size=args.memory_size,
            use_norm=args.use_encoder_norm,
        )
        edl_head = EDLHead(in_dim=args.latent_dim, num_classes=num_known, hidden_dim=64)
        client_models.append(model)
        client_edl_heads.append(edl_head)

    init_model_state = copy.deepcopy(client_models[0].state_dict())
    init_edl_state = copy.deepcopy(client_edl_heads[0].state_dict())
    for i in range(1, args.num_clients):
        client_models[i].load_state_dict(init_model_state)
        client_edl_heads[i].load_state_dict(init_edl_state)

    global_encoder_state = {k: v.clone() for k, v in init_model_state.items() if k.startswith("encoder.")}
    global_edl_state = copy.deepcopy(init_edl_state)

    latent_dim = args.latent_dim
    global_prototypes = torch.zeros(num_known, latent_dim)
    proto_initialized = torch.zeros(num_known, dtype=torch.bool)

    global_val_loader = build_global_loader_from_clients(clients, num_known, "val", args.batch_size)
    print(f"  num_known={num_known}")

    history = {
        "closed_acc": [], "f1": [], "detection": [], "auroc": [], "oscr": [],
        "rec": [], "proto": [], "edl": [], "mix": [],
        "val_openset_auroc": [], "boundary_vacuity": [],
    }
    best_selection_key = None
    best_state = None
    best_round = 0
    selection_min_round = min(args.kl_warmup, args.comm_rounds)
    print(f"  模型选择准则: {args.select_metric}，从第 {selection_min_round} 轮开始")

    for round_idx in range(1, args.comm_rounds + 1):
        print(f"\n{'#'*50}")
        print(f"# 通信轮次 {round_idx}/{args.comm_rounds}")
        print(f"{'#'*50}")
        lambda_kl = get_kl_weight(
            round_idx,
            warmup=args.kl_warmup,
            lambda_min=args.kl_lambda_min,
            decay_rounds=args.kl_decay_rounds,
        )
        mixup_coeff = mixup_annealing_coeff(round_idx, args.mixup_warmup, args.mixup_weight)

        distribute_global_params(client_models, client_edl_heads, global_encoder_state, global_edl_state)

        round_rec, round_proto, round_edl, round_mix, round_bvac = [], [], [], [], []
        client_prototype_dicts: List[Dict[int, Tuple[torch.Tensor, int]]] = []
        for cid, loaders in enumerate(clients):
            info = train_client_local(
                cid=cid, model=client_models[cid], edl_head=client_edl_heads[cid],
                train_loader=loaders["train"], epochs=args.epochs_local, lr=args.lr,
                device=device, log_every=args.log_every,
                global_prototypes=global_prototypes, num_classes=num_known,
                recon_weight=args.recon_weight, proto_weight=args.proto_weight,
                edl_weight=args.edl_weight, lambda_kl=lambda_kl,
                mixup_weight=mixup_coeff, mixup_alpha=args.mixup_alpha,
                mixup_lam_min=args.mixup_lam_min, mixup_lam_max=args.mixup_lam_max,
                mixup_evidence_weight=args.mixup_evidence_weight,
            )
            round_rec.append(info["final_rec"])
            round_proto.append(info["final_proto"])
            round_edl.append(info["final_edl"])
            round_mix.append(info["final_mix"])
            if info["boundary_mean_vacuity"] >= 0:
                round_bvac.append(info["boundary_mean_vacuity"])
            model_copy = copy.deepcopy(client_models[cid])
            local_protos = compute_local_prototypes(model_copy, loaders["train"], num_known, latent_dim, device)
            client_prototype_dicts.append(local_protos)

        history["rec"].append(float(np.mean(round_rec)))
        history["proto"].append(float(np.mean(round_proto)))
        history["edl"].append(float(np.mean(round_edl)))
        history["mix"].append(float(np.mean(round_mix)))
        history["boundary_vacuity"].append(float(np.mean(round_bvac)) if round_bvac else None)

        global_encoder_state, global_edl_state = fedavg_aggregate(
            client_models, client_edl_heads, client_sample_counts)

        if client_prototype_dicts:
            global_prototypes = update_global_prototypes_ema(
                global_prototypes, client_prototype_dicts,
                momentum=args.proto_momentum, initialized=proto_initialized)

        distribute_global_params(client_models, client_edl_heads, global_encoder_state, global_edl_state)

        m_eval = client_models[0].to(device)
        e_eval = client_edl_heads[0].to(device)
        val_outputs = collect_edl_outputs(m_eval, e_eval, global_val_loader, device)
        val_y = val_outputs["y_true"].astype(int)
        val_pred = val_outputs["p"].argmax(axis=1)
        val_acc = accuracy_np(val_y, val_pred)
        val_f1 = macro_f1_np(val_y, val_pred, num_known)

        # 伪未知开放集 AUROC（模型选择用）
        m_eval = client_models[0].to(device)
        e_eval = client_edl_heads[0].to(device)
        val_os_auroc = compute_val_openset_auroc(
            m_eval, e_eval, global_val_loader, device,
            mixup_alpha=args.mixup_alpha,
            mixup_lam_min=args.mixup_lam_min, mixup_lam_max=args.mixup_lam_max,
        )

        history["closed_acc"].append(val_acc)
        history["f1"].append(val_f1)
        history["val_openset_auroc"].append(val_os_auroc)
        history["detection"].append(None)
        history["auroc"].append(None)
        history["oscr"].append(None)

        print(f"  [轮次 {round_idx}] KL={lambda_kl:.2f} MixW={mixup_coeff:.3f} | "
              f"ValAcc={val_acc:.4f} ValF1={val_f1:.4f} ValOS-AUROC={val_os_auroc:.4f} "
              f"BoundaryVac={history['boundary_vacuity'][-1]}")

        if args.select_metric == "val_openset":
            selection_key = (round(val_os_auroc, 6), round(val_acc, 6), round(val_f1, 6), -round_idx)
        else:
            selection_key = (round(val_acc, 6), round(val_f1, 6), -round_idx)

        selection_eligible = (
            round_idx >= selection_min_round
            and round_idx >= args.select_start_round
        )
        if selection_eligible and (best_selection_key is None or selection_key > best_selection_key):
            best_selection_key = selection_key
            best_round = round_idx
            best_state = {
                "encoder": copy.deepcopy(global_encoder_state),
                "edl": copy.deepcopy(global_edl_state),
                "prototypes": global_prototypes.clone(),
            }
            print(f"  >>> 新最佳模型: ValOS-AUROC={val_os_auroc:.4f} ValAcc={val_acc:.4f}")

    if best_state is not None:
        global_encoder_state = best_state["encoder"]
        global_edl_state = best_state["edl"]
        global_prototypes = best_state["prototypes"]
        print(f"\n使用最佳模型: 轮次 {best_round}（准则={args.select_metric}）")
    else:
        best_round = args.comm_rounds

    # 训练曲线
    rounds_list = range(1, args.comm_rounds + 1)
    fig, axes = plt.subplots(1, 3, figsize=(21, 5))
    ax = axes[0]
    ax.plot(rounds_list, history["closed_acc"], 'o-', color='#2196F3', markersize=3, linewidth=1.5, label='Val Closed-Acc')
    ax.plot(rounds_list, history["f1"], 'd-', color='#FF9800', markersize=3, linewidth=1, label='Val F1')
    ax.plot(rounds_list, history["val_openset_auroc"], 's-', color='#E91E63', markersize=3, linewidth=1, label='Val OS-AUROC (pseudo)')
    ax.set_xlabel("Communication Round"); ax.set_ylabel("Score")
    ax.set_title("Validation Metrics"); ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3); ax.set_ylim(0, 1.05)
    ax = axes[1]
    ax.plot(rounds_list, history["rec"], '-', color='#9C27B0', linewidth=1, label='Rec Loss')
    ax.plot(rounds_list, history["proto"], '-', color='#00BCD4', linewidth=1, label='Proto Loss')
    ax.plot(rounds_list, history["mix"], '-', color='#795548', linewidth=1, label='Mixup Loss')
    ax.set_xlabel("Communication Round"); ax.set_ylabel("Loss")
    ax.set_title("Training Losses"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    ax = axes[2]
    ax.plot(rounds_list, history["edl"], '-', color='#3F51B5', linewidth=1, label='EDL Loss')
    ax.set_xlabel("Communication Round"); ax.set_ylabel("Loss")
    ax.set_title("EDL Loss"); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    fig.suptitle(f"Training Curves (EDL+Proto+Mixup, {transform_cfg.input_domain}, {args.comm_rounds} rounds)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "training_curve.png", dpi=150)
    plt.close(fig)

    # 最终评估
    print(f"\n{'='*70}\n最终评估 (轮次 {best_round})\n{'='*70}")
    distribute_global_params(client_models, client_edl_heads, global_encoder_state, global_edl_state)
    m_final = client_models[0].to(device)
    e_final = client_edl_heads[0].to(device)
    val_vacs_list, val_labels_list = [], []
    m_final.eval(); e_final.eval()
    with torch.no_grad():
        for batch in global_val_loader:
            x = batch[0].to(device)
            y_batch = batch[1]
            z = m_final.encode(x)
            _, _, _, vac = e_final(z)
            val_vacs_list.append(vac.cpu())
            val_labels_list.append(y_batch)
    val_vacs_np = torch.cat(val_vacs_list).numpy()
    val_labels_np = torch.cat(val_labels_list).numpy()

    per_class_thresholds: Optional[Dict[int, float]] = None

    if args.threshold_method == "evt":
        class_vacs: Dict[int, np.ndarray] = {}
        for c in range(num_known):
            mask = (val_labels_np == c)
            if mask.sum() > 0:
                class_vacs[c] = val_vacs_np[mask]
        per_class_thresholds = get_per_class_vacuity_thresholds_evt(
            class_vacs,
            tail_fraction=args.evt_tail_fraction,
            target_fpr=args.evt_target_fpr,
        )
        final_threshold = float(np.mean(list(per_class_thresholds.values())))
        print(f"  [EVT 类级阈值] {per_class_thresholds}")
        print(f"  [EVT 全局均值阈值] {final_threshold:.4f}")
    elif args.threshold_method == "iqr":
        final_threshold = get_vacuity_threshold_iqr(val_vacs_np, margin=args.threshold_margin)
    else:
        final_threshold = get_vacuity_threshold(val_vacs_np, percentile=args.vacuity_percentile)

    if (client_npz_root / "global_test.npz").exists():
        global_test_ds = load_global_test_npz(client_npz_root, transform_cfg=transform_cfg)
        global_test_loader = DataLoader(
            global_test_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
        )
        print(f"  [全局测试集] 从 global_test.npz 加载: {len(global_test_ds)} 样本")
        if global_test_ds.d is not None:
            n_known_samples = int(global_test_ds.d.sum().item())
            n_unknown_samples = len(global_test_ds) - n_known_samples
            print(f"  [全局测试集] is_known: 已知={n_known_samples}, 未知={n_unknown_samples}")
        else:
            print("  [警告] global_test.npz 中未找到 is_known 字段，开放集评估将不准确!")
    else:
        global_test_loader = build_global_loader_from_clients(clients, num_known, "test", args.batch_size)
        print("  [全局测试集] 从客户端 test split 聚合（无开放集评估）")

    final_result = evaluate_open_set(
        m_final, e_final, global_test_loader, num_known, device,
        final_threshold, per_class_thresholds=per_class_thresholds,
    )
    best_auroc = final_result["auroc"]
    m_final.cpu(); e_final.cpu()

    if task_config is not None and "mapped_class_names" in task_config:
        mapped_names = task_config["mapped_class_names"]
        known_names = [mapped_names.get(str(i), f"C{i}") for i in range(num_known)]
    else:
        known_names = [f'C{i}' for i in range(num_known)]
    cm_labels = known_names + ['Unknown']

    save_confusion_matrix_plot(
        final_result["cm"], out_dir / "confusion_matrix.png",
        title=f"Confusion Matrix (EDL+Proto+Mixup, Round {best_round})", class_names=cm_labels)

    known_vacs = final_result["vacuities"][final_result["is_known_true"] == 1]
    unknown_vacs = final_result["vacuities"][final_result["is_known_true"] == 0]
    if len(unknown_vacs) > 0:
        save_vacuity_histogram(known_vacs, unknown_vacs, final_threshold, out_dir / "vacuity_distribution.png")

    _kv = final_result["vacuities"][final_result["is_known_true"] == 1]
    _uv = final_result["vacuities"][final_result["is_known_true"] == 0]
    print(f"  [阈值诊断] known_max={_kv.max():.4f}  阈值={final_threshold:.4f}  unknown_min={_uv.min():.4f}")
    if _uv.size > 0 and final_threshold >= _uv.min():
        print("  [警告] 阈值已越过未知类下界，detection 会下降；建议减小 --threshold_margin。")
    if _kv.size > 0 and final_threshold < _kv.max():
        print("  [提示] 阈值低于部分已知样本 vacuity（val->test 漂移），可增大 --threshold_margin。")

    print(f"  Closed-Acc:        {final_result['closed_acc']:.4f}")
    print(f"  Detection Rate:    {final_result['detection_rate']:.4f}")
    print(f"  AUROC:             {final_result['auroc']:.4f}")
    print(f"  OSCR:              {final_result['oscr']:.4f}")
    print(f"  Macro-F1:          {final_result['macro_f1']:.4f}")
    print(f"  Vacuity 阈值:      {final_result['vacuity_threshold']:.4f}")
    print(f"  每类准确率: {final_result['per_class_acc']}")

    print(f"\n{'='*70}\n分析: EDL 证据统计与特征可分性\n{'='*70}")
    edl_data = collect_edl_outputs(m_final, e_final, global_test_loader, device)
    evidence_stats = compute_evidence_statistics(edl_data, num_known)
    sep_metrics = compute_separability_metrics(edl_data, global_prototypes.detach().cpu().numpy(), num_known)

    for k, v in evidence_stats.items():
        print(f"  [Evidence] {k}: {v}")
    for k, v in sep_metrics.items():
        print(f"  [Separability] {k}: {v}")

    if args.save_artifacts:
        save_evidence_distribution_plot(edl_data, out_dir / "evidence_distribution.png")
        save_latent_tsne(edl_data, num_known, out_dir / "latent_tsne.png",
                         max_samples=args.tsne_max_samples, seed=args.seed, class_names=known_names)
        plot_class_mean_spectrum(str(client_npz_root), args.num_clients, num_known,
                                 transform_cfg, out_dir / "class_mean_spectrum.png",
                                 class_names=known_names)

    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj

    with open(out_dir / "evidence_statistics.json", "w", encoding="utf-8") as f:
        json.dump({"evidence": evidence_stats, "separability": sep_metrics,
                   "transform_config": transform_cfg.to_dict()},
                  f, ensure_ascii=False, indent=2, default=convert)

    ckpt_common = {
        "transform_config": transform_cfg.to_dict(),
        "use_encoder_norm": bool(args.use_encoder_norm),
        "input_length": input_length,
        "in_channels": in_channels,
        "num_known": num_known,
    }
    if args.save_artifacts:
        torch.save({
            "model": client_models[0].state_dict(),
            "edl_head": global_edl_state,
            "global_prototypes": global_prototypes,
            "best_round": best_round, "best_auroc": best_auroc,
            "args": vars(args), **ckpt_common,
        }, out_dir / "global_model.pt")
        torch.save({
            "model": best_state["encoder"] if best_state else global_encoder_state,
            "edl_head": best_state["edl"] if best_state else global_edl_state,
            "prototypes": best_state["prototypes"] if best_state else global_prototypes,
            "best_round": best_round, "best_auroc": best_auroc, **ckpt_common,
        }, out_dir / "best_model.pt")
        for cid in range(args.num_clients):
            torch.save({
                "model": client_models[cid].state_dict(),
                "edl_head": client_edl_heads[cid].state_dict(),
                "args": vars(args), "local_classes": client_local_classes[cid], **ckpt_common,
            }, out_dir / f"client_{cid}_checkpoint.pt")

    summary = {
        "closed_acc": final_result["closed_acc"],
        "macro_f1": final_result["macro_f1"],
        "detection_rate": final_result["detection_rate"],
        "auroc": final_result["auroc"],
        "oscr": final_result["oscr"],
        "known_mean_vacuity": evidence_stats["known_mean_vacuity"],
        "unknown_mean_vacuity": evidence_stats["unknown_mean_vacuity"],
        "vacuity_gap": evidence_stats["vacuity_gap"],
        "ece": evidence_stats["ece"],
        "brier": evidence_stats["brier"],
        "nll": evidence_stats["nll"],
        "silhouette": sep_metrics["silhouette"],
        "inter_intra_ratio": sep_metrics["inter_intra_ratio"],
    }
    metrics_out = {
        "args": vars(args),
        "transform_config": transform_cfg.to_dict(),
        "summary": summary,
        "eval": {
            "closed_acc": final_result["closed_acc"],
            "detection_rate": final_result["detection_rate"],
            "auroc": final_result["auroc"],
            "oscr": final_result["oscr"],
            "macro_f1": final_result["macro_f1"],
            "vacuity_threshold": final_result["vacuity_threshold"],
            "per_class_acc": {str(k): v for k, v in final_result["per_class_acc"].items()},
        },
        "evidence": evidence_stats,
        "separability": sep_metrics,
        "best_round": best_round,
        "best_auroc": best_auroc,
        "select_metric": args.select_metric,
        "history": {k: [None if x is None else float(x) for x in v] for k, v in history.items()},
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, ensure_ascii=False, indent=2, default=convert)

    print(f"\n所有结果已保存到: {out_dir}")
    return {
        "closed_acc": final_result["closed_acc"],
        "detection": final_result["detection_rate"],
        "auroc": final_result["auroc"],
        "oscr": final_result["oscr"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="STMAE + EDL + 原型对齐 + Latent 边界 Mixup 联邦开放集故障诊断")

    # 数据
    parser.add_argument("--client_npz_dir", type=str, default=None)
    parser.add_argument("--make_example_data", action="store_true")
    parser.add_argument("--num_clients", type=int, default=3)
    parser.add_argument("--num_classes", type=int, default=0)
    parser.add_argument("--out_dir", type=str,
                        default=str(Path(__file__).resolve().parent / "runs" / "edl_proto_mixup"))
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    # 输入域 / FFT
    parser.add_argument("--input_domain", choices=["time", "fft_mag"], default="time")
    parser.add_argument("--fft_window", choices=["hann", "none"], default="hann")
    parser.add_argument("--fft_remove_dc", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fft_log1p", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fft_normalize", choices=["sample_zscore", "none"], default="sample_zscore")
    parser.add_argument("--sampling_rate", type=int, default=12000)

    parser.add_argument("--use_encoder_norm", action="store_true", default=False)
    parser.add_argument("--tsne_max_samples", type=int, default=2000)
    parser.add_argument("--save_artifacts", action=argparse.BooleanOptionalAction, default=True,
                        help="保存图表与模型检查点；批量敏感性分析时用 --no-save_artifacts 提速省盘")

    # 模型
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--hidden_channels", type=int, default=64)
    parser.add_argument("--memory_size", type=int, default=64)

    # 训练
    parser.add_argument("--comm_rounds", type=int, default=100)
    parser.add_argument("--epochs_local", type=int, default=5)
    parser.add_argument("--lr", type=float, default=8e-4)

    # 损失权重
    parser.add_argument("--recon_weight", type=float, default=0.3)
    parser.add_argument("--proto_weight", type=float, default=1.0)
    parser.add_argument("--edl_weight", type=float, default=1.0)

    # EDL
    parser.add_argument("--kl_warmup", type=int, default=20)
    parser.add_argument("--kl_lambda_min", type=float, default=1.0,
                        help="KL 权重 warmup 后衰减的最小值；=1.0 表示不衰减（保持原行为）")
    parser.add_argument("--kl_decay_rounds", type=int, default=40,
                        help="KL 权重从1.0 衰减到 kl_lambda_min 所需轮数（kl_lambda_min=1.0 时此参数无效）")
    parser.add_argument("--vacuity_percentile", type=float, default=90.0)
    parser.add_argument("--threshold_method", choices=["percentile", "iqr", "evt"], default="iqr")
    parser.add_argument("--evt_tail_fraction", type=float, default=0.05,
                        help="EVT GPD 拟合的上尾比例。target_fpr/tail_fraction≈1 时等价类级百分位数")
    parser.add_argument("--evt_target_fpr", type=float, default=0.05,
                        help="EVT 允许已知类被误判为未知的概率上限")
    parser.add_argument("--threshold_margin", type=float, default=1.0)

    # 原型
    parser.add_argument("--proto_momentum", type=float, default=0.95)

    # Latent 边界 Mixup（P1 新增）
    parser.add_argument("--mixup_weight", type=float, default=0.5,
                        help="边界均匀损失权重（=0 退化为基线）")
    parser.add_argument("--mixup_alpha", type=float, default=2.0,
                        help="λ~Beta(alpha,alpha)，>1 时往 0.5 集中")
    parser.add_argument("--mixup_lam_min", type=float, default=0.3,
                        help="λ 截断下界，避免边界点太靠近某个真实类")
    parser.add_argument("--mixup_lam_max", type=float, default=0.7)
    parser.add_argument("--mixup_warmup", type=int, default=20,
                        help="mixup 权重线性退火轮数（与 KL 退火独立）")
    parser.add_argument("--mixup_evidence_weight", type=float, default=0.0,
                        help=">0 时额外显式惩罚边界总证据（通常保持 0，KL 项已含此效果）")

    # 模型选择
    parser.add_argument("--select_metric", choices=["val_acc", "val_openset"], default="val_openset",
                        help="val_openset=用伪未知边界样本算验证 AUROC 选模型（修复 best_round 卡死）")
    parser.add_argument("--select_start_round", type=int, default=0,
                        help="从第几轮开始参与模型选择（默认0即全程参与）；"
                             "配合KL衰减时建议设为 kl_warmup + kl_decay_rounds")

    # 日志
    parser.add_argument("--log_every", type=int, default=5)

    args = parser.parse_args()

    if args.input_domain == "time":
        print("[Config] input_domain=time（时域基线）")
    else:
        print(f"[Config] input_domain={args.input_domain} | window={args.fft_window} "
              f"remove_dc={args.fft_remove_dc} log1p={args.fft_log1p} "
              f"normalize={args.fft_normalize} fs={args.sampling_rate}")
    print(f"[Config] mixup_weight={args.mixup_weight} alpha={args.mixup_alpha} "
          f"lam=[{args.mixup_lam_min},{args.mixup_lam_max}] warmup={args.mixup_warmup} "
          f"select={args.select_metric}")

    run_single_scenario(args)


if __name__ == "__main__":
    main()
