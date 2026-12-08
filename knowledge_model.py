"""DKFLWT-lite models for 1D vibration/fault diagnosis.

client-side Temporal Memory AutoEncoder learns diagnostic knowledge z;
the server aggregates encoders and per-class global prototypes.

方法框架: STMAE-based Prototype-DCE Federated Open-Set Fault Diagnosis
          with Class-Specific EVT。

消融：PlainTemporalEncoder1D / PlainTemporalAutoEncoder1D 无记忆库对照。

改动记录:
  - EDLHead 补齐 edl_loss()（原缺失，导致 train_edl_proto.py 运行报错）。
  - 编码器/自编码器新增 use_norm 开关（默认 False，保持原有前向不变）。
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scipy.stats import weibull_min
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False


# ============================================================
# 原有模块
# ============================================================

class ConvBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1):
        super().__init__()
        padding = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        self.conv1 = ConvBlock1D(channels, channels, kernel_size=kernel_size)
        self.conv2 = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=kernel_size // 2, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.conv2(self.conv1(x)))


class MultiScaleTemporalBlock(nn.Module):
    """多尺度时序卷积块。"""

    def __init__(self, in_ch: int, out_ch: int, kernels: Sequence[int] = (3, 5, 9), stride: int = 1):
        super().__init__()
        self.branches = nn.ModuleList([ConvBlock1D(in_ch, out_ch, k, stride=stride) for k in kernels])
        self.project = nn.Sequential(
            nn.Conv1d(out_ch * len(kernels), out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(torch.cat([branch(x) for branch in self.branches], dim=1))


class TemporalMemoryEncoder1D(nn.Module):
    """带注意力记忆库的1D时序编码器。

    输入: [batch, channels, length]
    输出: 诊断知识向量 z，形状 [batch, latent_dim]

    use_norm: 是否在输出前应用 self.norm(LayerNorm)。默认 False 以保持原有
              前向行为不变；设为 True 会改变基线数值（独立可选项）。
    """

    def __init__(
        self,
        in_channels: int = 1,
        hidden_channels: int = 64,
        latent_dim: int = 128,
        memory_size: int = 64,
        kernels: Sequence[int] = (3, 5, 9),
        use_norm: bool = False,
    ):
        super().__init__()
        self.stem = MultiScaleTemporalBlock(in_channels, hidden_channels, kernels=kernels, stride=2)
        self.down1 = MultiScaleTemporalBlock(hidden_channels, hidden_channels, kernels=kernels, stride=2)
        self.res1 = ResidualBlock1D(hidden_channels, kernel_size=3)
        self.down2 = MultiScaleTemporalBlock(hidden_channels, hidden_channels, kernels=kernels, stride=2)
        self.res2 = ResidualBlock1D(hidden_channels, kernel_size=3)

        self.query = nn.Linear(hidden_channels, latent_dim)
        self.skip = nn.Linear(hidden_channels, latent_dim)
        self.memory = nn.Parameter(torch.randn(memory_size, latent_dim) * 0.02)
        self.norm = nn.LayerNorm(latent_dim)
        self.use_norm = bool(use_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.res1(self.down1(h))
        h = self.res2(self.down2(h))
        pooled = F.adaptive_avg_pool1d(h, output_size=1).squeeze(-1)

        q = self.query(pooled)
        qn = F.normalize(q, dim=1)
        mn = F.normalize(self.memory, dim=1)
        attn = torch.softmax(qn @ mn.t(), dim=1)
        memory_out = attn @ self.memory
        z = self.skip(pooled) + memory_out
        if self.use_norm:
            z = self.norm(z)
        return z


# ============================================================
# 消融实验：无记忆库对照编码器（Plain Encoder）
# ============================================================

class PlainTemporalEncoder1D(nn.Module):
    """无注意力记忆库的1D时序编码器（消融对照）。"""

    def __init__(
        self,
        in_channels: int = 1,
        hidden_channels: int = 64,
        latent_dim: int = 128,
        memory_size: int = 64,
        kernels: Sequence[int] = (3, 5, 9),
        use_norm: bool = False,
    ):
        super().__init__()
        self.stem = MultiScaleTemporalBlock(in_channels, hidden_channels, kernels=kernels, stride=2)
        self.down1 = MultiScaleTemporalBlock(hidden_channels, hidden_channels, kernels=kernels, stride=2)
        self.res1 = ResidualBlock1D(hidden_channels, kernel_size=3)
        self.down2 = MultiScaleTemporalBlock(hidden_channels, hidden_channels, kernels=kernels, stride=2)
        self.res2 = ResidualBlock1D(hidden_channels, kernel_size=3)

        self.skip = nn.Linear(hidden_channels, latent_dim)
        self.norm = nn.LayerNorm(latent_dim)
        self.use_norm = bool(use_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.res1(self.down1(h))
        h = self.res2(self.down2(h))
        pooled = F.adaptive_avg_pool1d(h, output_size=1).squeeze(-1)
        z = self.skip(pooled)
        if self.use_norm:
            z = self.norm(z)
        return z


class TemporalMemoryAutoEncoder1D(nn.Module):
    """客户端知识学习器：编码器 + 轻量解码器。

    - encode(x) -> z
    - decode(z) -> recon
    - forward(x) -> (recon, z)

    注意：解码器输出长度与 input_length 一致。fft_mag 模式下 input_length
    即频域长度 F，因此重构目标 x 也是频域幅值谱，无需逆 FFT。
    """

    def __init__(
        self,
        input_length: int,
        in_channels: int = 1,
        hidden_channels: int = 64,
        latent_dim: int = 128,
        memory_size: int = 64,
        kernels: Sequence[int] = (3, 5, 9),
        use_norm: bool = False,
    ):
        super().__init__()
        self.input_length = int(input_length)
        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.init_len = max(4, (self.input_length + 7) // 8)

        self.encoder = TemporalMemoryEncoder1D(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            latent_dim=latent_dim,
            memory_size=memory_size,
            kernels=kernels,
            use_norm=use_norm,
        )
        self.fc_decode = nn.Sequential(
            nn.Linear(latent_dim, hidden_channels * self.init_len),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            ConvBlock1D(hidden_channels, hidden_channels, kernel_size=3),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            ConvBlock1D(hidden_channels, hidden_channels // 2, kernel_size=3),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            ConvBlock1D(hidden_channels // 2, hidden_channels // 4, kernel_size=3),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(hidden_channels // 4, in_channels, kernel_size=3, padding=1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_decode(z).view(z.size(0), self.hidden_channels, self.init_len)
        recon = self.decoder(h)
        if recon.size(-1) != self.input_length:
            recon = F.interpolate(recon, size=self.input_length, mode="linear", align_corners=False)
        return recon

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        recon = self.decode(z)
        return recon, z


class PlainTemporalAutoEncoder1D(nn.Module):
    """客户端知识学习器（消融对照）：Plain 编码器 + 轻量解码器。"""

    def __init__(
        self,
        input_length: int,
        in_channels: int = 1,
        hidden_channels: int = 64,
        latent_dim: int = 128,
        memory_size: int = 64,
        kernels: Sequence[int] = (3, 5, 9),
        use_norm: bool = False,
    ):
        super().__init__()
        self.input_length = int(input_length)
        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.init_len = max(4, (self.input_length + 7) // 8)

        self.encoder = PlainTemporalEncoder1D(
            in_channels=in_channels,
            hidden_channels=hidden_channels,
            latent_dim=latent_dim,
            memory_size=memory_size,
            kernels=kernels,
            use_norm=use_norm,
        )
        self.fc_decode = nn.Sequential(
            nn.Linear(latent_dim, hidden_channels * self.init_len),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            ConvBlock1D(hidden_channels, hidden_channels, kernel_size=3),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            ConvBlock1D(hidden_channels, hidden_channels // 2, kernel_size=3),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            ConvBlock1D(hidden_channels // 2, hidden_channels // 4, kernel_size=3),
            nn.Upsample(scale_factor=2, mode="linear", align_corners=False),
            nn.Conv1d(hidden_channels // 4, in_channels, kernel_size=3, padding=1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_decode(z).view(z.size(0), self.hidden_channels, self.init_len)
        recon = self.decoder(h)
        if recon.size(-1) != self.input_length:
            recon = F.interpolate(recon, size=self.input_length, mode="linear", align_corners=False)
        return recon

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        recon = self.decode(z)
        return recon, z


class KnowledgeClassifier(nn.Module):
    """服务器端全局分类器（保留定义，本方法不使用）。"""

    def __init__(self, latent_dim: int, num_classes: int, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


# ============================================================
# EDL 证据头（本文件唯一功能性改动：补齐 edl_loss）
# ============================================================

class EDLHead(nn.Module):
    """EDL 证据深度学习头（Dirichlet 证据 + Vacuity）。

    前向:
        e   = softplus(f(z))                # 证据 >= 0
        α   = e + 1                         # Dirichlet 浓度参数
        S   = Σ_k α_k
        p   = α / S                         # 期望类别概率
        vacuity = K / S                     # 不确定性（越大越可能未知）
    """

    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int = 64):
        super().__init__()
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, z: torch.Tensor):
        e = F.softplus(self.net(z))
        alpha = e + 1
        S = alpha.sum(dim=1, keepdim=True)
        p = alpha / S
        vacuity = self.num_classes / S.squeeze(1)
        return p, alpha, e, vacuity

    # -------------------- 标准 Dirichlet EDL 损失 --------------------
    @staticmethod
    def kl_dirichlet_uniform(alpha: torch.Tensor) -> torch.Tensor:
        """KL( Dir(alpha) || Dir(1) )，逐样本返回 [B]。

        公式（Sensoy et al., NeurIPS 2018）：
            KL = ln Γ(Σα_k) − Σ_k ln Γ(α_k) − ln Γ(K)
                 + Σ_k (α_k − 1)[ ψ(α_k) − ψ(Σα_j) ]
        其中 Dir(1) 的对数归一化常数 ln B(1)= ln Γ(K)（因 ln Γ(1)=0）。
        """
        K = alpha.shape[1]
        S = alpha.sum(dim=1, keepdim=True)
        lnB = torch.lgamma(S) - torch.lgamma(alpha).sum(dim=1, keepdim=True)
        lnB_uniform = torch.lgamma(
            torch.tensor(float(K), device=alpha.device, dtype=alpha.dtype)
        )
        dg = torch.digamma(alpha) - torch.digamma(S)
        kl = (lnB - lnB_uniform) + ((alpha - 1.0) * dg).sum(dim=1, keepdim=True)
        return kl.squeeze(1)

    def edl_loss(self, alpha: torch.Tensor, y: torch.Tensor,
                 lambda_kl: float = 0.0) -> torch.Tensor:
        """Dirichlet EDL 损失（期望交叉熵 + 误导证据 KL 正则）。

        输入:
            alpha:     [B, K] Dirichlet 浓度参数（= evidence + 1）
            y:         [B]    真实类别标签 (0..K-1)
            lambda_kl: KL 正则系数（由外层退火调度提供）
        输出:
            标量损失（batch 均值）

        数学形式:
            分类项（Dirichlet 下真实标签的期望负对数似然，digamma 形式）：
                L_ce(i) = Σ_k y_ik [ ψ(S_i) − ψ(α_ik) ],  S_i = Σ_k α_ik
            KL 正则项（惩罚“误导证据”，即非真实类上的证据）：
                α̃_i = y_i + (1 − y_i) ⊙ α_i     # 移除真实类证据，仅保留错误类
                L_kl(i) = KL( Dir(α̃_i) || Dir(1) )
            总损失:
                L = mean_i [ L_ce(i) + λ · L_kl(i) ]

        注意 α_k >= 1（因 evidence>=0），digamma 在此域数值稳定。
        """
        device = alpha.device
        y = y.to(device).long()
        y_onehot = F.one_hot(y, num_classes=self.num_classes).float()

        S = alpha.sum(dim=1, keepdim=True)
        ce = (y_onehot * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=1)  # [B]

        alpha_tilde = y_onehot + (1.0 - y_onehot) * alpha
        kl = self.kl_dirichlet_uniform(alpha_tilde)  # [B]

        loss = ce + float(lambda_kl) * kl
        return loss.mean()


# ============================================================
# DCE 距离交叉熵损失（保留）
# ============================================================

class DCELoss(nn.Module):
    """距离交叉熵损失（Mao et al., PD-FedOS, ESWA 2026）。"""

    def __init__(self, tau: float = 1.0):
        super().__init__()
        self.tau = tau

    def forward(self, z: torch.Tensor, global_prototypes: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        global_prototypes = global_prototypes.to(device=z.device, dtype=z.dtype)
        distances = torch.cdist(z, global_prototypes, p=2).pow(2)
        scale = distances.mean().detach().clamp_min(1e-6)
        logits = -(distances / scale)
        return F.cross_entropy(logits, labels)


# ============================================================
# 类别特定 EVT（Weibull）未知类拒识（保留）
# ============================================================

class ClassSpecificEVT:
    """类别特定 Weibull EVT 拒识模型。"""

    def __init__(self, num_known: int, tail_size: int = 20,
                 threshold: float = 0.95, min_samples: int = 10):
        self.num_known = int(num_known)
        self.tail_size = int(tail_size)
        self.threshold = float(threshold)
        self.min_samples = int(min_samples)
        self.models: Dict[int, dict] = {}

    def fit(self, distances_per_class: Dict[int, Iterable[float]]) -> "ClassSpecificEVT":
        eps = 1e-8
        self.models = {}
        for c in range(self.num_known):
            d = np.asarray(list(distances_per_class.get(c, [])), dtype=np.float64)
            d = d[np.isfinite(d)]
            d = np.sort(d)
            n = int(d.size)
            entry = {
                "class_id": c,
                "n_fit": n,
                "use_fallback": True,
                "shape": None, "loc": None, "scale": None,
                "tail_size": 0, "tail_min": None, "tail_max": None,
                "fallback_threshold": float("inf"),
                "all_distances": d.tolist(),
            }

            if n == 0:
                self.models[c] = entry
                continue

            entry["fallback_threshold"] = float(np.quantile(d, self.threshold))

            can_fit = _HAS_SCIPY and (n >= self.min_samples)
            if can_fit:
                tail = int(min(self.tail_size, n))
                tail_dist = d[-tail:]
                try:
                    shape, loc, scale = weibull_min.fit(tail_dist, floc=0.0)
                    ok = (np.isfinite(shape) and np.isfinite(loc)
                          and np.isfinite(scale) and scale > eps and shape > eps)
                    if ok:
                        entry.update({
                            "use_fallback": False,
                            "shape": float(shape),
                            "loc": float(loc),
                            "scale": float(scale),
                            "tail_size": tail,
                            "tail_min": float(tail_dist.min()),
                            "tail_max": float(tail_dist.max()),
                        })
                except Exception:
                    pass

            self.models[c] = entry
        return self

    def _score_one(self, c: int, d: float) -> float:
        m = self.models.get(c)
        if m is None:
            return 1.0
        if (not m["use_fallback"]) and _HAS_SCIPY:
            s = float(weibull_min.cdf(d, m["shape"], loc=m["loc"], scale=m["scale"]))
            if not np.isfinite(s):
                return 1.0
            return float(min(max(s, 0.0), 1.0))
        arr = m["all_distances"]
        if len(arr) == 0:
            return 1.0
        rank = bisect.bisect_right(arr, d)
        return float(rank / len(arr))

    def score(self, nearest_class, nearest_distance) -> np.ndarray:
        nearest_class = np.asarray(nearest_class).astype(int).reshape(-1)
        nearest_distance = np.asarray(nearest_distance, dtype=np.float64).reshape(-1)
        out = np.zeros(nearest_distance.shape[0], dtype=np.float64)
        for i in range(out.shape[0]):
            out[i] = self._score_one(int(nearest_class[i]), float(nearest_distance[i]))
        return out

    def predict(self, nearest_class, nearest_distance) -> np.ndarray:
        return self.score(nearest_class, nearest_distance) > self.threshold

    def summary(self) -> List[dict]:
        rows = []
        for c in range(self.num_known):
            m = self.models.get(c, {})
            rows.append({
                "class_id": c,
                "use_fallback": bool(m.get("use_fallback", True)),
                "shape": m.get("shape"),
                "loc": m.get("loc"),
                "scale": m.get("scale"),
                "tail_size": int(m.get("tail_size", 0)),
                "n_fit": int(m.get("n_fit", 0)),
                "tail_min": m.get("tail_min"),
                "tail_max": m.get("tail_max"),
                "fallback_threshold": m.get("fallback_threshold"),
            })
        return rows

    def state_dict(self) -> dict:
        return {
            "num_known": self.num_known,
            "tail_size": self.tail_size,
            "threshold": self.threshold,
            "min_samples": self.min_samples,
            "models": self.models,
        }

    def load_state_dict(self, state: dict) -> "ClassSpecificEVT":
        self.num_known = int(state["num_known"])
        self.tail_size = int(state["tail_size"])
        self.threshold = float(state["threshold"])
        self.min_samples = int(state["min_samples"])
        self.models = {int(k): v for k, v in state["models"].items()}
        return self