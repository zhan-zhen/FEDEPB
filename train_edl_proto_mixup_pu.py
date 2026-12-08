"""PU 数据集专用：STMAE + EDL + 原型对齐 + Latent 边界 Mixup 联邦开放集故障诊断。

本脚本是 train_edl_proto_mixup.py 的 PU 数据集适配版本，用于在运行对比实验前
进行超参数调优和单任务深入分析。

与 comparison_experiment_pu.py 中的 ours 方法共用核心训练逻辑；确定最终配置后，
再将本脚本的预设参数同步到对比实验入口。

默认配置：
  - 原始采样率 64000 Hz，导出任务已重采样为 12000 Hz
  - input_domain: fft_mag（保留绝对谱幅值，不做逐样本 z-score）
  - threshold_method: iqr
  - pu_preset: auto（任务I/II与任务III自动选择不同权重）
  - 任务目录：pu_os_task_iii_npz_1024_12k

用法示例：
    # 使用默认配置运行 PU-OS-III
    python train_edl_proto_mixup_pu.py

    # 指定其他任务
    python train_edl_proto_mixup_pu.py --client_npz_dir pu_os_task_i_npz_1024_12k

    # 调整超参数
    python train_edl_proto_mixup_pu.py --mixup_weight 0.1 --kl_lambda_min 0.1

    # 快速验证（10轮）
    python train_edl_proto_mixup_pu.py --comm_rounds 10 --no-save_artifacts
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
try:
    from scipy.stats import genpareto as _genpareto
    _HAS_SCIPY_GPD = True
except Exception:
    _HAS_SCIPY_GPD = False

from knowledge_model import (
    EDLHead,
    TemporalMemoryAutoEncoder1D,
)

# 直接复用 train_edl_proto_mixup.py 的全部工具函数
from train_edl_proto_mixup import (
    macro_f1_np,
    accuracy_np,
    confusion_matrix_np,
    compute_auroc,
    compute_oscr,
    get_vacuity_threshold,
    get_vacuity_threshold_iqr,
    get_per_class_vacuity_thresholds_evt,
    get_kl_weight,
    expected_calibration_error,
    save_confusion_matrix_plot,
    save_vacuity_histogram,
    compute_local_prototypes,
    update_global_prototypes_ema,
    prototype_alignment_loss,
    generate_boundary_features,
    boundary_uniform_loss,
    fedavg_aggregate,
    distribute_global_params,
    kl_annealing_coeff,
    mixup_annealing_coeff,
    train_client_local,
    compute_val_openset_auroc,
    evaluate_open_set,
    collect_edl_outputs,
    compute_evidence_statistics,
    save_evidence_distribution_plot,
    compute_separability_metrics,
    save_latent_tsne,
    plot_class_mean_spectrum,
    build_global_loader_from_clients,
    get_client_local_classes,
)


# ============================================================
# PU 分任务预设
# ============================================================

# PU-I/II 共用边界故障预设，PU-III 使用 Mixed 未知类预设。
PU_PRESETS = {
    "pu12_boundary": {
        "comm_rounds": 100,
        "recon_weight": 0.8,
        "proto_weight": 3.0,
        "edl_weight": 0.1,
        "kl_lambda_min": 0.0,
        "mixup_weight": 0.4,
        "mixup_alpha": 1.0,
        "select_metric": "val_openset",
        "select_start_round": 100,
        "threshold_method": "iqr",
        "threshold_margin": 1.0,
    },
    "pu3_mixed": {
        "comm_rounds": 100,
        "recon_weight": 0.3,
        "proto_weight": 1.0,
        "edl_weight": 1.0,
        "kl_lambda_min": 0.05,
        "mixup_weight": 0.05,
        "mixup_alpha": 2.0,
        "select_metric": "val_openset",
        "select_start_round": 100,
        "threshold_method": "iqr",
        "threshold_margin": 1.0,
    },
    "legacy": {
        "comm_rounds": 100,
        "recon_weight": 0.3,
        "proto_weight": 1.0,
        "edl_weight": 1.0,
        "kl_lambda_min": 0.05,
        "mixup_weight": 0.05,
        "mixup_alpha": 2.0,
        "select_metric": "val_acc",
        "select_start_round": 20,
        "threshold_method": "iqr",
        "threshold_margin": 1.0,
    },
}


def resolve_pu_preset(args) -> None:
    """按任务解析 PU 预设；用户显式传入的参数优先于预设。"""
    requested = args.pu_preset
    if requested == "auto":
        task_dir_name = Path(args.client_npz_dir).name.lower()
        resolved = "pu3_mixed" if "task_iii" in task_dir_name else "pu12_boundary"
    else:
        resolved = requested

    preset = PU_PRESETS[resolved]
    for key, value in preset.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    args.resolved_pu_preset = resolved


# ============================================================
# PU 数据集专用主流程
# ============================================================

def run_pu_scenario(args) -> Dict[str, float]:
    """PU 数据集联邦开放集训练主流程。
    
    与 train_edl_proto_mixup.py 的 run_single_scenario 逻辑完全一致，
    仅调整了默认参数以适配PU数据集特性（64000 Hz, fft_mag）。
    """
    set_seed(args.seed)
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 输入域变换配置（PU默认为频域）
    transform_cfg = SignalTransformConfig(
        input_domain=args.input_domain,
        fft_window=args.fft_window,
        fft_remove_dc=bool(args.fft_remove_dc),
        fft_log1p=bool(args.fft_log1p),
        fft_normalize=args.fft_normalize,
        sampling_rate=args.sampling_rate,
    )

    if args.client_npz_dir is None:
        raise ValueError(
            "请传入 --client_npz_dir 指定PU任务目录，如：\n"
            "  --client_npz_dir pu_os_task_iii_npz_1024"
        )

    print(f"{'='*70}")
    print(f"PU 数据集联邦开放集训练")
    print(f"任务目录: {args.client_npz_dir}")
    print(f"输入域: {transform_cfg.input_domain} @ {transform_cfg.sampling_rate} Hz")
    print(f"{'='*70}\n")

    # 加载数据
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

    # 读取任务配置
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

    # 客户端本地类别
    client_local_classes: List[List[int]] = []
    for cid, loaders in enumerate(clients):
        local_cls = get_client_local_classes(loaders["train"])
        client_local_classes.append(local_cls)
        print(f"  客户端{cid} 本地类别 (映射后): {local_cls}")

    # 样本数统计
    client_sample_counts: List[int] = []
    for loaders in clients:
        n = sum(batch[0].size(0) for batch in loaders["train"])
        client_sample_counts.append(n)
    print(f"  各客户端样本数: {client_sample_counts}")

    # 初始化模型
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

    # 同步初始参数
    init_model_state = copy.deepcopy(client_models[0].state_dict())
    init_edl_state = copy.deepcopy(client_edl_heads[0].state_dict())
    for i in range(1, args.num_clients):
        client_models[i].load_state_dict(init_model_state)
        client_edl_heads[i].load_state_dict(init_edl_state)

    global_encoder_state = {k: v.clone() for k, v in init_model_state.items() if k.startswith("encoder.")}
    global_edl_state = copy.deepcopy(init_edl_state)

    # 全局原型
    latent_dim = args.latent_dim
    global_prototypes = torch.zeros(num_known, latent_dim)
    proto_initialized = torch.zeros(num_known, dtype=torch.bool)

    # 全局验证集
    global_val_loader = build_global_loader_from_clients(clients, num_known, "val", args.batch_size)
    print(f"  全局验证集已构建（用于模型选择）")

    # 训练历史
    history = {
        "closed_acc": [], "f1": [], "detection": [], "auroc": [], "oscr": [],
        "rec": [], "proto": [], "edl": [], "mix": [],
        "val_openset_auroc": [], "boundary_vacuity": [],
    }
    best_selection_key = None
    best_state = None
    best_round = 0
    selection_min_round = max(1, int(args.select_start_round))
    print(f"  模型选择准则: {args.select_metric}，从第 {selection_min_round} 轮开始\n")

    # ================================================================
    # 联邦训练主循环
    # ================================================================
    for round_idx in range(1, args.comm_rounds + 1):
        print(f"\n{'#'*50}")
        print(f"# 通信轮次 {round_idx}/{args.comm_rounds}")
        print(f"{'#'*50}")
        
        # 计算退火系数
        lambda_kl = get_kl_weight(
            round_idx,
            warmup=args.kl_warmup,
            lambda_min=args.kl_lambda_min,
            decay_rounds=args.kl_decay_rounds,
        )
        mixup_coeff = mixup_annealing_coeff(round_idx, args.mixup_warmup, args.mixup_weight)

        # 分发全局参数
        distribute_global_params(client_models, client_edl_heads, global_encoder_state, global_edl_state)

        # 客户端本地训练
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
            
            # 计算本地原型
            model_copy = copy.deepcopy(client_models[cid])
            local_protos = compute_local_prototypes(
                model_copy, loaders["train"], num_known, latent_dim, device
            )
            client_prototype_dicts.append(local_protos)

        # 记录损失
        history["rec"].append(float(np.mean(round_rec)))
        history["proto"].append(float(np.mean(round_proto)))
        history["edl"].append(float(np.mean(round_edl)))
        history["mix"].append(float(np.mean(round_mix)))
        history["boundary_vacuity"].append(float(np.mean(round_bvac)) if round_bvac else None)

        # FedAvg 聚合
        global_encoder_state, global_edl_state = fedavg_aggregate(
            client_models, client_edl_heads, client_sample_counts
        )

        # 更新全局原型
        if client_prototype_dicts:
            global_prototypes = update_global_prototypes_ema(
                global_prototypes, client_prototype_dicts,
                momentum=args.proto_momentum, initialized=proto_initialized
            )

        # 验证集评估
        distribute_global_params(client_models, client_edl_heads, global_encoder_state, global_edl_state)
        m_eval = client_models[0].to(device)
        e_eval = client_edl_heads[0].to(device)
        
        val_outputs = collect_edl_outputs(m_eval, e_eval, global_val_loader, device)
        val_y = val_outputs["y_true"].astype(int)
        val_pred = val_outputs["p"].argmax(axis=1)
        val_acc = accuracy_np(val_y, val_pred)
        val_f1 = macro_f1_np(val_y, val_pred, num_known)

        # 伪未知开放集 AUROC（模型选择用）
        val_os_auroc = compute_val_openset_auroc(
            m_eval, e_eval, global_val_loader, device,
            mixup_alpha=args.mixup_alpha,
            mixup_lam_min=args.mixup_lam_min, 
            mixup_lam_max=args.mixup_lam_max,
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

        # 模型选择
        if args.select_metric == "val_openset":
            selection_key = (round(val_os_auroc, 6), round(val_acc, 6), round(val_f1, 6), -round_idx)
        else:
            selection_key = (round(val_acc, 6), round(val_f1, 6), -round_idx)

        selection_eligible = round_idx >= selection_min_round
        
        if selection_eligible and (best_selection_key is None or selection_key > best_selection_key):
            best_selection_key = selection_key
            best_round = round_idx
            best_state = {
                "encoder": copy.deepcopy(global_encoder_state),
                "edl": copy.deepcopy(global_edl_state),
                "prototypes": global_prototypes.clone(),
            }
            print(f"  >>> 新最佳模型: ValOS-AUROC={val_os_auroc:.4f} ValAcc={val_acc:.4f}")

    # ================================================================
    # 使用最佳模型
    # ================================================================
    if best_state is not None:
        global_encoder_state = best_state["encoder"]
        global_edl_state = best_state["edl"]
        global_prototypes = best_state["prototypes"]
        print(f"\n使用最佳模型: 轮次 {best_round}（准则={args.select_metric}）")
    else:
        best_round = args.comm_rounds

    # ================================================================
    # 训练曲线
    # ================================================================
    rounds_list = range(1, args.comm_rounds + 1)
    fig, axes = plt.subplots(1, 3, figsize=(21, 5))
    
    ax = axes[0]
    ax.plot(rounds_list, history["closed_acc"], 'o-', color='#2196F3', 
            markersize=3, linewidth=1.5, label='Val Closed-Acc')
    ax.plot(rounds_list, history["f1"], 'd-', color='#FF9800', 
            markersize=3, linewidth=1, label='Val F1')
    ax.plot(rounds_list, history["val_openset_auroc"], 's-', color='#E91E63', 
            markersize=3, linewidth=1, label='Val OS-AUROC (pseudo)')
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Score")
    ax.set_title("Validation Metrics")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)
    
    ax = axes[1]
    ax.plot(rounds_list, history["rec"], '-', color='#9C27B0', linewidth=1, label='Rec Loss')
    ax.plot(rounds_list, history["proto"], '-', color='#00BCD4', linewidth=1, label='Proto Loss')
    ax.plot(rounds_list, history["mix"], '-', color='#795548', linewidth=1, label='Mixup Loss')
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Loss")
    ax.set_title("Training Losses")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    ax = axes[2]
    ax.plot(rounds_list, history["edl"], '-', color='#3F51B5', linewidth=1, label='EDL Loss')
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Loss")
    ax.set_title("EDL Loss")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    fig.suptitle(f"Training Curves (PU Dataset, {transform_cfg.input_domain}, {args.comm_rounds} rounds)", 
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "training_curve.png", dpi=150)
    plt.close(fig)

    # ================================================================
    # 最终评估
    # ================================================================
    print(f"\n{'='*70}\n最终评估 (轮次 {best_round})\n{'='*70}")
    distribute_global_params(client_models, client_edl_heads, global_encoder_state, global_edl_state)
    m_final = client_models[0].to(device)
    e_final = client_edl_heads[0].to(device)
    
    # 计算阈值
    val_vacs_list, val_labels_list = [], []
    m_final.eval()
    e_final.eval()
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

    # 加载全局测试集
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

    # 开放集评估
    final_result = evaluate_open_set(
        m_final, e_final, global_test_loader, num_known, device,
        final_threshold, per_class_thresholds=per_class_thresholds,
    )
    best_auroc = final_result["auroc"]
    m_final.cpu()
    e_final.cpu()

    # 类别名称
    if task_config is not None and "mapped_class_names" in task_config:
        mapped_names = task_config["mapped_class_names"]
        known_names = [mapped_names.get(str(i), f"C{i}") for i in range(num_known)]
    else:
        known_names = [f'C{i}' for i in range(num_known)]
    cm_labels = known_names + ['Unknown']

    # 保存混淆矩阵
    save_confusion_matrix_plot(
        final_result["cm"], out_dir / "confusion_matrix.png",
        title=f"Confusion Matrix (PU, Round {best_round})", 
        class_names=cm_labels
    )

    # Vacuity 分布
    known_vacs = final_result["vacuities"][final_result["is_known_true"] == 1]
    unknown_vacs = final_result["vacuities"][final_result["is_known_true"] == 0]
    if len(unknown_vacs) > 0:
        save_vacuity_histogram(
            known_vacs, unknown_vacs, final_threshold, 
            out_dir / "vacuity_distribution.png"
        )

    # 阈值诊断
    _kv = final_result["vacuities"][final_result["is_known_true"] == 1]
    _uv = final_result["vacuities"][final_result["is_known_true"] == 0]
    print(f"  [阈值诊断] known_max={_kv.max():.4f}  阈值={final_threshold:.4f}  unknown_min={_uv.min():.4f}")
    if _uv.size > 0 and final_threshold >= _uv.min():
        print("  [警告] 阈值已越过未知类下界，detection 会下降；建议减小 --threshold_margin。")
    if _kv.size > 0 and final_threshold < _kv.max():
        print("  [提示] 阈值低于部分已知样本 vacuity（val->test 漂移），可增大 --threshold_margin。")

    # 打印指标
    print(f"\n  Closed-Acc:        {final_result['closed_acc']:.4f}")
    print(f"  Detection Rate:    {final_result['detection_rate']:.4f}")
    print(f"  AUROC:             {final_result['auroc']:.4f}")
    print(f"  OSCR:              {final_result['oscr']:.4f}")
    print(f"  Macro-F1:          {final_result['macro_f1']:.4f}")
    print(f"  Vacuity 阈值:      {final_result['vacuity_threshold']:.4f}")
    print(f"  每类准确率: {final_result['per_class_acc']}")

    # ================================================================
    # 证据统计与可分性分析
    # ================================================================
    print(f"\n{'='*70}\n分析: EDL 证据统计与特征可分性\n{'='*70}")
    edl_data = collect_edl_outputs(m_final, e_final, global_test_loader, device)
    evidence_stats = compute_evidence_statistics(edl_data, num_known)
    sep_metrics = compute_separability_metrics(
        edl_data, global_prototypes.detach().cpu().numpy(), num_known
    )

    for k, v in evidence_stats.items():
        print(f"  [Evidence] {k}: {v}")
    for k, v in sep_metrics.items():
        print(f"  [Separability] {k}: {v}")

    # 保存可视化
    if args.save_artifacts:
        save_evidence_distribution_plot(edl_data, out_dir / "evidence_distribution.png")
        save_latent_tsne(
            edl_data, num_known, out_dir / "latent_tsne.png",
            max_samples=args.tsne_max_samples, seed=args.seed, 
            class_names=known_names
        )
        plot_class_mean_spectrum(
            str(client_npz_root), args.num_clients, num_known,
            transform_cfg, out_dir / "class_mean_spectrum.png",
            class_names=known_names
        )

    # ================================================================
    # 保存结果
    # ================================================================
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj

    # 证据统计
    with open(out_dir / "evidence_statistics.json", "w", encoding="utf-8") as f:
        json.dump({
            "evidence": evidence_stats, 
            "separability": sep_metrics,
            "transform_config": transform_cfg.to_dict()
        }, f, ensure_ascii=False, indent=2, default=convert)

    # 检查点通用信息
    ckpt_common = {
        "transform_config": transform_cfg.to_dict(),
        "use_encoder_norm": bool(args.use_encoder_norm),
        "input_length": input_length,
        "in_channels": in_channels,
        "num_known": num_known,
    }
    
    # 保存模型
    if args.save_artifacts:
        torch.save({
            "model": client_models[0].state_dict(),
            "edl_head": global_edl_state,
            "global_prototypes": global_prototypes,
            "best_round": best_round, 
            "best_auroc": best_auroc,
            "args": vars(args), 
            **ckpt_common,
        }, out_dir / "global_model.pt")
        
        torch.save({
            "model": best_state["encoder"] if best_state else global_encoder_state,
            "edl_head": best_state["edl"] if best_state else global_edl_state,
            "prototypes": best_state["prototypes"] if best_state else global_prototypes,
            "best_round": best_round, 
            "best_auroc": best_auroc, 
            **ckpt_common,
        }, out_dir / "best_model.pt")
        
        for cid in range(args.num_clients):
            torch.save({
                "model": client_models[cid].state_dict(),
                "edl_head": client_edl_heads[cid].state_dict(),
                "args": vars(args), 
                "local_classes": client_local_classes[cid], 
                **ckpt_common,
            }, out_dir / f"client_{cid}_checkpoint.pt")

    # 汇总指标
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

    print(f"\n{'='*70}")
    print(f"所有结果已保存到: {out_dir}")
    print(f"{'='*70}")
    
    return {
        "closed_acc": final_result["closed_acc"],
        "detection": final_result["detection_rate"],
        "auroc": final_result["auroc"],
        "oscr": final_result["oscr"],
    }


# ============================================================
# 命令行接口
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="PU 数据集联邦开放集训练（超参数调优专用）"
    )

    # 数据（PU 默认配置）
    parser.add_argument("--client_npz_dir", type=str, default="pu_os_task_iii_npz_1024_12k",
                       help="PU任务目录（默认 PU-OS-III）")
    parser.add_argument(
        "--pu_preset", choices=["auto", "pu12_boundary", "pu3_mixed", "legacy"],
        default="auto",
        help="PU超参数预设；auto为任务I/II选择pu12_boundary、任务III选择pu3_mixed",
    )
    parser.add_argument("--num_clients", type=int, default=3)
    parser.add_argument("--num_classes", type=int, default=0)
    parser.add_argument("--out_dir", type=str,
                       default=str(Path(__file__).resolve().parent / "runs_pu" / "tune"))
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, 
                       default="cuda" if torch.cuda.is_available() else "cpu")

    # 输入域（PU 默认频域）
    parser.add_argument("--input_domain", choices=["time", "fft_mag"], default="fft_mag")
    parser.add_argument("--fft_window", choices=["hann", "none"], default="hann")
    parser.add_argument("--fft_remove_dc", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fft_log1p", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fft_normalize", choices=["sample_zscore", "none"], default="none")
    parser.add_argument("--sampling_rate", type=int, default=12000,
                       help="PU数据集采样率（64000 Hz）")

    # 模型
    parser.add_argument("--use_encoder_norm", action="store_true", default=False)
    parser.add_argument("--tsne_max_samples", type=int, default=2000)
    parser.add_argument("--save_artifacts", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument("--hidden_channels", type=int, default=64)
    parser.add_argument("--memory_size", type=int, default=64)

    # 训练
    parser.add_argument("--comm_rounds", type=int, default=None)
    parser.add_argument("--epochs_local", type=int, default=5)
    parser.add_argument("--lr", type=float, default=8e-4)

    # 损失权重
    parser.add_argument("--recon_weight", type=float, default=None)
    parser.add_argument("--proto_weight", type=float, default=None)
    parser.add_argument("--edl_weight", type=float, default=None)

    # EDL
    parser.add_argument("--kl_warmup", type=int, default=20)
    parser.add_argument("--kl_lambda_min", type=float, default=None,
                       help="KL权重衰减最小值（默认由PU预设决定）")
    parser.add_argument("--kl_decay_rounds", type=int, default=40)
    parser.add_argument("--vacuity_percentile", type=float, default=90.0)
    parser.add_argument("--threshold_method", choices=["percentile", "iqr", "evt"],
                       default=None)
    parser.add_argument("--evt_tail_fraction", type=float, default=0.05)
    parser.add_argument("--evt_target_fpr", type=float, default=0.05)
    parser.add_argument("--threshold_margin", type=float, default=None)

    # 原型
    parser.add_argument("--proto_momentum", type=float, default=0.95)

    # Mixup
    parser.add_argument("--mixup_weight", type=float, default=None,
                       help="边界Mixup权重（默认由PU预设决定）")
    parser.add_argument("--mixup_alpha", type=float, default=None)
    parser.add_argument("--mixup_lam_min", type=float, default=0.3)
    parser.add_argument("--mixup_lam_max", type=float, default=0.7)
    parser.add_argument("--mixup_warmup", type=int, default=20)
    parser.add_argument("--mixup_evidence_weight", type=float, default=0.0)

    # 模型选择
    parser.add_argument("--select_metric", choices=["val_acc", "val_openset"],
                       default=None,
                       help="模型选择指标（默认由PU预设决定）")
    parser.add_argument("--select_start_round", type=int, default=None,
                       help="从第几轮开始选择模型（默认由PU预设决定）")

    # 日志
    parser.add_argument("--log_every", type=int, default=0,
                       help="客户端训练日志频率（0=关闭）")

    args = parser.parse_args()
    resolve_pu_preset(args)

    # 打印配置
    print(f"\n{'='*70}")
    print(f"PU 数据集训练配置")
    print(f"{'='*70}")
    print(f"任务目录: {args.client_npz_dir}")
    print(f"PU预设: {args.resolved_pu_preset} (请求={args.pu_preset})")
    print(f"输入域: {args.input_domain} @ {args.sampling_rate} Hz")
    print(f"损失权重: recon={args.recon_weight} proto={args.proto_weight} edl={args.edl_weight}")
    print(f"Mixup: weight={args.mixup_weight} alpha={args.mixup_alpha} warmup={args.mixup_warmup}")
    print(f"模型选择: {args.select_metric} (从第{args.select_start_round}轮开始)")
    print(f"输出目录: {args.out_dir}")
    print(f"{'='*70}\n")

    run_pu_scenario(args)


if __name__ == "__main__":
    main()
