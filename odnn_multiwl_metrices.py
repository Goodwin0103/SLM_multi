from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.io import savemat

from odnn_processing import pad_field_to_layer


# ============================================================
# 工具函数
# ============================================================
def _validate_mode_groups(mode_groups: List[List[int]], num_modes: int) -> None:
    flat = sorted([m for g in mode_groups for m in g])
    if flat != list(range(num_modes)):
        raise ValueError(
            f"mode_groups must cover 0..{num_modes-1} without repetition, "
            f"got groups={mode_groups}"
        )


def _mode_to_group_map(mode_groups: List[List[int]]) -> Dict[int, int]:
    return {m: g for g, ms in enumerate(mode_groups) for m in ms}


def _l2_normalize_rows_np(A: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(A, axis=1, keepdims=True)
    return A / (n + eps)


def calculate_joint_channel_metrics(
    energy_matrix_full: np.ndarray,
    mode_groups: Optional[List[List[int]]] = None,
) -> Dict[str, Any]:
    """Per-input joint-ROI isolation and maximum single-port crosstalk.

    Input shape is (input_mode, input_wavelength, output_wavelength, output_mode).
    Grouped modes share one physical ROI; each distinct ROI is counted once.
    Means are arithmetic means of per-channel dB values.
    """
    power = np.asarray(energy_matrix_full, dtype=np.float64)
    if power.ndim != 4 or power.shape[0] != power.shape[3] or power.shape[1] != power.shape[2]:
        raise ValueError("energy_matrix_full must have shape (M, L, L, M)")
    if np.any(power < 0) or not np.all(np.isfinite(power)):
        raise ValueError("ROI powers must be finite and nonnegative")
    M, L = power.shape[:2]
    if mode_groups is not None:
        _validate_mode_groups(mode_groups, M)
        representative_modes = [group[0] for group in mode_groups]
        target_modes = _mode_to_group_map(mode_groups)
    else:
        representative_modes = list(range(M))
        target_modes = {m: m for m in range(M)}

    # Columns follow (ROI mode/group, ROI wavelength).
    rows = power[:, :, :, representative_modes].transpose(0, 1, 3, 2).reshape(M * L, -1)
    target_columns = np.array([target_modes[m] * L + l for m in range(M) for l in range(L)])
    indices = np.arange(M * L)
    target = rows[indices, target_columns]
    wrong = rows.copy()
    wrong[indices, target_columns] = 0.0
    wrong_total = wrong.sum(axis=1)
    wrong_max = wrong.max(axis=1)
    # Zero leakage has an exact, meaningful infinite dB limit.
    with np.errstate(divide="ignore", invalid="ignore"):
        joint = 10 * np.log10(target / wrong_total)
        ct = 10 * np.log10(wrong_max / target)
    if np.any(target == 0):
        raise ValueError("At least one target ROI has zero power; channel metrics are undefined")
    return {
        "joint_isolation_db": joint.reshape(M, L),
        "joint_isolation_db_mean": float(np.mean(joint)),
        "maximum_port_ct_db": ct.reshape(M, L),
        "maximum_port_ct_db_mean": float(np.mean(ct)),
        "maximum_port_ct_db_worst": float(np.max(ct)),
        "maximum_port_ct_worst_channel": np.unravel_index(int(np.argmax(ct)), (M, L)),
        "joint_roi_count": rows.shape[1],
    }


# ============================================================
# 核心：多波长综合 Metrics (Group-Aware 就地修复)
# ============================================================
@torch.no_grad()
def evaluate_multiwl_comprehensive_metrics(
    model: nn.Module,
    evaluation_regions: Sequence[Tuple[int, int, int, int]],
    *,
    detect_radius: int,
    device: torch.device,
    num_modes: int,
    num_wavelengths: int,
    wavelengths_m: np.ndarray,
    mmf_modes: torch.Tensor,             # (M, H_field, W_field) complex
    layer_size: int,
    mode_groups: Optional[List[List[int]]] = None,   # ★ 新增
) -> Dict[str, Any]:
    """
    多波长综合评估。

    evaluation_regions 索引约定: regions[mode_k * L + wl_idx]

    参数
    ----
    mode_groups : Optional[List[List[int]]]
        - None (默认) → per-mode 视角, 与旧版完全等价
        - 给定       → group-aware, 修正同 ROI 重复计数问题
          e.g. [[0], [1,2], [3,4,5]] 表示 6 个 mode 分成 3 组
    """
    model.eval()
    L = int(num_wavelengths)
    M = int(num_modes)
    eps = 1e-12
    r_eff = max(1, int(detect_radius))

    # ---- mode_groups 处理 ----
    use_group = mode_groups is not None
    if use_group:
        _validate_mode_groups(mode_groups, M)
        G = len(mode_groups)
        mode_to_group = _mode_to_group_map(mode_groups)
        rep_mode = [g[0] for g in mode_groups]        # 每个 group 的代表 mode
        # 求和/评估时用到的"唯一物理 ROI" mode 索引集合
        unique_roi_modes = rep_mode                    # length G
    else:
        G = M
        mode_to_group = None
        rep_mode = list(range(M))
        unique_roi_modes = list(range(M))              # length M

    # ---- 预计算 ROI 圆形 mask ----
    def _build_circle_mask(x0, x1, y0, y1, radius):
        hh = y1 - y0
        ww = x1 - x0
        yy, xx = np.ogrid[:hh, :ww]
        cy = (hh - 1) / 2.0
        cx = (ww - 1) / 2.0
        return (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2

    roi_masks = []
    for reg in evaluation_regions:
        x0, x1, y0, y1 = reg
        roi_masks.append(_build_circle_mask(x0, x1, y0, y1, r_eff))

    # ---- E_full[m_in, l_out, l_roi, m_roi] ----
    energy_matrix_full = np.zeros((M, L, L, M), dtype=np.float64)
    total_energy_output = np.zeros((M, L), dtype=np.float64)
    input_energy = np.zeros(M, dtype=np.float64)

    for m_idx in range(M):
        mode_field = mmf_modes[m_idx].to(device=device, dtype=torch.complex64)
        padded = pad_field_to_layer(mode_field, layer_size)
        x = padded[None, None, ...].repeat(1, L, 1, 1).contiguous()
        input_energy[m_idx] = float((x[0, 0].abs() ** 2).sum().item())

        I_blhw = model(x)
        I_lhw = I_blhw[0].detach().cpu().numpy().astype(np.float64)

        for l_out in range(L):
            I_hw = I_lhw[l_out]
            total_energy_output[m_idx, l_out] = float(I_hw.sum())
            for l_roi in range(L):
                for j in range(M):
                    roi_idx = j * L + l_roi
                    x0, x1, y0, y1 = evaluation_regions[roi_idx]
                    patch = I_hw[y0:y1, x0:x1]
                    mask = roi_masks[roi_idx]
                    h_use = min(patch.shape[0], mask.shape[0])
                    w_use = min(patch.shape[1], mask.shape[1])
                    energy_matrix_full[m_idx, l_out, l_roi, j] = float(
                        patch[:h_use, :w_use][mask[:h_use, :w_use]].sum()
                    )

    # ================================================================
    # ★ 关键辅助:构造"逻辑等效"的 per-slot 能量视图
    #   如果 use_group=True, 把 m_roi 折叠到 rep_mode 上, 让下面所有
    #   公式都可以像原来那样"扫过 M 个 slot", 只是这时 M 个 slot 只映射
    #   到 G 个物理 ROI (其余是复制).
    #   但为了避免重复计数, 我们直接构造只包含 G 个 unique slot 的
    #   energy_view (M, L, L, G) / energy_view_same_l (M, L, G)
    # ================================================================
    if use_group:
        # (M, L, L, G): 只取 rep_mode 对应列
        energy_view_full = energy_matrix_full[:, :, :, rep_mode]   # (M, L, L, G)
    else:
        energy_view_full = energy_matrix_full                       # (M, L, L, M)
    # energy_view_same_l[m, l, k] = E[m, l, l, k]   k∈{0..K-1}, K=G or M
    K = G if use_group else M
    energy_view = np.zeros((M, L, K), dtype=np.float64)
    for m in range(M):
        for l in range(L):
            energy_view[m, l, :] = energy_view_full[m, l, l, :]

    # 兼容原字段 (per-mode 视角的 energy_matrix, 用于旧下游代码)
    energy_matrix = np.zeros((M, L, M), dtype=np.float64)
    for m in range(M):
        for l in range(L):
            energy_matrix[m, l, :] = energy_matrix_full[m, l, l, :]

    # ================================================================
    # 1. Mode / Group Isolation (same-λ)
    #    signal = E[m, l, l, target]
    #    noise  = Σ_{k ≠ target} E_view[m, l, k]     ← 折叠后不会重复计数
    # ================================================================
    mode_isolation_db = np.zeros((M, L), dtype=np.float64)
    for m in range(M):
        target_slot = mode_to_group[m] if use_group else m
        for l in range(L):
            signal = energy_view[m, l, target_slot]
            noise = energy_view[m, l, :].sum() - signal
            mode_isolation_db[m, l] = 10.0 * np.log10(max(signal, eps) / max(noise, eps))
    mode_isolation_db_mean = float(np.mean(mode_isolation_db))
    mode_isolation_db_per_wl = np.mean(mode_isolation_db, axis=0)

    # ================================================================
    # 2. Wavelength Isolation  (★ 就是你截图里被拉低的那个)
    #    signal = E[m, l_out, l_out, target]
    #    noise  = Σ_{l_roi ≠ l_out} Σ_{k} E_view[m, l_out, l_roi, k]
    #    在 group 模式下 k 只扫过 G 个 rep_mode → 每个物理 ROI 只数一次
    # ================================================================
    wavelength_isolation_db = np.zeros((M, L), dtype=np.float64)
    for m in range(M):
        target_slot = mode_to_group[m] if use_group else m
        for l_out in range(L):
            signal = energy_view_full[m, l_out, l_out, target_slot]
            if L == 1:
                wavelength_isolation_db[m, l_out] = float('inf')
                continue
            noise = 0.0
            for l_roi in range(L):
                if l_roi == l_out:
                    continue
                for k in range(K):
                    noise += energy_view_full[m, l_out, l_roi, k]
            wavelength_isolation_db[m, l_out] = (
                10.0 * np.log10(max(signal, eps) / max(noise, eps))
            )

    finite_mask = np.isfinite(wavelength_isolation_db)
    wavelength_isolation_db_mean = (
        float(np.mean(wavelength_isolation_db[finite_mask]))
        if np.any(finite_mask) else float('inf')
    )
    wavelength_isolation_db_per_mode = np.array([
        float(np.mean(wavelength_isolation_db[m][np.isfinite(wavelength_isolation_db[m])]))
        if np.any(np.isfinite(wavelength_isolation_db[m])) else float('inf')
        for m in range(M)
    ], dtype=np.float64)

    # ================================================================
    # 3. Target / All ROI (per input mode)
    #    target = Σ_l E_view_full[m, l, l, target_slot]
    #    all    = Σ_{l_out, l_roi, k} E_view_full[m, l_out, l_roi, k]
    # ================================================================
    target_all_roi_ratio = np.zeros(M, dtype=np.float64)
    for m in range(M):
        target_slot = mode_to_group[m] if use_group else m
        target_sum = sum(energy_view_full[m, l, l, target_slot] for l in range(L))
        all_sum = float(energy_view_full[m, :, :, :].sum())
        target_all_roi_ratio[m] = target_sum / max(all_sum, eps)
    target_all_roi_ratio_mean = float(np.mean(target_all_roi_ratio))
    target_all_roi_db = np.zeros(M, dtype=np.float64)
    for m in range(M):
        r_clip = np.clip(target_all_roi_ratio[m], eps, 1.0 - eps)
        target_all_roi_db[m] = 10.0 * np.log10(r_clip / (1.0 - r_clip))

    joint_metrics = calculate_joint_channel_metrics(energy_matrix_full, mode_groups)

    # ================================================================
    # 4. Crosstalk matrices
    #    (a) same-λ crosstalk : (L, K, K)  ← K=G in group mode, else M
    #        行=source (input) slot, 列=ROI slot
    #    (b) wavelength crosstalk (per input mode): (M, L, L)
    # ================================================================
    if use_group:
        # 把源 mode 也折叠到 group: 同 group 的 source mode 能量相加
        # 然后按行归一化
        crosstalk_matrix_per_wl = np.zeros((L, G, G), dtype=np.float64)
        for l in range(L):
            for src_g in range(G):
                row = np.zeros(G, dtype=np.float64)
                for m_src in mode_groups[src_g]:
                    row += energy_view[m_src, l, :]           # (G,)
                s = row.sum()
                if s > eps:
                    crosstalk_matrix_per_wl[l, src_g, :] = row / s
    else:
        crosstalk_matrix_per_wl = np.zeros((L, M, M), dtype=np.float64)
        for l in range(L):
            for m in range(M):
                row_sum = energy_matrix[m, l, :].sum()
                if row_sum > eps:
                    crosstalk_matrix_per_wl[l, m, :] = energy_matrix[m, l, :] / row_sum

    # 波长 crosstalk 每个 input mode 一份 (不受 group 影响)
    crosstalk_matrix_wl = np.zeros((M, L, L), dtype=np.float64)
    for m in range(M):
        target_slot = mode_to_group[m] if use_group else m
        for s in range(L):
            row_energies = np.array([
                energy_view_full[m, s, t, target_slot] for t in range(L)
            ], dtype=np.float64)
            row_sum = row_energies.sum()
            if row_sum > eps:
                crosstalk_matrix_wl[m, s, :] = row_energies / row_sum

    # ================================================================
    # 5. Insertion Loss (与 group 无关)
    # ================================================================
    output_total_per_mode = total_energy_output.sum(axis=1)
    il_ratio = output_total_per_mode / np.clip(input_energy * L, eps, None)
    insertion_loss_db = -10.0 * np.log10(np.clip(il_ratio, eps, None))
    insertion_loss_db_mean = float(np.mean(insertion_loss_db))

    # ================================================================
    # 6. SNR: 分子换成 target slot 上的能量
    # ================================================================
    snr_db = np.zeros((M, L), dtype=np.float64)
    for m in range(M):
        target_slot = mode_to_group[m] if use_group else m
        for l in range(L):
            signal = energy_view[m, l, target_slot]
            total = total_energy_output[m, l]
            noise = max(total - signal, eps)
            snr_db[m, l] = 10.0 * np.log10(max(signal / noise, eps))
    snr_db_mean = float(np.mean(snr_db))

    # ================================================================
    # 7. Throughput
    # ================================================================
    throughput_per_mode = output_total_per_mode / np.clip(input_energy * L, eps, None)

    # ================================================================
    # 打印
    # ================================================================
    wls_nm = wavelengths_m * 1e9
    print("\n" + "=" * 80)
    print("📊 Multi-Wavelength Comprehensive Metrics"
          + ("  [GROUP-AWARE]" if use_group else "  [per-mode]"))
    if use_group:
        print(f"  mode_groups = {mode_groups}  (G={G})")
    print("=" * 80)

    label_iso = "Group Isolation" if use_group else "Mode Isolation"
    print(f"\n{'='*40} {label_iso} {'='*40}")
    print(f"  Mean: {mode_isolation_db_mean:.2f} dB")
    for l in range(L):
        print(f"    λ={wls_nm[l]:.1f} nm: {mode_isolation_db_per_wl[l]:.2f} dB")

    print(f"\n{'='*40} Wavelength Isolation {'='*40}")
    print(f"  Mean: {wavelength_isolation_db_mean:.2f} dB")
    for m in range(M):
        print(f"    Mode {m+1}: {wavelength_isolation_db_per_mode[m]:.2f} dB")

    print(f"\n{'='*40} Target / All ROI {'='*40}")
    print(f"  Mean ratio: {target_all_roi_ratio_mean:.4f}")
    for m in range(M):
        print(f"    Mode {m+1}: {target_all_roi_ratio[m]:.4f} ({target_all_roi_db[m]:.2f} dB)")

    print(f"\n{'='*40} Insertion Loss {'='*40}")
    print(f"  Mean IL: {insertion_loss_db_mean:.2f} dB")

    print(f"\n{'='*40} Joint ROI Metrics {'='*40}")
    print(f"  Joint isolation (mean of channel dB): {joint_metrics['joint_isolation_db_mean']:.2f} dB")
    print(f"  Maximum-port CT (mean of channel dB): {joint_metrics['maximum_port_ct_db_mean']:.2f} dB")
    print(f"  Worst-channel CT: {joint_metrics['maximum_port_ct_db_worst']:.2f} dB")
    print(f"  Worst input (mode, wavelength index): {joint_metrics['maximum_port_ct_worst_channel']}")

    print(f"\n{'='*40} SNR {'='*40}")
    print(f"  Mean SNR: {snr_db_mean:.2f} dB")

    print(f"\n{'='*40} Throughput {'='*40}")
    print(f"  Mean: {float(throughput_per_mode.mean()):.4f}")
    print("=" * 80 + "\n")

    result: Dict[str, Any] = {
        **joint_metrics,
        "mode_isolation_db": mode_isolation_db,
        "mode_isolation_db_mean": mode_isolation_db_mean,
        "mode_isolation_db_per_wl": mode_isolation_db_per_wl,
        "wavelength_isolation_db": wavelength_isolation_db,
        "wavelength_isolation_db_mean": wavelength_isolation_db_mean,
        "wavelength_isolation_db_per_mode": wavelength_isolation_db_per_mode,
        "target_all_roi_ratio": target_all_roi_ratio,
        "target_all_roi_ratio_mean": target_all_roi_ratio_mean,
        "target_all_roi_db": target_all_roi_db,
        "crosstalk_matrix_per_wl": crosstalk_matrix_per_wl,   # shape (L,G,G) or (L,M,M)
        "crosstalk_matrix_wl": crosstalk_matrix_wl,
        "insertion_loss_db": insertion_loss_db,
        "insertion_loss_db_mean": insertion_loss_db_mean,
        "snr_db": snr_db,
        "snr_db_mean": snr_db_mean,
        "throughput_per_mode": throughput_per_mode,
        "energy_matrix": energy_matrix,
        "energy_matrix_full": energy_matrix_full,
        "total_energy_output": total_energy_output,
        "input_energy": input_energy,
        "wavelengths_m": np.asarray(wavelengths_m, dtype=np.float64),
        "is_group_aware": bool(use_group),
    }
    if use_group:
        result.update({
            "mode_groups": mode_groups,
            "num_groups": G,
            # 便捷别名, 方便下游脚本使用
            "group_isolation_db":        mode_isolation_db,
            "group_isolation_db_mean":   mode_isolation_db_mean,
            "group_isolation_db_per_wl": mode_isolation_db_per_wl,
            "group_crosstalk_matrix":    crosstalk_matrix_per_wl,   # (L, G, G)
        })
    return result


# ============================================================
# 可视化 & .mat
# ============================================================
def plot_and_save_multiwl_metrics(
    metrics: Dict[str, Any],
    *,
    output_dir: Path,
    tag: str,
    num_modes: int,
    num_wavelengths: int,
) -> Dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    wls_nm = metrics["wavelengths_m"] * 1e9
    M = num_modes
    L = num_wavelengths
    saved_paths: Dict[str, str] = {}
    is_group = bool(metrics.get("is_group_aware", False))
    mode_groups = metrics.get("mode_groups", None)
    G = metrics.get("num_groups", M)

    # ---- 1. Mode/Group Isolation Heatmap ----
    iso_title = "Group Isolation" if is_group else "Mode Isolation"
    fig, ax = plt.subplots(figsize=(max(6, L * 1.5), max(4, M * 0.8)))
    im = ax.imshow(metrics["mode_isolation_db"], cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(L))
    ax.set_xticklabels([f"{wls_nm[l]:.1f}" for l in range(L)], rotation=45)
    ax.set_yticks(range(M))
    if is_group:
        m2g = _mode_to_group_map(mode_groups)
        ax.set_yticklabels([f"M{m+1}→G{m2g[m]+1}" for m in range(M)])
    else:
        ax.set_yticklabels([f"Mode {m+1}" for m in range(M)])
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Input Mode")
    ax.set_title(f"{iso_title} (dB) | mean={metrics['mode_isolation_db_mean']:.2f} dB")
    for m in range(M):
        for l in range(L):
            val = metrics["mode_isolation_db"][m, l]
            color = "white" if abs(val) > 10 else "black"
            ax.text(l, m, f"{val:.1f}", ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(im, ax=ax, label="dB")
    fig.tight_layout()
    fname = "group_isolation_heatmap" if is_group else "mode_isolation_heatmap"
    p = output_dir / f"{fname}_{tag}.png"
    fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    saved_paths["mode_isolation_fig"] = str(p)

    # ---- 2. Wavelength Isolation Heatmap ----
    wl_iso = metrics["wavelength_isolation_db"].copy()
    wl_iso_clipped = np.clip(wl_iso, -30, 30)
    fig, ax = plt.subplots(figsize=(max(6, L * 1.5), max(4, M * 0.8)))
    im = ax.imshow(wl_iso_clipped, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(L))
    ax.set_xticklabels([f"{wls_nm[l]:.1f}" for l in range(L)], rotation=45)
    ax.set_yticks(range(M))
    ax.set_yticklabels([f"Mode {m+1}" for m in range(M)])
    ax.set_xlabel("Target Wavelength (nm)")
    ax.set_ylabel("Input Mode")
    ax.set_title(f"Wavelength Isolation (dB) | mean={metrics['wavelength_isolation_db_mean']:.2f} dB"
                 + ("  [group-aware denom]" if is_group else ""))
    for m in range(M):
        for l in range(L):
            val = wl_iso[m, l]
            txt = f"{val:.1f}" if np.isfinite(val) else "∞"
            color = "white" if abs(wl_iso_clipped[m, l]) > 10 else "black"
            ax.text(l, m, txt, ha="center", va="center", color=color, fontsize=9)
    fig.colorbar(im, ax=ax, label="dB")
    fig.tight_layout()
    p = output_dir / f"wavelength_isolation_heatmap_{tag}.png"
    fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    saved_paths["wavelength_isolation_fig"] = str(p)

    # ---- Joint isolation and maximum-port CT ----
    joint = np.asarray(metrics["joint_isolation_db"])
    maximum_ct = np.asarray(metrics["maximum_port_ct_db"])
    worst_mode, worst_wl = metrics["maximum_port_ct_worst_channel"]
    fig, axes = plt.subplots(1, 2, figsize=(max(12, L * 2.5), max(4.5, M * 0.75)))
    for ax, values, cmap, title, label in (
        (axes[0], joint, "RdYlGn", "Joint Isolation", "dB (higher is better)"),
        (axes[1], maximum_ct, "RdYlGn_r", "Maximum-Port CT", "dB (lower is better)"),
    ):
        im = ax.imshow(values, cmap=cmap, aspect="auto")
        ax.set_xticks(range(L)); ax.set_xticklabels([f"{w:.0f}" for w in wls_nm], rotation=45)
        ax.set_yticks(range(M)); ax.set_yticklabels([f"Mode {m+1}" for m in range(M)])
        ax.set_xlabel("Input wavelength (nm)"); ax.set_ylabel("Input mode")
        ax.set_title(title)
        for m in range(M):
            for l in range(L):
                ax.text(l, m, f"{values[m,l]:.1f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im, ax=ax, label=label, fraction=0.046, pad=0.04)
    axes[0].set_title(f"Joint Isolation | mean={metrics['joint_isolation_db_mean']:.2f} dB")
    axes[1].set_title(
        f"Maximum-Port CT | mean={metrics['maximum_port_ct_db_mean']:.2f} dB, "
        f"worst={metrics['maximum_port_ct_db_worst']:.2f} dB"
    )
    axes[1].scatter([worst_wl], [worst_mode], marker="s", s=180, facecolors="none",
                    edgecolors="cyan", linewidths=2.0, label="Worst channel")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    p = output_dir / f"joint_isolation_and_maximum_port_ct_{tag}.png"
    fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    saved_paths["joint_ct_fig"] = str(p)

    # ---- 3. Crosstalk heatmap (per λ) ----
    crosstalk_dir = output_dir / "crosstalk_heatmaps"
    crosstalk_dir.mkdir(parents=True, exist_ok=True)
    ct_mat = metrics["crosstalk_matrix_per_wl"]   # (L, K, K)  K=G or M
    K = ct_mat.shape[1]
    xlab = "ROI group" if is_group else "ROI mode"
    ylab = "Source group" if is_group else "Input mode"
    for l in range(L):
        M_ct = ct_mat[l]
        M_db = 10.0 * np.log10(np.clip(M_ct, 1e-6, None))
        fig_ct, axes_ct = plt.subplots(1, 2, figsize=(11, 4.5))
        im0 = axes_ct[0].imshow(M_ct, cmap="viridis", vmin=0, vmax=1)
        axes_ct[0].set_title(f"{'Group' if is_group else 'Mode'} Crosstalk (linear)\n"
                             f"λ={wls_nm[l]:.1f} nm")
        axes_ct[0].set_xlabel(xlab); axes_ct[0].set_ylabel(ylab)
        fig_ct.colorbar(im0, ax=axes_ct[0], fraction=0.046, pad=0.04)
        for r in range(K):
            for c in range(K):
                axes_ct[0].text(c, r, f"{M_ct[r,c]:.2f}", ha="center", va="center",
                                color="white" if M_ct[r,c] < 0.5 else "black", fontsize=8)
        im1 = axes_ct[1].imshow(M_db, cmap="magma", vmin=-30, vmax=0)
        axes_ct[1].set_title(f"{'Group' if is_group else 'Mode'} Crosstalk (dB)\n"
                             f"λ={wls_nm[l]:.1f} nm")
        axes_ct[1].set_xlabel(xlab); axes_ct[1].set_ylabel(ylab)
        fig_ct.colorbar(im1, ax=axes_ct[1], fraction=0.046, pad=0.04)
        for r in range(K):
            for c in range(K):
                axes_ct[1].text(c, r, f"{M_db[r,c]:.0f}", ha="center", va="center",
                                color="white" if M_db[r,c] < -15 else "black", fontsize=8)
        if is_group and mode_groups is not None:
            tick_labels = [f"G{g+1}\n[{','.join(str(m+1) for m in mode_groups[g])}]"
                           for g in range(G)]
            for ax_ in axes_ct:
                ax_.set_xticks(range(G)); ax_.set_yticks(range(G))
                ax_.set_xticklabels(tick_labels, fontsize=7)
                ax_.set_yticklabels(tick_labels, fontsize=7)
        fig_ct.tight_layout()
        ct_path = crosstalk_dir / f"crosstalk_wl{l:02d}_{wls_nm[l]:.1f}nm_{tag}.png"
        fig_ct.savefig(ct_path, dpi=300, bbox_inches="tight"); plt.close(fig_ct)
    saved_paths["crosstalk_dir"] = str(crosstalk_dir)

    # ---- 4. Target/All ROI bar ----
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(M)
    ax.bar(x, metrics["target_all_roi_ratio"], color="tab:blue", alpha=0.8)
    ax.set_xticks(x)
    if is_group:
        m2g = _mode_to_group_map(mode_groups)
        ax.set_xticklabels([f"M{m+1}→G{m2g[m]+1}" for m in range(M)])
    else:
        ax.set_xticklabels([f"Mode {m+1}" for m in range(M)])
    ax.set_ylabel("Target / All ROI Ratio")
    ax.set_title(f"Target vs All ROI Energy Ratio | mean={metrics['target_all_roi_ratio_mean']:.4f}"
                 + ("  [group-aware]" if is_group else ""))
    ax.set_ylim(0, 1.05)
    ax.axhline(metrics["target_all_roi_ratio_mean"], color="red", linestyle="--",
               label=f"mean={metrics['target_all_roi_ratio_mean']:.4f}")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p = output_dir / f"target_all_roi_bar_{tag}.png"
    fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    saved_paths["target_all_roi_fig"] = str(p)

    # ---- 5. Summary: IL / SNR / Throughput ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].bar(range(M), metrics["insertion_loss_db"], color="tab:green", alpha=0.8)
    axes[0].set_xticks(range(M)); axes[0].set_xticklabels([f"M{m+1}" for m in range(M)])
    axes[0].set_ylabel("IL (dB)")
    axes[0].set_title(f"Insertion Loss | mean={metrics['insertion_loss_db_mean']:.2f} dB")
    axes[0].grid(axis="y", alpha=0.3)

    im_snr = axes[1].imshow(metrics["snr_db"], cmap="YlOrRd", aspect="auto")
    axes[1].set_xticks(range(L))
    axes[1].set_xticklabels([f"{wls_nm[l]:.0f}" for l in range(L)], fontsize=8)
    axes[1].set_yticks(range(M))
    axes[1].set_yticklabels([f"M{m+1}" for m in range(M)])
    axes[1].set_title(f"SNR (dB) | mean={metrics['snr_db_mean']:.2f} dB")
    fig.colorbar(im_snr, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].bar(range(M), metrics["throughput_per_mode"], color="tab:purple", alpha=0.8)
    axes[2].set_xticks(range(M)); axes[2].set_xticklabels([f"M{m+1}" for m in range(M)])
    axes[2].set_ylabel("Throughput (E_out/E_in)")
    axes[2].set_title(f"Throughput | mean={float(metrics['throughput_per_mode'].mean()):.4f}")
    axes[2].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    p = output_dir / f"summary_metrics_{tag}.png"
    fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    saved_paths["summary_fig"] = str(p)

    # ---- 6. Save .mat ----
    mat_path = output_dir / f"multiwl_metrics_{tag}.mat"
    mat_dict = {
        "wavelengths_nm": wls_nm,
        "wavelengths_m": metrics["wavelengths_m"],
        "num_modes": np.array([M], dtype=np.int32),
        "num_wavelengths": np.array([L], dtype=np.int32),
        "is_group_aware": np.array([int(is_group)], dtype=np.int32),
        "mode_isolation_db": metrics["mode_isolation_db"],
        "mode_isolation_db_mean": np.array([metrics["mode_isolation_db_mean"]]),
        "mode_isolation_db_per_wl": metrics["mode_isolation_db_per_wl"],
        "wavelength_isolation_db": np.where(
            np.isfinite(metrics["wavelength_isolation_db"]),
            metrics["wavelength_isolation_db"], 999.0
        ),
        "wavelength_isolation_db_mean": np.array([metrics["wavelength_isolation_db_mean"]]),
        "wavelength_isolation_db_per_mode": metrics["wavelength_isolation_db_per_mode"],
        "target_all_roi_ratio": metrics["target_all_roi_ratio"],
        "target_all_roi_ratio_mean": np.array([metrics["target_all_roi_ratio_mean"]]),
        "target_all_roi_db": metrics["target_all_roi_db"],
        "joint_isolation_db": metrics["joint_isolation_db"],
        "joint_isolation_db_mean": np.array([metrics["joint_isolation_db_mean"]]),
        "maximum_port_ct_db": metrics["maximum_port_ct_db"],
        "maximum_port_ct_db_mean": np.array([metrics["maximum_port_ct_db_mean"]]),
        "maximum_port_ct_db_worst": np.array([metrics["maximum_port_ct_db_worst"]]),
        "maximum_port_ct_worst_channel": np.array(metrics["maximum_port_ct_worst_channel"], dtype=np.int32),
        "joint_roi_count": np.array([metrics["joint_roi_count"]], dtype=np.int32),
        "crosstalk_matrix_per_wl": metrics["crosstalk_matrix_per_wl"],
        "crosstalk_matrix_wl": metrics["crosstalk_matrix_wl"],
        "insertion_loss_db": metrics["insertion_loss_db"],
        "insertion_loss_db_mean": np.array([metrics["insertion_loss_db_mean"]]),
        "snr_db": metrics["snr_db"],
        "snr_db_mean": np.array([metrics["snr_db_mean"]]),
        "throughput_per_mode": metrics["throughput_per_mode"],
        "energy_matrix": metrics["energy_matrix"],
        "energy_matrix_full": metrics["energy_matrix_full"],
        "total_energy_output": metrics["total_energy_output"],
        "input_energy": metrics["input_energy"],
    }
    if is_group:
        mat_dict.update({
            "mode_groups_flat":  np.array([m for g in mode_groups for m in g], dtype=np.int32),
            "mode_groups_sizes": np.array([len(g) for g in mode_groups], dtype=np.int32),
            "num_groups":        np.array([G], dtype=np.int32),
            "group_isolation_db":        metrics["group_isolation_db"],
            "group_isolation_db_mean":   np.array([metrics["group_isolation_db_mean"]]),
            "group_isolation_db_per_wl": metrics["group_isolation_db_per_wl"],
            "group_crosstalk_matrix":    metrics["group_crosstalk_matrix"],
        })
    savemat(str(mat_path), mat_dict)
    saved_paths["mat_path"] = str(mat_path)

    print(f"✔ MultiWL metrics figures saved -> {output_dir}")
    print(f"✔ MultiWL metrics data (.mat) -> {mat_path}")
    return saved_paths


# ============================================================
# 振幅误差评估 (Group-Aware)
# ============================================================
@torch.no_grad()
def evaluate_amplitude_error_multiwl(
    model: nn.Module,
    test_dataset,                       # TensorDataset: (image, label_img, amp)
    evaluation_regions: Sequence[Tuple[int, int, int, int]],
    *,
    device: torch.device,
    num_modes: int,
    num_wavelengths: int,
    batch_size: int = 16,
    mode_groups: Optional[List[List[int]]] = None,   # ★ 新增
) -> Dict[str, Any]:
    """
    振幅权重误差评估。

    - mode_groups=None → 每个 mode 独立 ROI (旧行为)
    - mode_groups 给定 → 每个 group 用代表 mode 的 ROI, 真值 amp 用 sqrt(Σ aᵢ²) 聚合,
                        pred_amp / true_amp shape = (N, L, G) / (N, G)
    """
    from torch.utils.data import DataLoader

    model.eval()
    M = int(num_modes)
    L = int(num_wavelengths)

    use_group = mode_groups is not None
    if use_group:
        _validate_mode_groups(mode_groups, M)
        G = len(mode_groups)
        rep_mode = [g[0] for g in mode_groups]
    else:
        G = M
        rep_mode = list(range(M))

    loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    pred_amp_list = []
    true_amp_list_mode = []

    for batch in loader:
        x, _label_img, amp_true = batch
        x = x.to(device=device, dtype=torch.complex64, non_blocking=True)
        if x.dim() == 3:
            x = x.unsqueeze(1)
        xin = x.repeat(1, L, 1, 1).contiguous()
        I = model(xin)
        I_np = I.detach().cpu().numpy().astype(np.float64)

        B = I_np.shape[0]
        pred_amp_batch = np.zeros((B, L, G), dtype=np.float64)
        for b in range(B):
            for l in range(L):
                ws = []
                for g_idx in range(G):
                    k = rep_mode[g_idx]
                    x0, x1, y0, y1 = evaluation_regions[k * L + l]
                    intensity = float(I_np[b, l, y0:y1, x0:x1].mean())
                    ws.append(np.sqrt(max(intensity, 0.0)))
                w = np.asarray(ws, dtype=np.float64)
                n = np.linalg.norm(w)
                if n > 0:
                    w = w / n
                pred_amp_batch[b, l, :] = w

        pred_amp_list.append(pred_amp_batch)
        true_amp_list_mode.append(amp_true.detach().cpu().numpy().astype(np.float64))

    pred_amp_all = np.concatenate(pred_amp_list, axis=0)         # (N, L, G)
    true_amp_all_mode = np.concatenate(true_amp_list_mode, axis=0)  # (N, M)

    if use_group:
        true_amp_all = np.stack([
            np.sqrt(np.sum(true_amp_all_mode[:, ms] ** 2, axis=1))
            for ms in mode_groups
        ], axis=1)                                                # (N, G)
    else:
        true_amp_all = true_amp_all_mode                          # (N, M)

    true_amp_all = _l2_normalize_rows_np(true_amp_all)

    diff = np.abs(pred_amp_all - true_amp_all[:, None, :])        # (N, L, G)
    amp_err_per_sample_wl = diff.mean(axis=2)                     # (N, L)
    amp_err_per_wl = amp_err_per_sample_wl.mean(axis=0)           # (L,)
    amp_err_mean = float(amp_err_per_wl.mean())

    print(f"\n{'='*40} Amplitude Weight Error {'='*40}")
    print(f"  Mode-group aware: {use_group}"
          + (f"  (G={G}, groups={mode_groups})" if use_group else ""))
    print(f"  Mean |Δamp|: {amp_err_mean:.6f}")
    for l in range(L):
        print(f"    λ index {l}: {amp_err_per_wl[l]:.6f}")

    return {
        "amp_err_per_wl":        amp_err_per_wl,
        "amp_err_mean":          amp_err_mean,
        "amp_err_per_sample_wl": amp_err_per_sample_wl,
        "pred_amp_all":          pred_amp_all,
        "true_amp_all":          true_amp_all,
        "mode_groups":           mode_groups,
        "is_group_aware":        use_group,
    }
