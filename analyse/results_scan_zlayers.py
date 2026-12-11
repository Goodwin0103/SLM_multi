"""
z_layers ablation scan across 3 wavelengths.
Purpose: quantitatively verify that D2NN performance scales with
Fresnel number F = a^2 / (λ·z), not just with z alone.

Output:
  - Mode Iso / SNR / IL vs. z_layers  (3 curves per wavelength)
  - Mode Iso vs. Fresnel number F     (collapse plot: should merge!)
  - Nyquist sampling safety report
"""
import argparse
import json
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

import numpy as np
import torch
from scipy.io import savemat
from torch.utils.data import TensorDataset

from ODNN_functions import generate_complex_weights, generate_fields_ts
from odnn_io import load_complex_modes_from_mat
from odnn_multiwl_model import D2NNModelMultiWL
from odnn_training_io import train_multiwl_staged
from odnn_multiwl_metrices import evaluate_multiwl_comprehensive_metrics
from odnn_processing import pad_field_to_layer

# ==================================================================
# ★ 消融实验参数
# ==================================================================
# ---- z_layers 扫描点 (μm) ----
Z_LAYERS_SCAN_UM = [5, 15, 20, 25,30,35,40,45,50,55,60]

# ---- 三波长 ----
WAVELENGTHS_NM = [1550]

# ---- 固定的层数（可以给多个）----
NUM_LAYERS_LIST = [1,2,3,4,5]        # 也可以 [3, 5, 7]
EPOCHS = 1000                  # 消融用短 epochs

# ---- 是否也扫 z_input_to_first / z_prop (让整体几何相似) ----
SCALE_ALL_Z = True    # True: 让 z_input_to_first = z_prop / 3 = z_layers
                      # False: 只改 z_layers，其他固定

# ---- 固定其余物理参数 ----
FIELD_SIZE = 50
LAYER_SIZE = 110
OUT_SIZE = 110
NUM_MODES = 6
PIXEL_SIZE = 1e-6
PADDING_RATIO = 0.5
PADDING_RATIO_OUT = 1.0
CIRCLE_FOCUS_RADIUS = 5
CIRCLE_DETECTSIZE = 10
MARGIN_RATIO = 0.15
Z_PROP_DEFAULT = 120e-6     # 当 SCALE_ALL_Z=False 时用这个

# ---- 训练超参 ----
LR = 1.99
LR_GAMMA = 0.99
BATCH_SIZE = 16
PHASE_OPTION = 4
SEED = 424242

# ==================================================================
# Setup
# ==================================================================
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)
device = torch.device("cuda:1") if torch.cuda.is_available() else torch.device("cpu")
print("Device:", device)

# ---- CLI ----
_p = argparse.ArgumentParser(add_help=False)
_p.add_argument("--mat_file", type=str, default="mmf_55modes_GRIN_LP_complex_50_PD1.00_r25.mat")
_p.add_argument("--output_dir", type=str, default=None)
_cli, _ = _p.parse_known_args()

# ---- Output root ----
if _cli.output_dir:
    RUN_ROOT = Path(_cli.output_dir)
else:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    z_tag = "-".join(f"{z:.0f}" for z in Z_LAYERS_SCAN_UM)
    RUN_ROOT = Path(f"results/zlayers_scan/{NUM_MODES}modes_ls{LAYER_SIZE}_z[{z_tag}]um_{ts}")
RUN_ROOT.mkdir(parents=True, exist_ok=True)
print(f"RUN_ROOT = {RUN_ROOT}")

# ==================================================================
# Nyquist / Fresnel diagnostic
# ==================================================================
def fresnel_number(a_m: float, lam_m: float, z_m: float) -> float:
    return (a_m ** 2) / (lam_m * z_m)

def diffraction_radius_um(lam_m: float, z_m: float, dx_m: float) -> float:
    return (lam_m * z_m / dx_m) * 1e6

def nyquist_zmax_um(N_padded: int, dx_m: float, lam_m: float) -> float:
    """Angular spectrum sampling limit."""
    return (N_padded * dx_m * dx_m / lam_m) * 1e6

# ---- 报告表 ----
print("\n" + "=" * 72)
print("Physical parameter table (before training):")
print("=" * 72)
print(f"{'λ (nm)':>8} {'z (μm)':>8} {'F':>8} {'r_diff (μm)':>12} {'r_diff/2a':>10} "
      f"{'z_max_Nyq (μm)':>15} {'safe?':>8}")
print("-" * 72)
a_m = LAYER_SIZE * PIXEL_SIZE / 2.0  # aperture radius (m)
N_padded = int(LAYER_SIZE * (1 + PADDING_RATIO))

phys_records = []
for wl_nm in WAVELENGTHS_NM:
    lam = wl_nm * 1e-9
    z_max_um = nyquist_zmax_um(N_padded, PIXEL_SIZE, lam)
    for z_um in Z_LAYERS_SCAN_UM:
        z = z_um * 1e-6
        F = fresnel_number(a_m, lam, z)
        r_diff = diffraction_radius_um(lam, z, PIXEL_SIZE)
        aperture_um = 2 * a_m * 1e6
        safe = "✓" if z_um <= z_max_um else "⚠ ALIAS"
        rec = {"wl_nm": wl_nm, "z_um": z_um, "F": F, "r_diff_um": r_diff,
               "r_diff_over_2a": r_diff / aperture_um, "z_max_um": z_max_um, "safe": safe}
        phys_records.append(rec)
        print(f"{wl_nm:>8.0f} {z_um:>8.0f} {F:>8.2f} {r_diff:>12.2f} "
              f"{r_diff/aperture_um:>10.2f} {z_max_um:>15.1f} {safe:>8}")
print("=" * 72 + "\n")

# save phys table
with open(RUN_ROOT / "physics_table.json", "w") as f:
    json.dump(phys_records, f, indent=2, default=float)

# ==================================================================
# Load modes (once)
# ==================================================================
eigenmodes, _mode_info = load_complex_modes_from_mat(_cli.mat_file, key="modes_field")
mmf_data = eigenmodes[:, :, :NUM_MODES].transpose(2, 0, 1)
mmf_amp_norm = (np.abs(mmf_data) - np.min(np.abs(mmf_data))) / (
    np.max(np.abs(mmf_data)) - np.min(np.abs(mmf_data)) + 1e-12
)
mmf_data = mmf_amp_norm * np.exp(1j * np.angle(mmf_data))
MMF_data_ts = torch.from_numpy(mmf_data)

if PHASE_OPTION == 4:
    base_amplitudes = np.eye(NUM_MODES, dtype=np.float32)
    base_phases = np.eye(NUM_MODES, dtype=np.float32)
else:
    base_amplitudes, base_phases = generate_complex_weights(1000, NUM_MODES, PHASE_OPTION)

# ==================================================================
# Label generation (shared)
# ==================================================================
def gen_labels_singlewl(H, W, M, radius, margin_ratio):
    mx = max(int(W * margin_ratio), radius + 5)
    my = max(int(H * margin_ratio), radius + 5)
    inner = radius + 3
    ncols = max(1, min(M, int(np.ceil(np.sqrt(M * (W - 2*mx) / max(H - 2*my, 1))))))
    nrows = int(np.ceil(M / ncols))
    xs = np.linspace(mx, W - 1 - mx, ncols)
    ys = np.linspace(my + inner, H - 1 - my - inner, nrows)
    patterns = np.zeros((H, W, M), dtype=np.float32)
    regions = []
    for i in range(M):
        r, c = i // ncols, i % ncols
        cy, cx = int(round(ys[r])), int(round(xs[c]))
        yy, xx = np.ogrid[:H, :W]
        patterns[:, :, i] = ((yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2).astype(np.float32)
        regions.append((max(0, cx - radius), min(W, cx + radius),
                        max(0, cy - radius), min(H, cy + radius)))
    return patterns, regions

mmf_labels_np, eval_regions = gen_labels_singlewl(
    OUT_SIZE, OUT_SIZE, NUM_MODES, CIRCLE_FOCUS_RADIUS, MARGIN_RATIO
)
MMF_Label_data = torch.from_numpy(mmf_labels_np).to(torch.float32)
print(f"✔ {len(eval_regions)} evaluation regions")

# ==================================================================
# Build eigenmode dataset (single-wavelength)
# ==================================================================
def build_eigenmode_dataset():
    n = NUM_MODES
    amps = base_amplitudes[:n]; phs = base_phases[:n]
    cw = amps * np.exp(1j * phs)
    cw_ts = torch.from_numpy(cw.astype(np.complex64))
    image_data = generate_fields_ts(cw_ts, MMF_data_ts, n, NUM_MODES, FIELD_SIZE).to(torch.complex64)
    imgs = []
    for i in range(n):
        p = pad_field_to_layer(image_data[i], LAYER_SIZE)
        if p.ndim == 2:
            p = p.unsqueeze(0)
        imgs.append(p.to(torch.complex64))
    img_tensor = torch.stack(imgs, dim=0)
    amp_t = torch.from_numpy(amps.astype(np.float32))
    energy = amp_t ** 2
    label_img = torch.einsum('nm,hwm->nhw', energy, MMF_Label_data).unsqueeze(1).contiguous()
    return TensorDataset(img_tensor, label_img, amp_t)

# ==================================================================
# ★ 主扫描循环
# ==================================================================
# results[num_layer][wl_nm][z_um] = { 'snr': , 'mode_iso': , 'il': , 'F': }
results: dict = {nl: {wl: {} for wl in WAVELENGTHS_NM} for nl in NUM_LAYERS_LIST}

total = len(NUM_LAYERS_LIST) * len(WAVELENGTHS_NM) * len(Z_LAYERS_SCAN_UM)
counter = 0
t_start = time.time()

for num_layer in NUM_LAYERS_LIST:
    for wl_nm in WAVELENGTHS_NM:
        lam = wl_nm * 1e-9
        wavelengths_arr = np.asarray([wl_nm], dtype=np.float32) * 1e-9

        for z_um in Z_LAYERS_SCAN_UM:
            counter += 1
            z_layers = z_um * 1e-6
            if SCALE_ALL_Z:
                z_input_to_first = z_layers
                z_prop = 3 * z_layers   # 让最后到相机的距离也随层间距缩放
            else:
                z_input_to_first = z_layers
                z_prop = Z_PROP_DEFAULT

            F = fresnel_number(a_m, lam, z_layers)
            print(f"\n{'=' * 72}")
            print(f"[{counter}/{total}] NL={num_layer} | λ={wl_nm:.0f}nm | "
                  f"z={z_um:.0f}μm | F={F:.2f} | Elapsed={time.time()-t_start:.0f}s")
            print(f"{'=' * 72}")

            train_ds = build_eigenmode_dataset()
            test_ds  = build_eigenmode_dataset()

            model = D2NNModelMultiWL(
                num_layers=num_layer,
                layer_size=LAYER_SIZE,
                z_layers=z_layers,
                z_prop=z_prop,
                pixel_size=PIXEL_SIZE,
                wavelengths=wavelengths_arr,
                device=device,
                padding_ratio=PADDING_RATIO,
                z_input_to_first=float(z_input_to_first),
                base_wavelength_idx=0,
                out_size=OUT_SIZE,
                padding_ratio_out=PADDING_RATIO_OUT,
            ).to(device)

            # 每个 run 独立的 metrics jsonl（可选）
            _log_dir = RUN_ROOT / "logs" / f"NL{num_layer}_wl{wl_nm:.0f}nm_z{z_um:.0f}um"
            _log_dir.mkdir(parents=True, exist_ok=True)
            _mlog = _log_dir / "metrics.jsonl"; _mlog.write_text("")

            tr = train_multiwl_staged(
                model=model,
                train_datasets_per_wl=[train_ds],
                wavelengths=wavelengths_arr,
                base_wavelength_idx=0,
                epochs=EPOCHS,
                batch_size=BATCH_SIZE,
                lr=LR,
                device=device,
                seed=SEED,
                scheduler_gamma=LR_GAMMA,
                stage_ratios=[0.25, 0.25, 0.25, 0.25],
                verbose=False,             # 关闭 verbose 节省日志
                pass_index=counter,
                total_passes=total,
                num_layers_in_model=num_layer,
                global_t_start=t_start,
                metrics_path=str(_mlog),
            )

            comp = evaluate_multiwl_comprehensive_metrics(
                model, eval_regions,
                detect_radius=int(CIRCLE_DETECTSIZE // 2),
                device=device,
                num_modes=NUM_MODES,
                num_wavelengths=1,
                wavelengths_m=wavelengths_arr,
                mmf_modes=MMF_data_ts,
                layer_size=LAYER_SIZE,
            )
            r = {
                "snr_db":      float(comp["snr_db_mean"]),
                "mode_iso_db": float(comp["mode_isolation_db_mean"]),
                "il_db":       float(comp["insertion_loss_db_mean"]),
                "target_all_db": float(np.mean(comp["target_all_roi_db"])),
                "final_loss":  float(tr["losses"][-1]) if tr["losses"] else float("nan"),
                "F": float(F),
                "r_diff_um": diffraction_radius_um(lam, z_layers, PIXEL_SIZE),
                "z_um": float(z_um),
                "wl_nm": float(wl_nm),
                "num_layers": int(num_layer),
            }
            results[num_layer][wl_nm][z_um] = r

            print(f"  → SNR={r['snr_db']:.2f} dB | "
                  f"Mode Iso={r['mode_iso_db']:.2f} dB | "
                  f"IL={r['il_db']:.2f} dB | Loss={r['final_loss']:.4f}")

            # 增量追加到全局 summary 文件（防止中途崩溃丢结果）
            with open(RUN_ROOT / "scan_results.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

print(f"\n✔ All {total} runs completed. Total time: {time.time()-t_start:.0f}s")

# ==================================================================
# ★ 出图：z_layers vs metrics
# ==================================================================
plot_dir = RUN_ROOT / "plots"
plot_dir.mkdir(parents=True, exist_ok=True)

wl_colors  = {532.0: "tab:green", 650.0: "tab:orange", 1550.0: "tab:red"}
wl_markers = {532.0: "o",         650.0: "s",           1550.0: "^"}

for num_layer in NUM_LAYERS_LIST:
    z_arr = np.array(Z_LAYERS_SCAN_UM, dtype=np.float64)

    # ---- (1) Mode Iso vs z_layers (linear-x) ----
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for wl in WAVELENGTHS_NM:
        y = [results[num_layer][wl][z]["mode_iso_db"] for z in Z_LAYERS_SCAN_UM]
        ax.plot(z_arr, y, marker=wl_markers[wl], color=wl_colors[wl],
                linewidth=2, markersize=9, label=f"λ={wl:.0f} nm")
    ax.set_xlabel("z_layers (μm)", fontsize=12)
    ax.set_ylabel("Mode Isolation (dB)", fontsize=12)
    ax.set_title(f"Mode Isolation vs. z_layers  (NL={num_layer})", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(plot_dir / f"NL{num_layer}_mode_iso_vs_z_linear.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- (2) Mode Iso vs z_layers (log-x) —— 更能看清近场变化 ----
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for wl in WAVELENGTHS_NM:
        y = [results[num_layer][wl][z]["mode_iso_db"] for z in Z_LAYERS_SCAN_UM]
        ax.plot(z_arr, y, marker=wl_markers[wl], color=wl_colors[wl],
                linewidth=2, markersize=9, label=f"λ={wl:.0f} nm")
    ax.set_xscale("log")
    ax.set_xlabel("z_layers (μm) [log]", fontsize=12)
    ax.set_ylabel("Mode Isolation (dB)", fontsize=12)
    ax.set_title(f"Mode Isolation vs. z_layers (log-x)  (NL={num_layer})",
                 fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3, linestyle="--", which="both")
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(plot_dir / f"NL{num_layer}_mode_iso_vs_z_logx.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- (3) ★★★ Collapse plot: Mode Iso vs Fresnel Number F ★★★ ----
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for wl in WAVELENGTHS_NM:
        Fs = [results[num_layer][wl][z]["F"] for z in Z_LAYERS_SCAN_UM]
        y  = [results[num_layer][wl][z]["mode_iso_db"] for z in Z_LAYERS_SCAN_UM]
        # 按 F 排序（因为不同 λ 的 F 顺序不同）
        idx = np.argsort(Fs)
        Fs = np.array(Fs)[idx]
        y  = np.array(y)[idx]
        ax.plot(Fs, y, marker=wl_markers[wl], color=wl_colors[wl],
                linewidth=2, markersize=9, label=f"λ={wl:.0f} nm")
    ax.set_xscale("log")
    ax.axvspan(0.01, 1, alpha=0.08, color="green", label="Fraunhofer")
    ax.axvspan(1, 10, alpha=0.08, color="orange", label="Fresnel (near field)")
    ax.axvspan(10, 1000, alpha=0.08, color="red", label="Geometrical")
    ax.set_xlabel(r"Fresnel Number  $F = a^2 / (\lambda \cdot z)$",  fontsize=12)
    ax.set_ylabel("Mode Isolation (dB)", fontsize=12)
    ax.set_title(f"★ Collapse Plot: Mode Iso vs Fresnel Number  (NL={num_layer})\n"
                 "If theory is right, curves should MERGE into one master curve",
                 fontsize=12, fontweight="bold")
    ax.grid(alpha=0.3, linestyle="--", which="both")
    ax.legend(fontsize=10, loc="lower left")
    fig.tight_layout()
    fig.savefig(plot_dir / f"NL{num_layer}_COLLAPSE_mode_iso_vs_F.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- (4) Mode Iso vs r_diff / aperture ratio (等价的另一种归一化) ----
    fig, ax = plt.subplots(figsize=(9, 5.5))
    aperture_um = 2 * a_m * 1e6
    for wl in WAVELENGTHS_NM:
        rd = [results[num_layer][wl][z]["r_diff_um"] / aperture_um for z in Z_LAYERS_SCAN_UM]
        y  = [results[num_layer][wl][z]["mode_iso_db"] for z in Z_LAYERS_SCAN_UM]
        idx = np.argsort(rd)
        rd = np.array(rd)[idx]; y = np.array(y)[idx]
        ax.plot(rd, y, marker=wl_markers[wl], color=wl_colors[wl],
                linewidth=2, markersize=9, label=f"λ={wl:.0f} nm")
    ax.axvline(0.5, color="k", linestyle=":", alpha=0.5, label="r_diff = half aperture")
    ax.axvline(1.0, color="k", linestyle="--", alpha=0.5, label="r_diff = full aperture")
    ax.set_xscale("log")
    ax.set_xlabel(r"Normalized diffraction radius  $r_{diff}/(2a)$", fontsize=12)
    ax.set_ylabel("Mode Isolation (dB)", fontsize=12)
    ax.set_title(f"Collapse Plot (alternative normalization)  (NL={num_layer})",
                 fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3, linestyle="--", which="both")
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(plot_dir / f"NL{num_layer}_COLLAPSE_mode_iso_vs_rdiff.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- (5) 三合一：SNR / Mode Iso / IL vs z ----
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for wl in WAVELENGTHS_NM:
        snr = [results[num_layer][wl][z]["snr_db"] for z in Z_LAYERS_SCAN_UM]
        iso = [results[num_layer][wl][z]["mode_iso_db"] for z in Z_LAYERS_SCAN_UM]
        il  = [results[num_layer][wl][z]["il_db"] for z in Z_LAYERS_SCAN_UM]
        for ax, arr in zip(axes, [snr, iso, il]):
            ax.plot(z_arr, arr, marker=wl_markers[wl], color=wl_colors[wl],
                    linewidth=2, markersize=8, label=f"λ={wl:.0f} nm")
    axes[0].set_ylabel("SNR (dB)");            axes[0].set_title("SNR")
    axes[1].set_ylabel("Mode Iso (dB)");       axes[1].set_title("Mode Isolation")
    axes[2].set_ylabel("Insertion Loss (dB)"); axes[2].set_title("Insertion Loss")
    for ax in axes:
        ax.set_xlabel("z_layers (μm)")
        ax.set_xscale("log")
        ax.grid(alpha=0.3, linestyle="--", which="both")
        ax.legend(fontsize=9)
    fig.suptitle(f"z_layers ablation — {num_layer} layers", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(plot_dir / f"NL{num_layer}_triple_metrics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"✔ NL={num_layer} plots -> {plot_dir}")

# ==================================================================
# 保存结果矩阵 (方便后续 MATLAB 分析)
# ==================================================================
for num_layer in NUM_LAYERS_LIST:
    n_wl = len(WAVELENGTHS_NM); n_z = len(Z_LAYERS_SCAN_UM)
    snr_mat  = np.zeros((n_wl, n_z))
    iso_mat  = np.zeros((n_wl, n_z))
    il_mat   = np.zeros((n_wl, n_z))
    F_mat    = np.zeros((n_wl, n_z))
    for i, wl in enumerate(WAVELENGTHS_NM):
        for j, z in enumerate(Z_LAYERS_SCAN_UM):
            r = results[num_layer][wl][z]
            snr_mat[i, j] = r["snr_db"]
            iso_mat[i, j] = r["mode_iso_db"]
            il_mat[i, j]  = r["il_db"]
            F_mat[i, j]   = r["F"]
    savemat(str(RUN_ROOT / f"zscan_NL{num_layer}.mat"), {
        "z_layers_um":  np.asarray(Z_LAYERS_SCAN_UM, dtype=np.float64),
        "wavelengths_nm": np.asarray(WAVELENGTHS_NM, dtype=np.float64),
        "snr_db":       snr_mat,
        "mode_iso_db":  iso_mat,
        "il_db":        il_mat,
        "fresnel_num":  F_mat,
        "num_layers":   int(num_layer),
    })

print("\n✅ z_layers ablation scan complete!")
print(f"   Results:  {RUN_ROOT}")
print(f"   Plots:    {RUN_ROOT / 'plots'}")
