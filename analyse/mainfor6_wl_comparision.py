import argparse
import json
import math
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from typing import Optional

import random
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import savemat
from torch.utils.data import DataLoader, TensorDataset

from ODNN_functions import (
    generate_complex_weights,
    generate_fields_ts,
)
from odnn_generate_label import (
    compute_label_centers,
)
from odnn_io import load_complex_modes_from_mat
from odnn_training_eval import spot_energy_and_snr
# MultiWL model (仍然使用，但 L=1 时就是单波长)
from odnn_multiwl_model import D2NNModelMultiWL

from odnn_training_io import train_multiwl_staged, print_stage_summary, save_staged_training_info

from odnn_training_visualization import visualize_phase_masks

from odnn_training_visualization import (
    capture_eigenmode_propagation_multiwl,
    visualize_model_slices_multiwl,
    capture_eigenmode_propagation,
    export_superposition_slices,
    plot_amplitude_comparison_grid,
    plot_reconstruction_vs_input,
    plot_sys_vs_label_strict,
    save_superposition_triptych,
    save_mode_triptych,
    visualize_model_slices,
    save_mode_triptych_multiwl,
)
from odnn_training_eval import (
    spot_energy_and_snr,
    _make_circle_mask,
)
from odnn_multiwl_metrices import (
    evaluate_multiwl_comprehensive_metrics,
    plot_and_save_multiwl_metrics,
)
from odnn_processing import prepare_sample, pad_field_to_layer

# ============================================================
# Reproducibility / device
# ============================================================
SEED = 424242
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True)

device = torch.device("cuda:4") if torch.cuda.is_available() else torch.device("cpu")
print("Using Device:", device)


# ============================================================
# Parameters
# ============================================================
field_size = 50
layer_size = 110
out_size = 110
num_modes = 6

circle_focus_radius = 5
circle_detectsize = 10
focus_radius = circle_focus_radius
detectsize = circle_detectsize

batch_size = 16

evaluation_mode = "eigenmode"
training_dataset_mode = "eigenmode"

num_superposition_eval_samples = 1000
num_superposition_train_samples = 100
superposition_eval_seed = 20240116
superposition_train_seed = 20240115
z_layers   = 100e-6
pixel_size = 1e-6
z_prop     = 120e-6
z_input_to_first = z_layers
margin_ratio = 0.15
num_layer_option = [1, 2, 3, 4, 5]

padding_ratio_out = 1.0


# ============================================================
# ★ 三个对比波长（分别独立训练单波长模型）
# ============================================================
# 每个波长都会独立训练一整套模型 (num_layer_option 里的每种层数各一个)
WAVELENGTHS_NM_TO_COMPARE = [532.0, 650.0, 1550.0]

# 每个单波长运行中都只有 1 个波长，故 base_wavelength_idx 恒为 0
base_wavelength_idx = 0

print(f"★ Wavelength comparison: {WAVELENGTHS_NM_TO_COMPARE} nm "
      f"(each trained independently as single-wavelength D2NN)")

# data options
phase_option = 4
label_pattern_mode = "circle"
show_detection_overlap_debug = True

label_config: Optional[dict] = None

# train hyperparams
epochs = 1000
lr = 1.99
lr_gamma = 0.99
padding_ratio = 0.5

num_pred_diag_samples = 3
num_superposition_visual_samples = 2


# ============================================================
# frontend config override (--config + --mat_file)
# ============================================================
_p = argparse.ArgumentParser(add_help=False)
_p.add_argument("--config",     type=str, default=None)
_p.add_argument("--mat_file",   type=str, default=None)
_p.add_argument("--output_dir", type=str, default=None)
_cli, _ = _p.parse_known_args()

_cfg: dict = {}
if _cli.config:
    with open(_cli.config) as _f:
        _cfg = json.load(_f)

if _cfg:
    field_size            = int(_cfg.get("field_size",            field_size))
    layer_size            = int(_cfg.get("layer_size",            layer_size))
    out_size              = int(_cfg.get("out_size",              out_size))
    padding_ratio_out     = float(_cfg.get("padding_ratio_out",   padding_ratio_out))
    num_modes             = int(_cfg.get("num_modes",             num_modes))
    batch_size            = int(_cfg.get("batch_size",            batch_size))
    epochs                = int(_cfg.get("epochs",                epochs))
    lr                    = float(_cfg.get("lr",                  lr))
    lr_gamma              = float(_cfg.get("lr_gamma",            lr_gamma))
    padding_ratio         = float(_cfg.get("padding_ratio",       padding_ratio))
    z_layers              = float(_cfg.get("z_layers_um",         z_layers * 1e6))   * 1e-6
    z_prop                = float(_cfg.get("z_prop_um",           z_prop * 1e6))     * 1e-6
    z_input_to_first      = float(_cfg.get("z_input_to_first_um", z_input_to_first * 1e6)) * 1e-6
    pixel_size            = float(_cfg.get("pixel_size_um",       pixel_size * 1e6)) * 1e-6

    # ★ 波长列表：用于对比的三个（或任意多个）单波长
    if "wavelengths_nm_compare" in _cfg and _cfg["wavelengths_nm_compare"]:
        WAVELENGTHS_NM_TO_COMPARE = [float(w) for w in _cfg["wavelengths_nm_compare"]]
    elif "wavelengths_nm" in _cfg and _cfg["wavelengths_nm"]:
        # 也兼容 "wavelengths_nm" 字段
        WAVELENGTHS_NM_TO_COMPARE = [float(w) for w in _cfg["wavelengths_nm"]]

    training_dataset_mode = str(_cfg.get("training_dataset_mode", training_dataset_mode))
    evaluation_mode       = str(_cfg.get("evaluation_mode",       evaluation_mode))
    phase_option          = int(_cfg.get("phase_option",          phase_option))
    label_pattern_mode    = str(_cfg.get("label_pattern_mode",    label_pattern_mode))
    circle_focus_radius   = int(_cfg.get("circle_focus_radius",   circle_focus_radius))
    margin_ratio          = float(_cfg.get("margin_ratio",        margin_ratio))
    circle_detectsize     = int(_cfg.get("circle_detectsize",     circle_detectsize))

    num_layers_list_cfg = _cfg.get("num_layers_list", num_layer_option)
    if isinstance(num_layers_list_cfg, list):
        num_layer_option = [int(x) for x in num_layers_list_cfg]
    elif isinstance(num_layers_list_cfg, (int, float)):
        num_layer_option = [int(num_layers_list_cfg)]
    else:
        num_layer_option = [int(_cfg.get("num_layers", num_layer_option[0]))]

label_config = _cfg.get("label_config", None) if _cfg else None

# ============================================================
# ★ RUN_ROOT: 顶层目录（三个波长共享）
# ============================================================
_WL_COMPARE_TAG = "-".join(f"{w:.0f}" for w in WAVELENGTHS_NM_TO_COMPARE)  # "532-650-1550"

if _cli.output_dir:
    RUN_ROOT = Path(_cli.output_dir)
elif _cfg.get("output_dir"):
    RUN_ROOT = Path(_cfg["output_dir"])
else:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    RUN_ROOT = Path(
        f"results/"
        f"{num_modes}modes/"
        f"COMPARE_{len(WAVELENGTHS_NM_TO_COMPARE)}wl_{_WL_COMPARE_TAG}nm_"
        f"ls{layer_size}_out_{out_size}_zp{z_prop*1e6:.0f}um_z{z_layers*1e6:.0f}um_"
        f"pr{padding_ratio}_c{circle_focus_radius}_mr{margin_ratio:.2f}_"
        f"{timestamp}"
    )
RUN_ROOT.mkdir(parents=True, exist_ok=True)
print(f"★ RUN_ROOT (top-level) = {RUN_ROOT}")

# 每层追加写一行 JSON（供批次收集）—— 顶层共享
_TOP_SUMMARY_LOG = RUN_ROOT / "logs" / "summary_metrics_wl.jsonl"
_TOP_SUMMARY_LOG.parent.mkdir(parents=True, exist_ok=True)
_TOP_SUMMARY_LOG.write_text("")

# ============================================================
# 标签生成函数（单波长版；L=1 时相当于 num_modes 个 ROI）
# ============================================================
def generate_detector_patterns_singlewl(
    H: int,
    W: int,
    num_modes: int,
    radius: int,
    pattern_mode: str = "circle",
    show_debug: bool = False,
    margin_ratio: float = 0.2,
    debug_save_path: Optional[Path] = None,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Single-wavelength label layout: num_modes ROIs on a grid."""
    total_labels = num_modes
    margin_x = int(W * margin_ratio)
    margin_y = int(H * margin_ratio)
    min_margin = radius + 5
    margin_x = max(margin_x, min_margin)
    margin_y = max(margin_y, min_margin)

    inner_margin = radius + 3
    avail_y = H - 2 * margin_y
    avail_x = W - 2 * margin_x
    ncols = max(1, min(num_modes, int(np.ceil(np.sqrt(num_modes * avail_x / max(avail_y, 1))))))
    nrows = int(np.ceil(num_modes / ncols))

    xs_arr = np.linspace(margin_x, W - 1 - margin_x, ncols)
    ys_arr = np.linspace(margin_y + inner_margin, H - 1 - margin_y - inner_margin, nrows)

    centers = []
    for mode_idx in range(num_modes):
        row = mode_idx // ncols
        col = mode_idx % ncols
        cx = int(round(xs_arr[col]))
        cy = int(round(ys_arr[row]))
        centers.append((cy, cx))

    if pattern_mode == "circle":
        patterns = np.zeros((H, W, total_labels), dtype=np.float32)
        for idx, (cy, cx) in enumerate(centers):
            yy, xx = np.ogrid[:H, :W]
            mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2
            patterns[:, :, idx] = mask.astype(np.float32)
    else:
        raise NotImplementedError(f"Unsupported pattern_mode: {pattern_mode}")

    evaluation_regions = []
    for cy, cx in centers:
        x0 = max(0, int(cx - radius))
        x1 = min(W, int(cx + radius))
        y0 = max(0, int(cy - radius))
        y1 = min(H, int(cy + radius))
        evaluation_regions.append((x0, x1, y0, y1))

    if show_debug and debug_save_path is not None:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(patterns.sum(axis=2), cmap='gray')
        for idx, (cy, cx) in enumerate(centers):
            ax.text(cx, cy, f"M{idx}", ha='center', va='center',
                    color='red', fontsize=8)
        ax.axvline(margin_x, color='cyan', linestyle='--', linewidth=1, alpha=0.5)
        ax.axvline(W - margin_x, color='cyan', linestyle='--', linewidth=1, alpha=0.5)
        ax.axhline(margin_y, color='cyan', linestyle='--', linewidth=1, alpha=0.5)
        ax.axhline(H - margin_y, color='cyan', linestyle='--', linewidth=1, alpha=0.5)
        plt.title(f"Single-WL Labels: {num_modes} modes\n"
                  f"Margin: {margin_ratio * 100:.0f}%")
        Path(debug_save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(debug_save_path), dpi=150)
        plt.close()
        print(f"✔ Debug label layout saved -> {debug_save_path}")

    return patterns, evaluation_regions


# ============================================================
# Helpers (unchanged)
# ============================================================
def _safe_norm_np(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    s = v.sum(axis=-1, keepdims=True)
    return v / (s + eps)

def save_checkpoint(model, out_path: Path, meta: dict):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {"state_dict": model.state_dict(), "meta": meta}
    torch.save(ckpt, str(out_path))

def extract_phase_masks(model: D2NNModelMultiWL) -> list[np.ndarray]:
    masks = []
    for layer in getattr(model, "layers", []):
        if hasattr(layer, "phase"):
            ph = layer.phase.detach().cpu().numpy()
            masks.append(np.remainder(ph, 2 * np.pi))
    return masks

def save_training_curves(*, losses, epoch_durations, out_dir, tag, num_layers):
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs_arr = np.arange(1, len(losses) + 1, dtype=np.int32)
    cum_times = np.cumsum(np.asarray(epoch_durations, dtype=np.float64))
    total_time = float(cum_times[-1]) if len(cum_times) else 0.0

    fig, ax = plt.subplots()
    ax.plot(epochs_arr, np.asarray(losses, dtype=np.float64), label="Training Loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title(f"Training Loss ({num_layers} layers)")
    ax.grid(True, alpha=0.3); ax.legend()
    loss_plot_path = out_dir / f"loss_curve_layers{num_layers}_{tag}.png"
    fig.savefig(loss_plot_path, dpi=300, bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots()
    ax.plot(epochs_arr, cum_times, label="Cumulative Time")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Time (s)")
    ax.set_title(f"Cumulative Training Time ({num_layers} layers)")
    ax.grid(True, alpha=0.3); ax.legend()
    time_plot_path = out_dir / f"epoch_time_layers{num_layers}_{tag}.png"
    fig.savefig(time_plot_path, dpi=300, bbox_inches="tight"); plt.close(fig)

    mat_path = out_dir / f"training_curves_layers{num_layers}_{tag}.mat"
    savemat(str(mat_path), {
        "epochs": epochs_arr.astype(np.float64),
        "losses": np.asarray(losses, dtype=np.float64),
        "epoch_durations": np.asarray(epoch_durations, dtype=np.float64),
        "cumulative_epoch_times": cum_times,
        "total_training_time": np.asarray([total_time], dtype=np.float64),
        "num_layers": np.asarray([num_layers], dtype=np.int32),
    })
    return {"loss_plot": loss_plot_path, "time_plot": time_plot_path,
            "mat": mat_path, "total_time": total_time}


def _make_circle_mask_local(h, w, r, device):
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij"
    )
    cy = (h - 1) / 2.0; cx = (w - 1) / 2.0
    mask = ((yy - cy) ** 2 + (xx - cx) ** 2) <= (r ** 2)
    return mask.to(torch.float32)


@torch.no_grad()
def region_energy_fractions(I_bhw, evaluation_regions, detect_radius):
    B, H, W = I_bhw.shape
    M = len(evaluation_regions)
    out = torch.zeros((B, M), device=I_bhw.device, dtype=torch.float32)
    for mi, (x0, x1, y0, y1) in enumerate(evaluation_regions):
        patch = I_bhw[:, y0:y1, x0:x1]
        hh, ww = patch.shape[-2], patch.shape[-1]
        cmask = _make_circle_mask_local(hh, ww, float(detect_radius), device=I_bhw.device)
        out[:, mi] = (patch * cmask.unsqueeze(0)).sum(dim=(-1, -2))
    out = out / (out.sum(dim=1, keepdim=True) + 1e-12)
    return out


@torch.no_grad()
def save_prediction_diagnostics_singlewl(
    model, dataset, *, wavelength_nm, evaluation_regions,
    detect_radius, sample_indices, out_dir, device, tag, num_modes,
    MMF_Label_data,
):
    """Simplified single-wavelength diagnostics."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for si in sample_indices:
        x, label_img, amp = dataset[si]
        if x.ndim == 2:
            x = x.unsqueeze(0)
        x = x.to(device=device, dtype=torch.complex64).unsqueeze(0)
        amp = amp.to(device=device, dtype=torch.float32).unsqueeze(0)

        # L=1
        xin = x  # already (1,1,H,W)
        I_pred = model(xin)  # (1, 1, H, W)

        I_in = (torch.abs(x[0, 0]) ** 2).detach().cpu().numpy()
        amp2 = (amp[0] ** 2).detach().cpu().numpy()
        true_energy_frac = _safe_norm_np(amp2)

        wl_label_patterns = MMF_Label_data.numpy()  # (H, W, num_modes)
        energy = true_energy_frac.reshape(1, -1)
        label_img_np = np.einsum("nm,hwm->hw", energy, wl_label_patterns)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(I_in, cmap="inferno"); axes[0].set_title("Input |E|²"); axes[0].axis("off")
        axes[1].imshow(label_img_np, cmap="inferno")
        axes[1].set_title(f"Label λ={wavelength_nm:.0f}nm"); axes[1].axis("off")
        axes[2].imshow(I_pred[0, 0].detach().cpu().numpy(), cmap="inferno")
        axes[2].set_title(f"Pred λ={wavelength_nm:.0f}nm"); axes[2].axis("off")
        for (x0, x1, y0, y1) in evaluation_regions:
            cx = (x0 + x1) / 2.0; cy = (y0 + y1) / 2.0
            axes[2].add_patch(Circle((cx, cy), radius=detect_radius, linewidth=0.8,
                                     edgecolor="cyan", facecolor="none",
                                     linestyle=":", alpha=0.9))
        fig.suptitle(f"λ={wavelength_nm:.0f}nm — Sample {si}", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0.02, 1, 0.95])
        out_path = out_dir / f"{tag}_sample{si:04d}.png"
        fig.savefig(out_path, dpi=200, bbox_inches="tight"); plt.close(fig)
        saved.append(out_path)
    return saved


# ============================================================
# Mode context (shared across wavelengths, depends only on modes file)
# ============================================================
def build_mode_context(base_modes: np.ndarray, num_modes: int) -> dict:
    if base_modes.shape[2] < num_modes:
        raise ValueError("Requested modes exceed file modes.")
    mmf_data = base_modes[:, :, :num_modes].transpose(2, 0, 1)
    mmf_data_amp_norm = (np.abs(mmf_data) - np.min(np.abs(mmf_data))) / (
        (np.max(np.abs(mmf_data)) - np.min(np.abs(mmf_data))) + 1e-12
    )
    mmf_data = mmf_data_amp_norm * np.exp(1j * np.angle(mmf_data))

    if phase_option in [1, 2, 3, 5]:
        base_amplitudes_local, base_phases_local = generate_complex_weights(1000, num_modes, phase_option)
    elif phase_option == 4:
        base_amplitudes_local = np.eye(num_modes, dtype=np.float32)
        base_phases_local = np.eye(num_modes, dtype=np.float32)
    else:
        raise ValueError("Unsupported phase_option")

    return {
        "mmf_data_np": mmf_data,
        "mmf_data_ts": torch.from_numpy(mmf_data),
        "base_amplitudes": base_amplitudes_local,
        "base_phases": base_phases_local,
    }


# ============================================================
# Load eigenmodes (once, shared)
# ============================================================
_mat_path = _cli.mat_file if _cli.mat_file else "mmf_55modes_GRIN_LP_complex_50_PD1.00_r25.mat"
eigenmodes_OM4, _mode_info = load_complex_modes_from_mat(_mat_path, key="modes_field")
print("Loaded modes shape:", eigenmodes_OM4.shape, "dtype:", eigenmodes_OM4.dtype)

mode_context = build_mode_context(eigenmodes_OM4, num_modes)
MMF_data = mode_context["mmf_data_np"]
MMF_data_ts = mode_context["mmf_data_ts"]
base_amplitudes = mode_context["base_amplitudes"]
base_phases = mode_context["base_phases"]


# ============================================================
# 生成标签（波长无关，只算一次；每个波长使用相同标签布局，便于对比）
# ============================================================
print(f"\n{'=' * 60}")
print(f"Generating labels: {num_modes} modes (single-wavelength layout, shared across all λ)")
print(f"{'=' * 60}")

_LABELS_DIR = RUN_ROOT / "shared_labels"
_LABELS_DIR.mkdir(parents=True, exist_ok=True)

if label_config:
    from label_designer import generate_labels
    try:
        mmf_label_patterns, evaluation_regions, _per_label_radii = generate_labels(
            out_size=out_size,
            num_modes=num_modes,
            num_wavelengths=1,     # ★ 单波长
            label_config=label_config,
            modes_field=eigenmodes_OM4,
            mode_info=_mode_info,
            show_debug=show_detection_overlap_debug,
            debug_save_path=str(_LABELS_DIR / "debug_labels.png"),
        )
        print(f"✔ Generated {len(evaluation_regions)} evaluation regions (via label_designer)")
    except Exception as e:
        print(f"[WARN] label_designer failed ({e}), falling back to circle mode")
        label_config = None

if not label_config:
    _pmode = label_pattern_mode if label_pattern_mode == "circle" else "circle"
    if label_pattern_mode != "circle":
        print(f"[WARN] label_pattern_mode='{label_pattern_mode}' fallback to 'circle'.")
    mmf_label_patterns, evaluation_regions = generate_detector_patterns_singlewl(
        H=out_size, W=out_size, num_modes=num_modes,
        radius=circle_focus_radius, pattern_mode=_pmode,
        show_debug=show_detection_overlap_debug,
        margin_ratio=margin_ratio,
        debug_save_path=_LABELS_DIR / "debug_labels.png",
    )

MMF_Label_data = torch.from_numpy(mmf_label_patterns).to(torch.float32)
print(f"✔ Generated {len(evaluation_regions)} evaluation regions (shared)")

# Overlap debug
if show_detection_overlap_debug:
    overlap_map = np.zeros((out_size, out_size), dtype=np.float32)
    for (x0, x1, y0, y1) in evaluation_regions:
        overlap_map[y0:y1, x0:x1] += 1.0
    overlap_pixels = int(np.count_nonzero(overlap_map > 1.0 + 1e-6))
    max_overlap = float(overlap_map.max()) if overlap_map.size else 0.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(np.zeros((out_size, out_size), dtype=np.float32), cmap="Greys")
    axes[0].set_title("Detector Layout (shared across λ)")
    axes[0].set_axis_off()
    detect_radius_eval = int(detectsize // 2)
    for idx_region, (x0, x1, y0, y1) in enumerate(evaluation_regions):
        color = plt.cm.tab20(idx_region % 20)
        rect = Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.0,
                         edgecolor=color, facecolor="none")
        axes[0].add_patch(rect)
        cx = (x0 + x1) / 2.0; cy = (y0 + y1) / 2.0
        axes[0].add_patch(Circle((cx, cy), radius=detect_radius_eval,
                                 linewidth=1.0, edgecolor=color, linestyle="--", fill=False))
        axes[0].text(cx, cy, f"M{idx_region}", ha='center', va='center',
                     color='white', fontsize=7,
                     bbox=dict(boxstyle='round', facecolor=color, alpha=0.7))
    im1 = axes[1].imshow(overlap_map, cmap="viridis")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    axes[1].set_title("Detector Coverage (overlap map)")
    axes[1].set_axis_off()
    overlap_plot_path = _LABELS_DIR / f"detector_overlap.png"
    fig.tight_layout()
    fig.savefig(overlap_plot_path, dpi=300, bbox_inches="tight"); plt.close(fig)
    if overlap_pixels > 0:
        print(f"⚠ Detection regions overlap: {overlap_pixels} px (max {max_overlap:.1f})")
    else:
        print("✔ No overlap between evaluation regions")
    print(f"✔ Overlap debug plot -> {overlap_plot_path}")


# ============================================================
# Dataset builders (单波长版；返回单个 TensorDataset)
# ============================================================
def build_eigenmode_dataset_singlewl() -> tuple[TensorDataset, dict]:
    if phase_option == 4:
        num_samples = num_modes
        amplitudes = base_amplitudes[:num_samples]
        phases = base_phases[:num_samples]
    else:
        amplitudes = base_amplitudes
        phases = base_phases
        num_samples = amplitudes.shape[0]

    complex_weights = amplitudes * np.exp(1j * phases)
    complex_weights_ts = torch.from_numpy(complex_weights.astype(np.complex64))
    image_data = generate_fields_ts(
        complex_weights_ts, MMF_data_ts, num_samples, num_modes, field_size
    ).to(torch.complex64)

    images_prepared = []
    for i in range(num_samples):
        img_padded = pad_field_to_layer(image_data[i], layer_size)
        if img_padded.ndim == 2:
            img_padded = img_padded.unsqueeze(0)
        images_prepared.append(img_padded.to(torch.complex64))
    image_tensor = torch.stack(images_prepared, dim=0)

    amp = torch.from_numpy(amplitudes.astype(np.float32))
    energy = amp ** 2
    label_img = torch.einsum('nm,hwm->nhw', energy, MMF_Label_data)
    label_img = label_img.unsqueeze(1).contiguous()
    amp_tensor = torch.from_numpy(np.asarray(amplitudes, dtype=np.float32))
    ds = TensorDataset(image_tensor, label_img, amp_tensor)

    meta = {"amplitudes": amplitudes, "phases": phases}
    return ds, meta


def build_superposition_dataset_singlewl(num_samples: int, rng_seed: int) -> tuple[TensorDataset, dict]:
    rng = np.random.RandomState(rng_seed)
    amplitudes = rng.uniform(0.0, 1.0, size=(num_samples, num_modes)).astype(np.float32)
    amplitudes = amplitudes / (np.linalg.norm(amplitudes, axis=1, keepdims=True) + 1e-12)
    if phase_option == 4:
        phases = np.zeros_like(amplitudes)
    else:
        phases = rng.uniform(0.0, 2 * np.pi, size=(num_samples, num_modes)).astype(np.float32)

    complex_weights = amplitudes * np.exp(1j * phases)
    complex_weights_ts = torch.from_numpy(complex_weights.astype(np.complex64))
    image_data = generate_fields_ts(
        complex_weights_ts, MMF_data_ts, num_samples, num_modes, field_size
    ).to(torch.complex64)

    images_prepared = []
    for i in range(num_samples):
        img_padded = pad_field_to_layer(image_data[i], layer_size)
        if img_padded.ndim == 2:
            img_padded = img_padded.unsqueeze(0)
        images_prepared.append(img_padded.to(torch.complex64))
    image_tensor = torch.stack(images_prepared, dim=0)

    amp = torch.from_numpy(amplitudes.astype(np.float32))
    energy = amp ** 2
    label_img = torch.einsum('nm,hwm->nhw', energy, MMF_Label_data)
    label_img = label_img.unsqueeze(1).contiguous()
    amp_tensor = torch.from_numpy(np.asarray(amplitudes, dtype=np.float32))
    ds = TensorDataset(image_tensor, label_img, amp_tensor)
    meta = {"amplitudes": amplitudes, "phases": phases}
    return ds, meta


# ============================================================
# ★ 外层大 loop：三个波长各自独立训练一整套模型
# ============================================================
# results_all[wl_nm] = { num_layer: comprehensive_metrics }
results_all: dict[float, dict[int, dict]] = {}
per_wl_run_dirs: dict[float, Path] = {}

global_t_start = time.time()
total_passes_global = len(WAVELENGTHS_NM_TO_COMPARE) * len(num_layer_option)
global_pass_idx = 0

for wl_nm in WAVELENGTHS_NM_TO_COMPARE:
    wavelengths = np.asarray([wl_nm], dtype=np.float32) * 1e-9   # (1,) 单波长
    L = 1
    wl_tag = f"{wl_nm:.0f}nm"

    # 每个波长独立目录
    WL_ROOT = RUN_ROOT / f"wl_{wl_tag}"
    WL_ROOT.mkdir(parents=True, exist_ok=True)
    per_wl_run_dirs[wl_nm] = WL_ROOT

    # 每个波长的 metrics jsonl (前端监控)
    _METRICS_LOG = WL_ROOT / "logs" / "metrics_wl.jsonl"
    _METRICS_LOG.parent.mkdir(parents=True, exist_ok=True)
    _METRICS_LOG.write_text("")

    print(f"\n{'#' * 72}")
    print(f"# WAVELENGTH: {wl_tag}   (independent training)")
    print(f"# WL_ROOT   : {WL_ROOT}")
    print(f"{'#' * 72}")

    results_all[wl_nm] = {}

    for pass_idx, num_layer in enumerate(num_layer_option, start=1):
        global_pass_idx += 1
        run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"\n{'=' * 70}\n"
              f"[λ={wl_tag}] Training D2NN with {num_layer} layers "
              f"| Global pass {global_pass_idx}/{total_passes_global}\n"
              f"{'=' * 70}")

        # ---- 数据集 ----
        if training_dataset_mode == "eigenmode":
            train_ds, train_meta = build_eigenmode_dataset_singlewl()
        elif training_dataset_mode == "superposition":
            train_ds, train_meta = build_superposition_dataset_singlewl(
                num_superposition_train_samples, superposition_train_seed
            )
        else:
            raise ValueError("Unknown training_dataset_mode")

        if evaluation_mode == "eigenmode":
            test_ds, test_meta = build_eigenmode_dataset_singlewl()
        elif evaluation_mode == "superposition":
            test_ds, test_meta = build_superposition_dataset_singlewl(
                num_superposition_eval_samples, superposition_eval_seed
            )
        else:
            raise ValueError("Unknown evaluation_mode")

        # train_multiwl_staged 需要 per-wl datasets 列表
        train_datasets_per_wl = [train_ds]
        test_datasets_per_wl  = [test_ds]

        # ---- 模型（单波长） ----
        model = D2NNModelMultiWL(
            num_layers=num_layer,
            layer_size=layer_size,
            z_layers=z_layers,
            z_prop=z_prop,
            pixel_size=pixel_size,
            wavelengths=wavelengths,   # ★ (1,) 数组
            device=device,
            padding_ratio=padding_ratio,
            z_input_to_first=float(z_input_to_first),
            base_wavelength_idx=0,
            out_size=out_size,
            padding_ratio_out=padding_ratio_out,
        ).to(device)

        g = torch.Generator(); g.manual_seed(SEED)

        training_result = train_multiwl_staged(
            model=model,
            train_datasets_per_wl=train_datasets_per_wl,
            wavelengths=wavelengths,
            base_wavelength_idx=0,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
            seed=SEED,
            scheduler_gamma=lr_gamma,
            stage_ratios=[0.25, 0.25, 0.25, 0.25],
            verbose=True,
            pass_index=global_pass_idx,
            total_passes=total_passes_global,
            num_layers_in_model=num_layer,
            global_t_start=global_t_start,
            metrics_path=str(_METRICS_LOG),
        )

        losses = training_result['losses']
        epoch_durations = training_result['epoch_durations']
        stage_info = training_result['stage_info']
        total_time = training_result['total_time']
        print_stage_summary(stage_info)

        # ---- 训练曲线 ----
        training_output_dir = WL_ROOT / "training_analysis"
        train_logs = save_training_curves(
            losses=losses,
            epoch_durations=epoch_durations,
            out_dir=training_output_dir,
            tag=f"m{num_modes}_wl{wl_tag}_ls{layer_size}_{num_layer}L_{run_tag}",
            num_layers=num_layer,
        )
        print(f"✔ Training curves saved -> {train_logs['loss_plot']}")

        save_staged_training_info(
            stage_info,
            training_output_dir / f"stage_info_layers{num_layer}_{run_tag}.txt"
        )

        # ---- checkpoint ----
        ckpt_dir = WL_ROOT / "checkpoints"
        ckpt_path = ckpt_dir / f"singlewl_{num_layer}L_m{num_modes}_wl{wl_tag}.pth"
        save_checkpoint(
            model, ckpt_path,
            meta={
                "num_layers": int(num_layer),
                "layer_size": int(layer_size),
                "field_size": int(field_size),
                "num_modes": int(num_modes),
                "num_wavelengths": 1,
                "wavelengths": wavelengths.astype(np.float32),
                "wavelength_nm": float(wl_nm),
                "z_layers": float(z_layers),
                "z_prop": float(z_prop),
                "z_input_to_first": float(z_input_to_first),
                "pixel_size": float(pixel_size),
                "padding_ratio": float(padding_ratio),
                "out_size": int(out_size),
                "padding_ratio_out": float(padding_ratio_out),
                "circle_focus_radius": int(circle_focus_radius),
                "margin_ratio": float(margin_ratio),
                "phase_option": int(phase_option),
                "circle_detectsize": int(circle_detectsize),
                "total_training_time_sec": float(total_time),
                **({"label_config": label_config} if label_config else {}),
            },
        )
        print("✔ Checkpoint saved ->", ckpt_path)

        # ---- 相位掩模 ----
        phase_masks = extract_phase_masks(model)
        if phase_masks:
            pm_dir = WL_ROOT / "phase_masks" / f"{num_layer}L_wl{wl_tag}"
            pm_mat = pm_dir / f"phase_masks_{num_layer}L_wl{wl_tag}.mat"
            base_name = f"mask_{num_layer}L_wl{wl_tag}"
            pm_dir.mkdir(parents=True, exist_ok=True)
            savemat(str(pm_mat), {"phase_masks": np.stack(phase_masks, axis=0).astype(np.float32)})
            print(f"✔ Phase masks saved -> {pm_mat}")
            png_paths = visualize_phase_masks(
                phase_masks, out_dir=pm_dir, base_name=base_name,
                save_degree=False, dpi=300, cmap="twilight", show_stats=True,
            )
            print(f"✔ Generated {len(png_paths)} phase mask PNGs -> {pm_dir}")

        # ---- 预测可视化 ----
        diag_dir = WL_ROOT / "prediction_viz" / f"L{num_layer}_{run_tag}"
        n_vis = min(num_pred_diag_samples, len(test_ds))
        diag_paths = save_prediction_diagnostics_singlewl(
            model, test_ds,
            wavelength_nm=wl_nm,
            evaluation_regions=evaluation_regions,
            detect_radius=detect_radius_eval,
            sample_indices=list(range(n_vis)),
            out_dir=diag_dir, device=device,
            tag=f"pred_L{num_layer}_wl{wl_tag}",
            num_modes=num_modes,
            MMF_Label_data=MMF_Label_data,
        )
        if diag_paths:
            print(f"✔ Prediction diagnostics ({len(diag_paths)}) -> {diag_paths[0].parent}")

        # ---- propagation slices ----
        slice_dir = WL_ROOT / "propagation_slices" / f"L{num_layer}_{run_tag}"
        slice_dir.mkdir(parents=True, exist_ok=True)
        n_modes_to_dump = min(num_modes, len(test_ds))

        for mode_idx in range(n_modes_to_dump):
            img_complex, _label_img, _amp = test_ds[mode_idx]
            if img_complex.ndim == 3:
                eigen_field = img_complex.squeeze(0)
            else:
                eigen_field = img_complex

            info = capture_eigenmode_propagation_multiwl(
                model, eigen_field,
                mode_index=mode_idx,
                layer_size=layer_size,
                z_input_to_first=float(z_input_to_first),
                z_layers=float(z_layers),
                z_prop=float(z_prop),
                pixel_size=float(pixel_size),
                wavelengths=wavelengths,
                output_dir=slice_dir,
                tag=f"L{num_layer}_wl{wl_tag}_mode{mode_idx+1}",
                base_wavelength_idx=0,
                fractions_between_layers=tuple(
                    (1/4, 1/2, 3/4) for _ in range(num_layer)
                ),
                output_fractions=(0.2, 0.4, 0.6, 0.8),
                out_size=out_size,
                padding_ratio_out=padding_ratio_out,
            )
            print(f"  ✔ mode {mode_idx+1} slices -> {info['fig_path']}")

        # ---- Metrics ----
        comp_metrics = evaluate_multiwl_comprehensive_metrics(
            model, evaluation_regions,
            detect_radius=detect_radius_eval,
            device=device, num_modes=num_modes,
            num_wavelengths=1,
            wavelengths_m=wavelengths,
            mmf_modes=MMF_data_ts,
            layer_size=layer_size,
        )
        results_all[wl_nm][int(num_layer)] = comp_metrics
        print(
            f"\n[λ={wl_tag} | {num_layer} layers] "
            f"SNR={comp_metrics['snr_db_mean']:.2f} dB, "
            f"Mode Iso={comp_metrics['mode_isolation_db_mean']:.2f} dB, "
            f"IL={comp_metrics['insertion_loss_db_mean']:.2f} dB"
        )

        # 每层追加写一行 JSON —— 顶层共享
        try:
            with open(_TOP_SUMMARY_LOG, "a") as _sf:
                _sf.write(json.dumps({
                    "wavelength_nm": float(wl_nm),
                    "num_modes": int(num_modes),
                    "num_layers": int(num_layer),
                    "snr_db_mean": float(comp_metrics["snr_db_mean"]),
                    "mode_isolation_db_mean": float(comp_metrics["mode_isolation_db_mean"]),
                    "target_all_roi_ratio_mean": float(comp_metrics["target_all_roi_ratio_mean"]),
                    "insertion_loss_db_mean": float(comp_metrics["insertion_loss_db_mean"]),
                    "throughput_mean": float(np.mean(comp_metrics["throughput_per_mode"])),
                }) + "\n")
        except Exception as _e:
            print(f"WARN: write summary_metrics_wl.jsonl failed: {_e}")

        # ---- 每层单波长的详细指标图 ----
        per_layer_metrics_dir = WL_ROOT / "metrics_analysis" / f"L{num_layer}"
        plot_and_save_multiwl_metrics(
            comp_metrics,
            output_dir=per_layer_metrics_dir,
            tag=f"L{num_layer}_wl{wl_tag}_{run_tag}",
            num_modes=num_modes,
            num_wavelengths=1,
        )

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- 每个波长跑完，生成该波长自己的 vs-layers 曲线 ----
    print(f"\n[λ={wl_tag}] All layer configs completed. Saving per-wavelength summary...")
    _wl_metrics_dir = WL_ROOT / "metrics_analysis"
    _wl_metrics_dir.mkdir(parents=True, exist_ok=True)
    sorted_layers = sorted(results_all[wl_nm].keys())
    if len(sorted_layers) > 0:
        layer_counts = np.asarray(sorted_layers, dtype=np.int32)
        snr_arr = np.array([results_all[wl_nm][nl]["snr_db_mean"] for nl in sorted_layers])
        mode_iso_arr = np.array([results_all[wl_nm][nl]["mode_isolation_db_mean"] for nl in sorted_layers])
        target_all_roi_arr = np.array([
            float(np.mean(results_all[wl_nm][nl]["target_all_roi_db"])) for nl in sorted_layers
        ])
        il_arr = np.array([results_all[wl_nm][nl]["insertion_loss_db_mean"] for nl in sorted_layers])

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        axes[0, 0].plot(layer_counts, snr_arr, marker="o", color="tab:blue", linewidth=2)
        axes[0, 0].set_title(f"SNR (dB) — λ={wl_tag}")
        axes[0, 0].set_xlabel("Layers"); axes[0, 0].grid(alpha=0.3)
        axes[0, 0].set_xticks(layer_counts)

        axes[0, 1].plot(layer_counts, mode_iso_arr, marker="o", color="tab:green", linewidth=2)
        axes[0, 1].set_title(f"Mode Isolation (dB) — λ={wl_tag}")
        axes[0, 1].set_xlabel("Layers"); axes[0, 1].grid(alpha=0.3)
        axes[0, 1].set_xticks(layer_counts)

        axes[1, 0].plot(layer_counts, target_all_roi_arr, marker="^", color="tab:purple", linewidth=2)
        axes[1, 0].set_title(f"Target/All ROI (dB) — λ={wl_tag}")
        axes[1, 0].set_xlabel("Layers"); axes[1, 0].grid(alpha=0.3)
        axes[1, 0].set_xticks(layer_counts)

        axes[1, 1].plot(layer_counts, il_arr, marker="o", color="tab:red", linewidth=2)
        axes[1, 1].set_title(f"Insertion Loss (dB) — λ={wl_tag}")
        axes[1, 1].set_xlabel("Layers"); axes[1, 1].grid(alpha=0.3)
        axes[1, 1].set_xticks(layer_counts)

        fig.suptitle(f"Per-Wavelength Summary  λ={wl_tag}", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(_wl_metrics_dir / f"summary_wl{wl_tag}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"✔ Per-wavelength summary -> {_wl_metrics_dir / f'summary_wl{wl_tag}.png'}")

print("\n" + "=" * 72)
print("All wavelengths & all layer configs completed!")
print("=" * 72)


# ============================================================
# ★★★ 跨波长对比图 (RUN_ROOT/comparison/) ★★★
# ============================================================
comparison_dir = RUN_ROOT / "comparison"
comparison_dir.mkdir(parents=True, exist_ok=True)
cmp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")

# 只用三个波长共同存在的层数
common_layers = sorted(set.intersection(*[set(results_all[w].keys())
                                          for w in WAVELENGTHS_NM_TO_COMPARE]))

if not common_layers:
    print("⚠ No common layers across wavelengths — skipping comparison.")
else:
    layer_counts = np.asarray(common_layers, dtype=np.int32)

    # 收集三波长各指标: shape (n_wl, n_layers)
    def _collect(metric_name, reducer=None):
        arr = np.zeros((len(WAVELENGTHS_NM_TO_COMPARE), len(common_layers)), dtype=np.float64)
        for i, wl in enumerate(WAVELENGTHS_NM_TO_COMPARE):
            for j, nl in enumerate(common_layers):
                val = results_all[wl][nl][metric_name]
                if reducer is not None:
                    val = float(reducer(val))
                arr[i, j] = float(val)
        return arr

    snr_mat        = _collect("snr_db_mean")
    mode_iso_mat   = _collect("mode_isolation_db_mean")
    target_roi_mat = _collect("target_all_roi_db", reducer=np.mean)
    il_mat         = _collect("insertion_loss_db_mean")

    wl_colors = ["tab:green", "tab:orange", "tab:red", "tab:blue", "tab:purple"]
    wl_markers = ["o", "s", "^", "D", "v"]

    def _plot_compare(ax, mat, ylabel, title):
        for i, wl in enumerate(WAVELENGTHS_NM_TO_COMPARE):
            c = wl_colors[i % len(wl_colors)]
            m = wl_markers[i % len(wl_markers)]
            ax.plot(layer_counts, mat[i], marker=m, color=c,
                    linewidth=2, markersize=8, label=f"λ={wl:.0f} nm")
        ax.set_xlabel("Number of Layers")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks(layer_counts)
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.legend(fontsize=10)

    # ---- 综合对比图 (2×2) ----
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    _plot_compare(axes[0, 0], snr_mat,        "SNR (dB)",             "SNR vs. Layer Count")
    _plot_compare(axes[0, 1], mode_iso_mat,   "Mode Isolation (dB)",  "Mode Isolation vs. Layer Count")
    _plot_compare(axes[1, 0], target_roi_mat, "Target/All ROI (dB)",  "Target/All ROI vs. Layer Count")
    _plot_compare(axes[1, 1], il_mat,         "Insertion Loss (dB)",  "Insertion Loss vs. Layer Count")
    fig.suptitle(f"Wavelength Comparison: {' vs. '.join(f'{w:.0f} nm' for w in WAVELENGTHS_NM_TO_COMPARE)}",
                 fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _p1 = comparison_dir / f"wl_comparison_grid_{cmp_tag}.png"
    fig.savefig(_p1, dpi=300, bbox_inches="tight"); plt.close(fig)
    print(f"✔ Grid comparison -> {_p1}")

    # ---- 单独大图：每指标一张 ----
    def _single_plot(mat, ylabel, title, fname, colorset=None):
        fig, ax = plt.subplots(figsize=(8, 5))
        _plot_compare(ax, mat, ylabel, title)
        fig.tight_layout()
        fig.savefig(comparison_dir / fname, dpi=300, bbox_inches="tight")
        plt.close(fig)

    _single_plot(snr_mat,        "SNR (dB)",             "SNR vs. Layer Count (per wavelength)",
                 f"compare_snr_{cmp_tag}.png")
    _single_plot(mode_iso_mat,   "Mode Isolation (dB)",  "Mode Isolation vs. Layer Count (per wavelength)",
                 f"compare_mode_iso_{cmp_tag}.png")
    _single_plot(target_roi_mat, "Target/All ROI (dB)",  "Target/All ROI vs. Layer Count (per wavelength)",
                 f"compare_target_roi_{cmp_tag}.png")
    _single_plot(il_mat,         "Insertion Loss (dB)",  "Insertion Loss vs. Layer Count (per wavelength)",
                 f"compare_il_{cmp_tag}.png")
    print(f"✔ 4 individual comparison line charts saved -> {comparison_dir}")

    # ---- 条形图：固定层数下三波长对比（选最深层数） ----
    best_nl = common_layers[-1]
    best_idx = common_layers.index(best_nl)
    metrics_labels = ["SNR", "Mode Iso", "Target/All ROI", "IL"]
    metrics_data = [snr_mat[:, best_idx], mode_iso_mat[:, best_idx],
                    target_roi_mat[:, best_idx], il_mat[:, best_idx]]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(metrics_labels))
    width = 0.25
    for i, wl in enumerate(WAVELENGTHS_NM_TO_COMPARE):
        vals = [metrics_data[k][i] for k in range(len(metrics_labels))]
        offset = (i - (len(WAVELENGTHS_NM_TO_COMPARE) - 1) / 2.0) * width
        c = wl_colors[i % len(wl_colors)]
        bars = ax.bar(x + offset, vals, width, label=f"λ={wl:.0f} nm", color=c, alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        textcoords="offset points", xytext=(0, 5),
                        ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(metrics_labels)
    ax.set_ylabel("dB")
    ax.set_title(f"Wavelength Comparison @ {best_nl} layers")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    _p_bar = comparison_dir / f"compare_bar_layers{best_nl}_{cmp_tag}.png"
    fig.savefig(_p_bar, dpi=300, bbox_inches="tight"); plt.close(fig)
    print(f"✔ Bar comparison @{best_nl}L -> {_p_bar}")

    # ---- 综合 .mat 保存 ----
    savemat(str(comparison_dir / f"wl_comparison_{cmp_tag}.mat"), {
        "wavelengths_nm": np.asarray(WAVELENGTHS_NM_TO_COMPARE, dtype=np.float64),
        "layers": layer_counts.astype(np.float64),
        "snr_db_mean":                 snr_mat,        # (n_wl, n_layers)
        "mode_isolation_db_mean":      mode_iso_mat,
        "target_all_roi_db_mean":      target_roi_mat,
        "insertion_loss_db_mean":      il_mat,
    })
    print(f"✔ Comparison .mat saved -> {comparison_dir / f'wl_comparison_{cmp_tag}.mat'}")

    # ---- 打印文本表格 ----
    print("\n" + "=" * 72)
    print(f"{'Metric':<20} " + " ".join(f"{f'λ={w:.0f}nm@{best_nl}L':<15}" for w in WAVELENGTHS_NM_TO_COMPARE))
    print("-" * 72)
    for name, data in zip(metrics_labels, metrics_data):
        print(f"{name:<20} " + " ".join(f"{v:<15.3f}" for v in data))
    print("=" * 72)

print("\n✅ All outputs saved successfully!")
print(f"   Top-level:  {RUN_ROOT}")
print(f"   Comparison: {RUN_ROOT / 'comparison'}")
for wl in WAVELENGTHS_NM_TO_COMPARE:
    print(f"   λ={wl:.0f}nm:   {per_wl_run_dirs[wl]}")
