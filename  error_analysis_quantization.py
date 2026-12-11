"""Numerical phase-quantization robustness analysis for a trained multi-wavelength ODNN.

This script is designed for checkpoints produced by the supplied training code.
It quantizes every trained phase plane, evaluates the existing ODNN metrics, and
computes a mode-amplitude error from the detector ROI energies.

Edit the parameter block below, then run:

    python quantization_analysis_revised.py

Bit depth 0 means the original floating-point checkpoint phase and is used only
as the reference. Bit depths 1--8 round that raw phase to a grid with spacing
2*pi / 2**bit_depth without applying modulo 2*pi.

IMPORTANT: this is a numerical quantization-robustness test. It is not a
physical simulation of a real 8-bit SLM restricted to a 0--2*pi phase stroke.
The raw checkpoint may contain multiple 2*pi orders, and this script deliberately
preserves those orders when testing finite numerical resolution.
"""

from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path
from typing import Any, Iterable

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.io import savemat

from odnn_io import load_complex_modes_from_mat
from odnn_multiwl_metrices import evaluate_multiwl_comprehensive_metrics
from odnn_multiwl_model import D2NNModelMultiWL
from odnn_processing import pad_field_to_layer


TWO_PI = 2.0 * np.pi
EPS = 1e-12


# ============================================================
# Parameters: edit only this block
# ============================================================
CHECKPOINT_PATH = Path(
    "results/0deployment/1wl_654.0nm_sp198.0nm_base0_ls285_out_500_zp130000um_z44774um_pr0.5_c15_mr0.15_20260916_134007/checkpoints/multiwl_2L_m6_1wl_654nm_sp198.0nm.pth"
)
MAT_FILE = Path("data/mmf_6modes_GRIN_141_PD1.20.mat")
OUTPUT_DIR = Path("results_quantization_analysis/2L")

# 0 is the original floating-point phase reference.
BITS_LIST = [0, 1, 2, 3, 4, 5, 6, 7, 8]

DEVICE = "cuda:7" if torch.cuda.is_available() else "cpu"
SEED = 424242

# "all": average over every wavelength.
# "base": evaluate only the checkpoint's base wavelength.
# An integer string such as "0" or "1": evaluate that wavelength index.
AMP_WAVELENGTH = "all"

EXPORT_MASKS = False
STRICT_DETERMINISTIC = True


def set_reproducibility(seed: int, strict: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=not strict)


def require(meta: dict[str, Any], key: str) -> Any:
    if key not in meta:
        raise KeyError(f"Checkpoint metadata does not contain required key: {key!r}")
    return meta[key]


def build_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[D2NNModelMultiWL, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "state_dict" not in checkpoint or "meta" not in checkpoint:
        raise KeyError("Expected checkpoint keys 'state_dict' and 'meta'.")

    meta = checkpoint["meta"]
    wavelengths = np.asarray(require(meta, "wavelengths"), dtype=np.float32).reshape(-1)

    model = D2NNModelMultiWL(
        num_layers=int(require(meta, "num_layers")),
        layer_size=int(require(meta, "layer_size")),
        z_layers=float(require(meta, "z_layers")),
        z_prop=float(require(meta, "z_prop")),
        pixel_size=float(require(meta, "pixel_size")),
        wavelengths=wavelengths,
        device=device,
        padding_ratio=float(require(meta, "padding_ratio")),
        z_input_to_first=float(require(meta, "z_input_to_first")),
        base_wavelength_idx=int(require(meta, "base_wavelength_idx")),
        out_size=int(require(meta, "out_size")),
        padding_ratio_out=float(require(meta, "padding_ratio_out")),
    ).to(device)

    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, meta


def normalize_mmf_modes(eigenmodes: np.ndarray, num_modes: int) -> torch.Tensor:
    """Match the global amplitude normalization used by the training script."""
    if eigenmodes.ndim != 3:
        raise ValueError(f"Expected eigenmodes with shape (H, W, M), got {eigenmodes.shape}.")
    if eigenmodes.shape[2] < num_modes:
        raise ValueError(
            f"Mode file contains {eigenmodes.shape[2]} modes, but checkpoint needs {num_modes}."
        )

    modes = eigenmodes[:, :, :num_modes].transpose(2, 0, 1)
    amplitude = np.abs(modes)
    amplitude = (amplitude - amplitude.min()) / (amplitude.max() - amplitude.min() + EPS)
    normalized = amplitude * np.exp(1j * np.angle(modes))
    return torch.from_numpy(normalized.astype(np.complex64))


def default_training_regions(
    out_size: int,
    num_modes: int,
    num_wavelengths: int,
    radius: int,
    margin_ratio: float,
) -> list[tuple[int, int, int, int]]:
    """Reproduce generate_detector_patterns_multiwl from the training script.

    The training code uses margin_ratio for the horizontal margin and a fixed
    0.35 * output size for the vertical margin.
    """
    margin_x = max(int(out_size * margin_ratio), radius + 5)
    margin_y = max(int(out_size * 0.35), radius + 5)
    xs = np.linspace(margin_x, out_size - 1 - margin_x, num_modes)
    ys = np.linspace(margin_y, out_size - 1 - margin_y, num_wavelengths)

    regions: list[tuple[int, int, int, int]] = []
    for mode_index in range(num_modes):
        for wavelength_index in range(num_wavelengths):
            cx = int(round(xs[mode_index]))
            cy = int(round(ys[wavelength_index]))
            regions.append(
                (
                    max(0, cx - radius),
                    min(out_size, cx + radius),
                    max(0, cy - radius),
                    min(out_size, cy + radius),
                )
            )
    return regions


def build_evaluation_regions(
    meta: dict[str, Any],
    eigenmodes: np.ndarray,
    mode_info: Any,
) -> list[tuple[int, int, int, int]]:
    num_modes = int(require(meta, "num_modes"))
    num_wavelengths = int(require(meta, "num_wavelengths"))
    out_size = int(require(meta, "out_size"))
    focus_radius = int(require(meta, "circle_focus_radius"))
    label_config = meta.get("label_config")

    if label_config:
        try:
            from label_designer import generate_labels
        except ImportError as exc:
            raise ImportError(
                "This checkpoint contains label_config, so label_designer.py must be importable."
            ) from exc

        result = generate_labels(
            out_size=out_size,
            num_modes=num_modes,
            num_wavelengths=num_wavelengths,
            label_config=label_config,
            modes_field=eigenmodes,
            mode_info=mode_info,
            show_debug=False,
            debug_save_path=None,
        )
        regions = result[1]
    else:
        regions = default_training_regions(
            out_size=out_size,
            num_modes=num_modes,
            num_wavelengths=num_wavelengths,
            radius=focus_radius,
            margin_ratio=float(require(meta, "margin_ratio")),
        )

    expected = num_modes * num_wavelengths
    if len(regions) != expected:
        raise ValueError(f"Expected {expected} evaluation regions, got {len(regions)}.")
    return [tuple(map(int, region)) for region in regions]


def circle_mask(height: int, width: int, radius: float, device: torch.device) -> torch.Tensor:
    yy, xx = torch.meshgrid(
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    )
    cy = (height - 1) / 2.0
    cx = (width - 1) / 2.0
    return (((yy - cy) ** 2 + (xx - cx) ** 2) <= radius**2).to(torch.float32)


def parse_amp_wavelengths(spec: str, base_index: int, count: int) -> list[int]:
    normalized = spec.strip().lower()
    if normalized == "all":
        return list(range(count))
    if normalized == "base":
        return [base_index]
    try:
        index = int(normalized)
    except ValueError as exc:
        raise ValueError("--amp-wavelength must be 'all', 'base', or an integer index.") from exc
    if not 0 <= index < count:
        raise ValueError(f"Wavelength index {index} is outside [0, {count - 1}].")
    return [index]


@torch.inference_mode()
def evaluate_amplitude_error(
    model: D2NNModelMultiWL,
    mmf_modes: torch.Tensor,
    evaluation_regions: list[tuple[int, int, int, int]],
    detect_radius: int,
    layer_size: int,
    num_modes: int,
    num_wavelengths: int,
    wavelength_indices: Iterable[int],
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Evaluate normalized mode-amplitude error and ROI optical efficiency.

    For each input mode and evaluated wavelength, the square roots of the mode
    ROI energies form an amplitude vector. The vector is L2-normalized and
    compared with the ideal one-hot mode vector using mean absolute error.
    """
    selected = list(wavelength_indices)
    error_by_wavelength = np.full(num_wavelengths, np.nan, dtype=np.float64)
    efficiency_by_wavelength = np.full(num_wavelengths, np.nan, dtype=np.float64)
    errors: dict[int, list[float]] = {index: [] for index in selected}
    efficiencies: dict[int, list[float]] = {index: [] for index in selected}

    target = np.eye(num_modes, dtype=np.float64)
    for mode_index in range(num_modes):
        field = mmf_modes[mode_index].to(device=device, dtype=torch.complex64)
        padded = pad_field_to_layer(field, layer_size)
        model_input = padded[None, None].repeat(1, num_wavelengths, 1, 1).contiguous()
        intensity = model(model_input)[0]

        for wavelength_index in selected:
            image = intensity[wavelength_index].to(torch.float32)
            total_energy = max(float(image.sum().item()), EPS)
            roi_energies = np.zeros(num_modes, dtype=np.float64)

            for output_mode in range(num_modes):
                region_index = output_mode * num_wavelengths + wavelength_index
                x0, x1, y0, y1 = evaluation_regions[region_index]
                patch = image[y0:y1, x0:x1]
                mask = circle_mask(
                    patch.shape[-2], patch.shape[-1], float(detect_radius), device
                )
                roi_energies[output_mode] = max(float((patch * mask).sum().item()), 0.0)

            amplitude = np.sqrt(roi_energies)
            amplitude /= np.linalg.norm(amplitude) + EPS
            errors[wavelength_index].append(
                float(np.mean(np.abs(target[mode_index] - amplitude)))
            )
            efficiencies[wavelength_index].append(float(roi_energies.sum() / total_energy))

    for index in selected:
        error_by_wavelength[index] = float(np.mean(errors[index]))
        efficiency_by_wavelength[index] = float(np.mean(efficiencies[index]))

    return (
        float(np.nanmean(error_by_wavelength)),
        float(np.nanmean(efficiency_by_wavelength)),
        error_by_wavelength,
        efficiency_by_wavelength,
    )


def quantize_phase(phase: torch.Tensor, bit_depth: int) -> torch.Tensor:
    """Return the exact float phase or round it on an unwrapped phase grid.

    ``bit_depth == 0`` returns the unmodified checkpoint value. For positive
    bit depths, the grid spacing is ``2*pi / 2**bit_depth``. No modulo or
    remainder operation is applied before or after rounding, so integer 2*pi
    orders learned by the multi-wavelength model are retained.

    This measures numerical quantization robustness; it does not model the
    finite 0--2*pi stroke or wavelength-dependent LUT of a physical SLM.
    """
    if bit_depth < 0:
        raise ValueError("Bit depth cannot be negative.")

    if bit_depth == 0:
        return phase.clone()

    levels = 2**bit_depth
    step = TWO_PI / levels
    return torch.round(phase / step) * step


def set_model_phases(
    model: D2NNModelMultiWL,
    original_phases: list[torch.Tensor],
    bit_depth: int,
) -> None:
    """Set exact checkpoint phases (0 bit) or independently rounded raw phases."""
    if len(model.layers) != len(original_phases):
        raise ValueError(
            f"Phase-layer count mismatch: model has {len(model.layers)} layers, "
            f"but {len(original_phases)} phase tensors were saved."
        )

    with torch.no_grad():
        for layer_index, (layer, original_phase) in enumerate(
            zip(model.layers, original_phases)
        ):
            if not hasattr(layer, "phase"):
                raise AttributeError(
                    f"Model layer {layer_index} does not contain a phase parameter."
                )
            if layer.phase.shape != original_phase.shape:
                raise ValueError(
                    f"Phase shape mismatch at layer {layer_index}: "
                    f"model={tuple(layer.phase.shape)}, "
                    f"saved={tuple(original_phase.shape)}."
                )

            layer.phase.copy_(quantize_phase(original_phase, bit_depth))


def set_wrapped_float_phases(
    model: D2NNModelMultiWL,
    original_phases: list[torch.Tensor],
) -> None:
    """Diagnostic only: replace each raw phase by raw_phase modulo 2*pi."""
    if len(model.layers) != len(original_phases):
        raise ValueError(
            f"Phase-layer count mismatch: model has {len(model.layers)} layers, "
            f"but {len(original_phases)} phase tensors were saved."
        )

    with torch.no_grad():
        for layer_index, (layer, original_phase) in enumerate(
            zip(model.layers, original_phases)
        ):
            if not hasattr(layer, "phase"):
                raise AttributeError(
                    f"Model layer {layer_index} does not contain a phase parameter."
                )
            if layer.phase.shape != original_phase.shape:
                raise ValueError(
                    f"Phase shape mismatch at layer {layer_index}: "
                    f"model={tuple(layer.phase.shape)}, "
                    f"saved={tuple(original_phase.shape)}."
                )
            layer.phase.copy_(torch.remainder(original_phase, TWO_PI))


def phase_error_statistics(
    model: D2NNModelMultiWL,
    original_phases: list[torch.Tensor],
) -> tuple[float, float]:
    """Return element-weighted mean/max absolute phase error in radians."""
    error_sum = 0.0
    error_max = 0.0
    element_count = 0
    for layer, original_phase in zip(model.layers, original_phases):
        error = torch.abs(layer.phase.detach() - original_phase)
        error_sum += float(error.sum(dtype=torch.float64).item())
        error_max = max(error_max, float(error.max().item()))
        element_count += error.numel()
    if element_count == 0:
        raise ValueError("No phase elements were found when computing quantization error.")
    return error_sum / element_count, error_max


def evaluate_current_phases(
    model: D2NNModelMultiWL,
    evaluation_regions: list[tuple[int, int, int, int]],
    detect_radius: int,
    device: torch.device,
    num_modes: int,
    num_wavelengths: int,
    wavelengths: np.ndarray,
    mmf_modes: torch.Tensor,
    layer_size: int,
    amp_wavelength_indices: Iterable[int],
) -> tuple[dict[str, Any], float, float, np.ndarray, np.ndarray]:
    """Run the unchanged ODNN metrics and amplitude-error evaluation."""
    metrics = evaluate_multiwl_comprehensive_metrics(
        model,
        evaluation_regions,
        detect_radius=detect_radius,
        device=device,
        num_modes=num_modes,
        num_wavelengths=num_wavelengths,
        wavelengths_m=wavelengths,
        mmf_modes=mmf_modes,
        layer_size=layer_size,
    )
    amp_error, efficiency, amp_wl, efficiency_wl = evaluate_amplitude_error(
        model=model,
        mmf_modes=mmf_modes,
        evaluation_regions=evaluation_regions,
        detect_radius=detect_radius,
        layer_size=layer_size,
        num_modes=num_modes,
        num_wavelengths=num_wavelengths,
        wavelength_indices=amp_wavelength_indices,
        device=device,
    )
    return metrics, amp_error, efficiency, amp_wl, efficiency_wl


def metric_value(metrics: dict[str, Any], key: str) -> float:
    if key not in metrics:
        raise KeyError(f"Metric function did not return expected key: {key!r}")
    return float(metrics[key])


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def apply_publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 18,
            "axes.labelsize": 18,
            "axes.titlesize": 18,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "legend.fontsize": 18,
            "axes.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def finish_axis(axis: plt.Axes) -> None:
    axis.grid(axis="y", color="#D9E1E8", linewidth=0.7, alpha=0.8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(direction="out", length=3, width=0.8)


def save_amplitude_insertion_loss_figure(
    output_dir: Path,
    bits: np.ndarray,
    amplitude_error: np.ndarray,
    insertion_loss_db: np.ndarray,
) -> None:
    apply_publication_style()
    figure, ax_amplitude = plt.subplots(figsize=(7.2, 4.8))
    ax_insertion_loss = ax_amplitude.twinx()
    quantized = bits > 0

    # Amplitude error uses the left y-axis; insertion loss uses the right y-axis.
    amplitude_line = ax_amplitude.plot(
        bits[quantized],
        amplitude_error[quantized],
        color="#B44949",
        marker="o",
        markersize=4.2,
        linewidth=1.6,
        label="Mean amplitude error, quantized",
    )[0]
    insertion_loss_line = ax_insertion_loss.plot(
        bits[quantized],
        insertion_loss_db[quantized],
        color="#176BA3",
        marker="s",
        markersize=4.0,
        linewidth=1.6,
        label="Insertion loss, quantized",
    )[0]

    legend_handles = [amplitude_line, insertion_loss_line]
    if np.any(bits == 0):
        amplitude_float_line = ax_amplitude.axhline(
            float(amplitude_error[bits == 0][0]),
            color="#B44949",
            linewidth=1.1,
            linestyle="--",
            alpha=0.75,
            label="Amplitude error, float reference",
        )
        insertion_loss_float_line = ax_insertion_loss.axhline(
            float(insertion_loss_db[bits == 0][0]),
            color="#176BA3",
            linewidth=1.1,
            linestyle="--",
            alpha=0.75,
            label="Insertion loss, float reference",
        )
        legend_handles.extend([amplitude_float_line, insertion_loss_float_line])

    ax_amplitude.set_xlabel("Phase bit depth")
    ax_amplitude.set_ylabel("Mean amplitude error", color="#B44949")
    ax_insertion_loss.set_ylabel("Insertion loss (dB)", color="#176BA3")
    ax_amplitude.tick_params(axis="y", colors="#B44949")
    ax_insertion_loss.tick_params(
        axis="y", colors="#176BA3", direction="out", length=3, width=0.8
    )
    ax_amplitude.set_xticks(bits[quantized])

    finish_axis(ax_amplitude)
    ax_amplitude.spines["left"].set_color("#B44949")
    ax_insertion_loss.spines["top"].set_visible(False)
    ax_insertion_loss.spines["right"].set_visible(True)
    ax_insertion_loss.spines["right"].set_color("#176BA3")
    ax_insertion_loss.legend(
        handles=legend_handles,
        frameon=False,
        loc="best",
        fontsize=11,
    )

    figure.tight_layout(pad=0.7)
    for suffix in ("png", "pdf", "svg"):
        figure.savefig(
            output_dir / f"amplitude_error_insertion_loss_vs_bit_depth.{suffix}",
            dpi=600 if suffix == "png" else None,
            bbox_inches="tight",
        )
    plt.close(figure)


def save_overview_figure(
    output_dir: Path,
    bits: np.ndarray,
    arrays: dict[str, np.ndarray],
) -> None:
    apply_publication_style()
    panels = [
        ("snr_db", "SNR (dB)", "#176BA3"),
        ("mode_isolation_db", "Mode isolation (dB)", "#238272"),
        ("wavelength_isolation_db", "Wavelength isolation (dB)", "#D18A28"),
        ("insertion_loss_db", "Insertion loss (dB)", "#176BA3"),
        ("optical_efficiency_percent", "Optical efficiency (%)", "#3B8EA5"),
        ("amplitude_error", "Mean amplitude error", "#B44949"),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True)
    labels = ["Float" if bit == 0 else str(bit) for bit in bits]
    for axis, (key, ylabel, color) in zip(axes.flat, panels):
        axis.plot(bits, arrays[key], color=color, marker="o", markersize=3.5, linewidth=1.4)
        axis.set_ylabel(ylabel)
        axis.set_xticks(bits)
        axis.set_xticklabels(labels)
        finish_axis(axis)
    for axis in axes[1]:
        axis.set_xlabel("Phase bit depth")
    figure.tight_layout(pad=0.7, w_pad=1.0, h_pad=1.0)
    figure.savefig(output_dir / "quantization_metrics_overview.png", dpi=600, bbox_inches="tight")
    figure.savefig(output_dir / "quantization_metrics_overview.pdf", bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    checkpoint_path = CHECKPOINT_PATH.expanduser().resolve()
    mat_file = MAT_FILE.expanduser().resolve()
    output_dir = OUTPUT_DIR.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not mat_file.is_file():
        raise FileNotFoundError(f"MMF mode file not found: {mat_file}")

    bits = np.asarray(BITS_LIST, dtype=np.int32)
    if bits.size == 0 or np.any(bits < 0):
        raise ValueError("BITS_LIST must contain one or more non-negative integers.")
    if len(np.unique(bits)) != len(bits):
        raise ValueError("BITS_LIST contains duplicate values.")

    set_reproducibility(SEED, STRICT_DETERMINISTIC)
    device = torch.device(DEVICE)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but CUDA is unavailable: {device}")

    print(f"Device: {device}")
    print(
        "Analysis scope: numerical phase-quantization robustness (raw phase is "
        "not wrapped); this is NOT a physical 0--2*pi SLM simulation."
    )
    model, meta = build_model_from_checkpoint(checkpoint_path, device)
    num_layers = int(require(meta, "num_layers"))
    layer_size = int(require(meta, "layer_size"))
    num_modes = int(require(meta, "num_modes"))
    num_wavelengths = int(require(meta, "num_wavelengths"))
    wavelengths = np.asarray(require(meta, "wavelengths"), dtype=np.float32).reshape(-1)
    base_wavelength_index = int(require(meta, "base_wavelength_idx"))
    detect_radius = int(require(meta, "circle_detectsize")) // 2

    if len(model.layers) != num_layers:
        raise ValueError(f"Model has {len(model.layers)} phase layers, metadata says {num_layers}.")

    eigenmodes, mode_info = load_complex_modes_from_mat(str(mat_file), key="modes_field")
    mmf_modes = normalize_mmf_modes(eigenmodes, num_modes)
    evaluation_regions = build_evaluation_regions(meta, eigenmodes, mode_info)
    amp_wavelength_indices = parse_amp_wavelengths(
        AMP_WAVELENGTH, base_wavelength_index, num_wavelengths
    )

    # Preserve the checkpoint parameters exactly. Do not wrap them here:
    # wavelength-dependent phase scaling can make pre-scaling modulo non-equivalent.
    original_phases = [
        layer.phase.detach().clone() for layer in model.layers
    ]
    rows: list[dict[str, Any]] = []
    amp_per_wavelength = np.full((len(bits), num_wavelengths), np.nan, dtype=np.float64)
    efficiency_per_wavelength = np.full_like(amp_per_wavelength, np.nan)

    try:
        for row_index, bit_depth in enumerate(bits.tolist()):
            # Every bit depth is generated independently from the checkpoint
            # phases, so results do not depend on BITS_LIST ordering.
            set_model_phases(model, original_phases, bit_depth)
            phase_error_mean, phase_error_max = phase_error_statistics(
                model, original_phases
            )

            if bit_depth == 0:
                print(
                    "Float-reference maximum phase-parameter difference: "
                    f"{phase_error_max:.9e}"
                )
                if phase_error_max != 0.0:
                    raise RuntimeError(
                        "The float-reference phase parameters do not exactly "
                        "match the checkpoint."
                    )
            else:
                step_rad = TWO_PI / (2**bit_depth)
                tolerance = 16.0 * np.finfo(np.float32).eps * max(1.0, step_rad)
                if phase_error_max > 0.5 * step_rad + tolerance:
                    raise RuntimeError(
                        f"{bit_depth}-bit quantization error exceeds half a step: "
                        f"max={phase_error_max:.9e} rad, "
                        f"half_step={0.5 * step_rad:.9e} rad. "
                        "A modulo/remainder or another phase transformation may still be active."
                    )

            print(
                f"{bit_depth}-bit phase quantization error | "
                f"mean={phase_error_mean:.9e} rad | "
                f"max={phase_error_max:.9e} rad"
            )

            metrics, amp_error, efficiency, amp_wl, efficiency_wl = (
                evaluate_current_phases(
                    model=model,
                    evaluation_regions=evaluation_regions,
                    detect_radius=detect_radius,
                    device=device,
                    num_modes=num_modes,
                    num_wavelengths=num_wavelengths,
                    wavelengths=wavelengths,
                    mmf_modes=mmf_modes,
                    layer_size=layer_size,
                    amp_wavelength_indices=amp_wavelength_indices,
                )
            )
            amp_per_wavelength[row_index] = amp_wl
            efficiency_per_wavelength[row_index] = efficiency_wl

            levels = 0 if bit_depth == 0 else 2**bit_depth
            step_rad = 0.0 if bit_depth == 0 else TWO_PI / levels
            row = {
                "bit_depth": bit_depth,
                "phase_levels": levels,
                "phase_step_rad": step_rad,
                "phase_step_deg": np.degrees(step_rad),
                "phase_error_mean_rad": phase_error_mean,
                "phase_error_max_rad": phase_error_max,
                "snr_db": metric_value(metrics, "snr_db_mean"),
                "mode_isolation_db": metric_value(metrics, "mode_isolation_db_mean"),
                "wavelength_isolation_db": metric_value(
                    metrics, "wavelength_isolation_db_mean"
                ),
                "insertion_loss_db": metric_value(metrics, "insertion_loss_db_mean"),
                "amplitude_error": amp_error,
                "optical_efficiency": efficiency,
            }
            rows.append(row)
            label = "float" if bit_depth == 0 else f"{bit_depth}-bit"
            print(
                f"{label:>8s} | SNR {row['snr_db']:+.3f} dB | "
                f"MI {row['mode_isolation_db']:+.3f} dB | "
                f"WLI {row['wavelength_isolation_db']:+.3f} dB | "
                f"AmpErr {amp_error:.6f} | eta {100.0 * efficiency:.3f}%"
            )
    finally:
        # Restore the exact checkpoint state even if evaluation fails.
        set_model_phases(model, original_phases, 0)

    # ------------------------------------------------------------
    # Diagnostic control: raw float vs wrapped float vs 8-bit no-wrap.
    # These three cases are always evaluated, independently of BITS_LIST.
    # ------------------------------------------------------------
    diagnostic_rows: list[dict[str, Any]] = []
    diagnostic_amp_per_wavelength = np.full(
        (3, num_wavelengths), np.nan, dtype=np.float64
    )
    diagnostic_efficiency_per_wavelength = np.full_like(
        diagnostic_amp_per_wavelength, np.nan
    )
    diagnostic_setters = [
        ("raw-float", lambda: set_model_phases(model, original_phases, 0)),
        ("wrapped-float", lambda: set_wrapped_float_phases(model, original_phases)),
        ("8-bit-no-wrap", lambda: set_model_phases(model, original_phases, 8)),
    ]

    try:
        print("\nDiagnostic comparison: raw-float / wrapped-float / 8-bit-no-wrap")
        for diagnostic_index, (case_name, setter) in enumerate(diagnostic_setters):
            setter()
            phase_error_mean, phase_error_max = phase_error_statistics(
                model, original_phases
            )
            metrics, amp_error, efficiency, amp_wl, efficiency_wl = (
                evaluate_current_phases(
                    model=model,
                    evaluation_regions=evaluation_regions,
                    detect_radius=detect_radius,
                    device=device,
                    num_modes=num_modes,
                    num_wavelengths=num_wavelengths,
                    wavelengths=wavelengths,
                    mmf_modes=mmf_modes,
                    layer_size=layer_size,
                    amp_wavelength_indices=amp_wavelength_indices,
                )
            )
            diagnostic_amp_per_wavelength[diagnostic_index] = amp_wl
            diagnostic_efficiency_per_wavelength[diagnostic_index] = efficiency_wl
            diagnostic_row = {
                "case": case_name,
                "phase_error_mean_rad_vs_raw": phase_error_mean,
                "phase_error_max_rad_vs_raw": phase_error_max,
                "snr_db": metric_value(metrics, "snr_db_mean"),
                "mode_isolation_db": metric_value(metrics, "mode_isolation_db_mean"),
                "wavelength_isolation_db": metric_value(
                    metrics, "wavelength_isolation_db_mean"
                ),
                "insertion_loss_db": metric_value(metrics, "insertion_loss_db_mean"),
                "amplitude_error": amp_error,
                "optical_efficiency": efficiency,
            }
            diagnostic_rows.append(diagnostic_row)
            print(
                f"{case_name:>15s} | SNR {diagnostic_row['snr_db']:+.3f} dB | "
                f"AmpErr {amp_error:.6f} | eta {100.0 * efficiency:.3f}% | "
                f"phase mean/max error {phase_error_mean:.6e}/{phase_error_max:.6e} rad"
            )
    finally:
        set_model_phases(model, original_phases, 0)

    save_csv(output_dir / "quantization_results.csv", rows)
    save_csv(output_dir / "diagnostic_comparison.csv", diagnostic_rows)
    result_arrays = {
        "snr_db": np.asarray([row["snr_db"] for row in rows]),
        "mode_isolation_db": np.asarray([row["mode_isolation_db"] for row in rows]),
        "wavelength_isolation_db": np.asarray(
            [row["wavelength_isolation_db"] for row in rows]
        ),
        "insertion_loss_db": np.asarray([row["insertion_loss_db"] for row in rows]),
        "amplitude_error": np.asarray([row["amplitude_error"] for row in rows]),
        "optical_efficiency": np.asarray([row["optical_efficiency"] for row in rows]),
    }
    result_arrays["optical_efficiency_percent"] = 100.0 * result_arrays["optical_efficiency"]

    savemat(
        output_dir / "quantization_results.mat",
        {
            "bits": bits,
            "phase_levels": np.asarray([row["phase_levels"] for row in rows]),
            "phase_step_rad": np.asarray([row["phase_step_rad"] for row in rows]),
            "phase_step_deg": np.asarray([row["phase_step_deg"] for row in rows]),
            "phase_error_mean_rad": np.asarray(
                [row["phase_error_mean_rad"] for row in rows]
            ),
            "phase_error_max_rad": np.asarray(
                [row["phase_error_max_rad"] for row in rows]
            ),
            **result_arrays,
            "amplitude_error_per_wavelength": amp_per_wavelength,
            "optical_efficiency_per_wavelength": efficiency_per_wavelength,
            "wavelengths_m": wavelengths.astype(np.float64),
            "amplitude_wavelength_indices": np.asarray(amp_wavelength_indices, dtype=np.int32),
            "num_layers": np.asarray([num_layers], dtype=np.int32),
            "num_modes": np.asarray([num_modes], dtype=np.int32),
        },
    )

    savemat(
        output_dir / "diagnostic_comparison.mat",
        {
            "case_names": np.asarray(
                [row["case"] for row in diagnostic_rows], dtype=object
            ),
            "phase_error_mean_rad_vs_raw": np.asarray(
                [row["phase_error_mean_rad_vs_raw"] for row in diagnostic_rows]
            ),
            "phase_error_max_rad_vs_raw": np.asarray(
                [row["phase_error_max_rad_vs_raw"] for row in diagnostic_rows]
            ),
            "snr_db": np.asarray([row["snr_db"] for row in diagnostic_rows]),
            "mode_isolation_db": np.asarray(
                [row["mode_isolation_db"] for row in diagnostic_rows]
            ),
            "wavelength_isolation_db": np.asarray(
                [row["wavelength_isolation_db"] for row in diagnostic_rows]
            ),
            "insertion_loss_db": np.asarray(
                [row["insertion_loss_db"] for row in diagnostic_rows]
            ),
            "amplitude_error": np.asarray(
                [row["amplitude_error"] for row in diagnostic_rows]
            ),
            "optical_efficiency": np.asarray(
                [row["optical_efficiency"] for row in diagnostic_rows]
            ),
            "amplitude_error_per_wavelength": diagnostic_amp_per_wavelength,
            "optical_efficiency_per_wavelength": diagnostic_efficiency_per_wavelength,
            "wavelengths_m": wavelengths.astype(np.float64),
        },
    )

    json_payload = {
        "analysis_scope": (
            "Numerical phase-quantization robustness with no modulo/remainder for "
            "positive bit depths; not a physical 0--2*pi SLM simulation."
        ),
        "quantization_convention": (
            "bit_depth=0 keeps the raw checkpoint phase exactly; bit_depth>0 uses "
            "round(phase / (2*pi/2**bits)) * (2*pi/2**bits), with no wrapping."
        ),
        "checkpoint": str(checkpoint_path),
        "mat_file": str(mat_file),
        "device": str(device),
        "wavelengths_nm": [float(value * 1e9) for value in wavelengths],
        "amplitude_wavelength_indices": amp_wavelength_indices,
        "amplitude_error_definition": (
            "Mean absolute error between the L2-normalized square-root ROI-energy vector "
            "and the ideal one-hot mode vector, averaged over input modes and selected wavelengths."
        ),
        "diagnostic_comparison": diagnostic_rows,
        "results": rows,
    }
    (output_dir / "quantization_results.json").write_text(
        json.dumps(json_payload, indent=2), encoding="utf-8"
    )
    (output_dir / "diagnostic_comparison.json").write_text(
        json.dumps(
            {
                "analysis_scope": json_payload["analysis_scope"],
                "cases": diagnostic_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    save_amplitude_insertion_loss_figure(
        output_dir,
        bits,
        result_arrays["amplitude_error"],
        result_arrays["insertion_loss_db"],
    )
    save_overview_figure(output_dir, bits, result_arrays)


    if EXPORT_MASKS:
        masks: dict[str, np.ndarray] = {
            "phase_masks_float_raw": np.stack(
                [phase.detach().cpu().numpy() for phase in original_phases]
            ).astype(np.float32),
            "phase_masks_float_wrapped": np.stack(
                [
                    torch.remainder(phase, TWO_PI).detach().cpu().numpy()
                    for phase in original_phases
                ]
            ).astype(np.float32),
        }
        for bit_depth in bits.tolist():
            if bit_depth == 0:
                continue
            key = f"phase_masks_{bit_depth}bit"
            masks[key] = np.stack(
                [
                    quantize_phase(phase, bit_depth).detach().cpu().numpy()
                    for phase in original_phases
                ]
            ).astype(np.float32)
        savemat(output_dir / "quantized_phase_masks.mat", masks)

    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
