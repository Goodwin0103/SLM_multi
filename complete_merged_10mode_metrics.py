"""Complete missing metrics from saved propagation intensities."""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

from backfill_joint_metrics import calculate


ROOT = Path("results/10modes")
STEM = "8wl_1530.0nm_sp5.0nm_base0_ls300_out_400_dx8.0um_zp130mm_z80.0mm_zin91.5mm_pr0.5_c10_mr0.20_20261029_233213"
SOURCE = ROOT / STEM
MERGED = ROOT / f"{STEM}_merged_L1-L6"
M, L, W, radius, detect_radius = 10, 8, 400, 10, 12


def metrics_from_intensity(layer: int, reference: dict) -> dict:
    folders = list((SOURCE / "propagation_slices").glob(f"L{layer}_*"))
    if len(folders) != 1:
        raise ValueError(f"Expected one propagation folder for L{layer}, found {folders}")
    xs = np.linspace(80, W - 1 - 80, M)
    ys = np.linspace(80, W - 1 - 80, L)
    centers = [(round(xs[m]), round(ys[l])) for m in range(M) for l in range(L)]
    yy, xx = np.ogrid[:2 * radius, :2 * radius]
    mask = (yy - (2 * radius - 1) / 2) ** 2 + (xx - (2 * radius - 1) / 2) ** 2 <= detect_radius ** 2
    energy = np.zeros((M, L, L, M), dtype=np.float64)
    total = np.zeros((M, L), dtype=np.float64)
    for m in range(M):
        path = folders[0] / f"propagation_multiwl_mode{m+1}_L{layer}_mode{m+1}.mat"
        intensity = loadmat(path)["output_intensity"]
        if intensity.shape != (L, W, W):
            raise ValueError(f"Unexpected intensity shape in {path}: {intensity.shape}")
        total[m] = intensity.sum(axis=(1, 2))
        for roi_mode in range(M):
            for roi_wl in range(L):
                cx, cy = centers[roi_mode * L + roi_wl]
                energy[m, :, roi_wl, roi_mode] = intensity[:, cy-radius:cy+radius, cx-radius:cx+radius][:, mask].sum(axis=1)
    eps = 1e-12
    indices = np.arange(M)
    wl_indices = np.arange(L)
    target = energy[indices[:, None], wl_indices[None, :], wl_indices[None, :], indices[:, None]]
    same_wl = energy[indices[:, None], wl_indices[None, :], wl_indices[None, :], :]
    mode_iso = 10 * np.log10(np.maximum(target, eps) / np.maximum(same_wl.sum(axis=2) - target, eps))
    wl_wrong = energy.sum(axis=(2, 3)) - same_wl.sum(axis=2)
    wl_iso = 10 * np.log10(np.maximum(target, eps) / np.maximum(wl_wrong, eps))
    target_ratio = target.sum(axis=1) / np.maximum(energy.sum(axis=(1, 2, 3)), eps)
    target_db = 10 * np.log10(np.clip(target_ratio, eps, 1-eps) / np.clip(1-target_ratio, eps, 1))
    input_energy = reference["input_energy"].ravel()
    il = -10 * np.log10(np.maximum(total.sum(axis=1) / (input_energy * L), eps))
    snr = 10 * np.log10(np.maximum(target / np.maximum(total-target, eps), eps))
    same_ct = np.zeros((L, M, M))
    for l in range(L):
        rows = energy[:, l, l, :]
        same_ct[l] = rows / np.maximum(rows.sum(axis=1, keepdims=True), eps)
    wl_ct = np.zeros((M, L, L))
    for m in range(M):
        rows = energy[m, :, :, m]
        wl_ct[m] = rows / np.maximum(rows.sum(axis=1, keepdims=True), eps)
    data = {
        "wavelengths_nm": reference["wavelengths_nm"],
        "wavelengths_m": reference["wavelengths_m"],
        "num_modes": np.array([[M]], dtype=np.int32),
        "num_wavelengths": np.array([[L]], dtype=np.int32),
        "is_group_aware": np.array([[0]], dtype=np.int32),
        "mode_isolation_db": mode_iso,
        "mode_isolation_db_mean": np.array([[mode_iso.mean()]]),
        "mode_isolation_db_per_wl": mode_iso.mean(axis=0),
        "wavelength_isolation_db": wl_iso,
        "wavelength_isolation_db_mean": np.array([[wl_iso.mean()]]),
        "wavelength_isolation_db_per_mode": wl_iso.mean(axis=1),
        "target_all_roi_ratio": target_ratio,
        "target_all_roi_ratio_mean": np.array([[target_ratio.mean()]]),
        "target_all_roi_db": target_db,
        "crosstalk_matrix_per_wl": same_ct,
        "crosstalk_matrix_wl": wl_ct,
        "insertion_loss_db": il,
        "insertion_loss_db_mean": np.array([[il.mean()]]),
        "snr_db": snr,
        "snr_db_mean": np.array([[snr.mean()]]),
        "throughput_per_mode": total.sum(axis=1) / (input_energy * L),
        "energy_matrix": energy[indices[:, None], wl_indices[None, :], wl_indices[None, :], :],
        "energy_matrix_full": energy,
        "total_energy_output": total,
        "input_energy": reference["input_energy"],
    }
    data.update(calculate(data))
    return data


def main(layers=(1, 2, 3), write_summary=True, reference_root=None) -> None:
    reference_base = reference_root or MERGED
    reference_path = next((reference_base / "metrics_analysis/L6").glob("multiwl_metrics_*.mat"))
    reference = loadmat(reference_path)
    for layer in layers:
        data = metrics_from_intensity(layer, reference)
        folder = MERGED / "metrics_analysis" / f"L{layer}"
        folder.mkdir(parents=True, exist_ok=True)
        savemat(folder / f"multiwl_metrics_L{layer}_reconstructed.mat", data)
        print(f"L{layer}: mode={data['mode_isolation_db_mean'][0,0]:.3f}, target={data['target_all_roi_ratio_mean'][0,0]:.3f}")
    if not write_summary:
        return
    all_data = {}
    for layer in range(1, 7):
        path = next((MERGED / "metrics_analysis" / f"L{layer}").glob("multiwl_metrics_*.mat"))
        all_data[layer] = loadmat(path)
    fields = (
        "snr_db_mean", "mode_isolation_db_mean", "wavelength_isolation_db_mean",
        "insertion_loss_db_mean", "joint_isolation_db_mean",
        "maximum_port_ct_db_mean", "maximum_port_ct_db_worst",
    )
    summary = {"layers": np.arange(1, 7, dtype=np.float64), "wavelengths_m": reference["wavelengths_m"]}
    for field in fields:
        summary[field] = np.array([float(all_data[layer][field].flat[0]) for layer in range(1, 7)])
    summary["target_all_roi_db_mean"] = np.array([all_data[layer]["target_all_roi_db"].mean() for layer in range(1, 7)])
    savemat(MERGED / "metrics_analysis/metrics_summary_L1-L6_complete.mat", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--no-summary", action="store_true")
    args = parser.parse_args()
    if args.source:
        SOURCE = args.source
    if args.target:
        MERGED = args.target
    main(tuple(args.layers), not args.no_summary, args.reference_root)
