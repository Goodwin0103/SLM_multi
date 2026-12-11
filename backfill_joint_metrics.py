"""Add joint ROI isolation and maximum-port crosstalk to saved MultiWL results.

Usage: python backfill_joint_metrics.py results/10modes
Existing checkpoints and training logs are untouched. MAT writes are atomic.
"""
from __future__ import annotations

import argparse
import csv
import re
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat


def calculate(data: dict) -> dict:
    power = np.asarray(data["energy_matrix_full"], dtype=np.float64)
    modes, wavelengths = power.shape[:2]
    if power.shape != (modes, wavelengths, wavelengths, modes):
        raise ValueError(f"Unexpected energy matrix shape: {power.shape}")
    if int(np.asarray(data.get("is_group_aware", [[0]])).flat[0]):
        sizes = np.asarray(data["mode_groups_sizes"]).ravel().astype(int)
        flat = np.asarray(data["mode_groups_flat"]).ravel().astype(int)
        groups = np.split(flat, np.cumsum(sizes)[:-1])
        representatives = [int(group[0]) for group in groups]
        target_groups = np.zeros(modes, dtype=int)
        for group_index, group in enumerate(groups):
            target_groups[group] = group_index
    else:
        representatives = list(range(modes))
        target_groups = np.arange(modes)
    rows = power[:, :, :, representatives].transpose(0, 1, 3, 2).reshape(modes * wavelengths, -1)
    targets = np.array([target_groups[m] * wavelengths + l
                        for m in range(modes) for l in range(wavelengths)])
    indices = np.arange(modes * wavelengths)
    signal = rows[indices, targets]
    if np.any(signal <= 0):
        raise ValueError("A target ROI has zero power")
    wrong = rows.copy()
    wrong[indices, targets] = 0
    with np.errstate(divide="ignore"):
        joint = 10 * np.log10(signal / wrong.sum(axis=1))
        ct = 10 * np.log10(wrong.max(axis=1) / signal)
    return {
        "joint_isolation_db": joint.reshape(modes, wavelengths),
        "joint_isolation_db_mean": np.array([[joint.mean()]]),
        "maximum_port_ct_db": ct.reshape(modes, wavelengths),
        "maximum_port_ct_db_mean": np.array([[ct.mean()]]),
        "maximum_port_ct_db_worst": np.array([[ct.max()]]),
        "maximum_port_ct_worst_channel": np.array(np.unravel_index(ct.argmax(), (modes, wavelengths)), dtype=np.int32),
        "joint_roi_count": np.array([[rows.shape[1]]], dtype=np.int32),
    }


def write_mat(path: Path, data: dict) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".mat", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        savemat(temporary, data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main(root: Path) -> None:
    summary_rows = []
    for directory in sorted(root.iterdir()):
        if not directory.is_dir() or not re.search(r"202610(?:29|30|31)|202611", directory.name):
            continue
        layer_results = {}
        for path in sorted((directory / "metrics_analysis").glob("L*/multiwl_metrics_*.mat")):
            data = loadmat(path)
            calculated = calculate(data)
            data.update(calculated)
            write_mat(path, {k: v for k, v in data.items() if not k.startswith("__")})
            layer = int(path.parent.name[1:])
            layer_results[layer] = calculated
            summary_rows.append({
                "directory": directory.name, "layer": layer,
                "mode_isolation_db_mean": float(data["mode_isolation_db_mean"].flat[0]),
                "wavelength_isolation_db_mean": float(data["wavelength_isolation_db_mean"].flat[0]),
                "joint_isolation_db_mean": float(calculated["joint_isolation_db_mean"].flat[0]),
                "maximum_port_ct_db_mean": float(calculated["maximum_port_ct_db_mean"].flat[0]),
                "maximum_port_ct_db_worst": float(calculated["maximum_port_ct_db_worst"].flat[0]),
                "worst_mode_index": int(calculated["maximum_port_ct_worst_channel"][0]),
                "worst_wavelength_index": int(calculated["maximum_port_ct_worst_channel"][1]),
            })
        for path in (directory / "metrics_analysis").glob("metrics_summary_*.mat"):
            data = loadmat(path)
            layers = [int(layer) for layer in data["layers"].ravel()]
            if not all(layer in layer_results for layer in layers):
                raise ValueError(f"Missing per-layer MAT for {path}")
            for field in ("joint_isolation_db_mean", "maximum_port_ct_db_mean", "maximum_port_ct_db_worst"):
                data[field] = np.array([layer_results[layer][field].flat[0] for layer in layers])
            write_mat(path, {k: v for k, v in data.items() if not k.startswith("__")})
        if layer_results:
            directory_rows = [row for row in summary_rows if row["directory"] == directory.name]
            output = directory / "joint_metrics_summary.csv"
            with output.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=directory_rows[0].keys())
                writer.writeheader()
                writer.writerows(directory_rows)
            mat_fields = [
                "layer", "mode_isolation_db_mean", "wavelength_isolation_db_mean",
                "joint_isolation_db_mean", "maximum_port_ct_db_mean",
                "maximum_port_ct_db_worst", "worst_mode_index",
                "worst_wavelength_index",
            ]
            write_mat(directory / "joint_metrics_summary.mat", {
                field: np.asarray([row[field] for row in directory_rows])
                for field in mat_fields
            })
            print(directory.name, sorted(layer_results))
    if summary_rows:
        output = root / "joint_metrics_20261029_onward.csv"
        with output.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=summary_rows[0].keys())
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"Wrote {len(summary_rows)} layer rows to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
