"""Compare the baseline and mode-to-ROI swap experiments."""
from pathlib import Path
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat


def metric_file(run_dir: Path) -> Path:
    files = list((run_dir / "metrics_analysis/L6").glob("multiwl_metrics_*.mat"))
    if len(files) != 1:
        raise FileNotFoundError(f"Expected one L6 metric file in {run_dir}, found {files}")
    return files[0]


def main(baseline_dir: Path, swapped_dir: Path) -> None:
    baseline = loadmat(metric_file(baseline_dir))
    swapped = loadmat(metric_file(swapped_dir))
    base_ct = np.asarray(baseline["maximum_port_ct_db"], dtype=float)
    swap_ct = np.asarray(swapped["maximum_port_ct_db"], dtype=float)
    base_joint = np.asarray(baseline["joint_isolation_db"], dtype=float)
    swap_joint = np.asarray(swapped["joint_isolation_db"], dtype=float)
    modes = np.arange(1, base_ct.shape[0] + 1)

    fig, axes = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    axes[0].plot(modes, base_ct.mean(axis=1), marker="o", label="Baseline")
    axes[0].plot(modes, swap_ct.mean(axis=1), marker="s", label="ROI swap")
    axes[0].set_ylabel("Mean maximum-port CT (dB)\nlower is better")
    axes[0].set_title("Per-Mode Crosstalk Before and After ROI Swap")
    axes[0].grid(True, alpha=0.3); axes[0].legend()
    axes[1].plot(modes, base_joint.mean(axis=1), marker="o", label="Baseline")
    axes[1].plot(modes, swap_joint.mean(axis=1), marker="s", label="ROI swap")
    axes[1].set_xlabel("Logical input mode"); axes[1].set_ylabel("Joint isolation (dB)\nhigher is better")
    axes[1].set_title("Per-Mode Joint Isolation Before and After ROI Swap")
    axes[1].set_xticks(modes); axes[1].grid(True, alpha=0.3); axes[1].legend()
    fig.tight_layout()
    output_dir = swapped_dir / "metrics_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "baseline_vs_roi_swap_per_mode.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    rows = []
    for index, mode in enumerate(modes):
        rows.append({
            "mode": int(mode),
            "baseline_mean_ct_db": float(base_ct[index].mean()),
            "roi_swap_mean_ct_db": float(swap_ct[index].mean()),
            "ct_change_db": float(swap_ct[index].mean() - base_ct[index].mean()),
            "baseline_joint_isolation_db": float(base_joint[index].mean()),
            "roi_swap_joint_isolation_db": float(swap_joint[index].mean()),
            "joint_change_db": float(swap_joint[index].mean() - base_joint[index].mean()),
        })
    with (output_dir / "baseline_vs_roi_swap_per_mode.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    print(output_dir / "baseline_vs_roi_swap_per_mode.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline_dir", type=Path)
    parser.add_argument("swapped_dir", type=Path)
    arguments = parser.parse_args()
    main(arguments.baseline_dir, arguments.swapped_dir)
