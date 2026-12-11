"""Create joint-isolation and maximum-port-CT plots for a completed run."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat, savemat


FIELDS = (
    "joint_isolation_db_mean",
    "maximum_port_ct_db_mean",
    "maximum_port_ct_db_worst",
)


def scalar(data: dict, field: str) -> float:
    return float(np.asarray(data[field]).ravel()[0])


def main(run_dir: Path) -> None:
    metrics_dir = run_dir / "metrics_analysis"
    layer_files = sorted(
        metrics_dir.glob("L*/multiwl_metrics_*.mat"),
        key=lambda path: int(path.parent.name[1:]),
    )
    if not layer_files:
        raise FileNotFoundError(f"No per-layer metric MAT files under {metrics_dir}")

    rows = []
    for path in layer_files:
        layer = int(path.parent.name[1:])
        data = loadmat(path)
        joint = np.asarray(data["joint_isolation_db"], dtype=float)
        ct = np.asarray(data["maximum_port_ct_db"], dtype=float)
        wavelengths = np.asarray(data["wavelengths_nm"]).ravel()
        worst = np.asarray(data["maximum_port_ct_worst_channel"]).ravel().astype(int)
        mode_count, wavelength_count = ct.shape

        fig, axes = plt.subplots(1, 2, figsize=(16, max(5, mode_count * 0.65)))
        for ax, values, cmap, title, label in (
            (axes[0], joint, "RdYlGn", "Joint Isolation", "dB (higher is better)"),
            (axes[1], ct, "RdYlGn_r", "Maximum-Port CT", "dB (lower is better)"),
        ):
            image = ax.imshow(values, cmap=cmap, aspect="auto")
            ax.set_xticks(range(wavelength_count))
            ax.set_xticklabels([f"{wl:.0f}" for wl in wavelengths], rotation=45)
            ax.set_yticks(range(mode_count)); ax.set_yticklabels([f"M{m+1}" for m in range(mode_count)])
            ax.set_xlabel("Input wavelength (nm)"); ax.set_ylabel("Input mode")
            ax.set_title(title)
            for mode in range(mode_count):
                for wavelength in range(wavelength_count):
                    ax.text(wavelength, mode, f"{values[mode,wavelength]:.1f}",
                            ha="center", va="center", fontsize=8)
            fig.colorbar(image, ax=ax, label=label, fraction=0.046, pad=0.04)
        axes[0].set_title(f"Joint Isolation | mean={scalar(data, 'joint_isolation_db_mean'):.2f} dB")
        axes[1].set_title(
            f"Maximum-Port CT | mean={scalar(data, 'maximum_port_ct_db_mean'):.2f} dB, "
            f"worst={scalar(data, 'maximum_port_ct_db_worst'):.2f} dB"
        )
        axes[1].scatter([worst[1]], [worst[0]], marker="s", s=180, facecolors="none",
                        edgecolors="cyan", linewidths=2, label="Worst channel")
        axes[1].legend(loc="upper right")
        fig.suptitle(f"L{layer}: Joint 80-Channel Metrics", fontweight="bold")
        fig.tight_layout()
        fig.savefig(path.parent / f"joint_isolation_and_maximum_port_ct_L{layer}.png",
                    dpi=300, bbox_inches="tight")
        plt.close(fig)

        rows.append({
            "layer": layer,
            "joint_isolation_db_mean": scalar(data, "joint_isolation_db_mean"),
            "maximum_port_ct_db_mean": scalar(data, "maximum_port_ct_db_mean"),
            "maximum_port_ct_db_worst": scalar(data, "maximum_port_ct_db_worst"),
            "worst_mode_index": int(worst[0]),
            "worst_wavelength_index": int(worst[1]),
        })

    layers = np.array([row["layer"] for row in rows])
    joint_mean = np.array([row["joint_isolation_db_mean"] for row in rows])
    ct_mean = np.array([row["maximum_port_ct_db_mean"] for row in rows])
    ct_worst = np.array([row["maximum_port_ct_db_worst"] for row in rows])
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    axes[0].plot(layers, joint_mean, marker="o", linewidth=2, color="tab:green")
    axes[0].set_title("Joint Isolation")
    axes[0].set_xlabel("Number of layers"); axes[0].set_ylabel("dB (higher is better)")
    axes[0].grid(True, alpha=0.3); axes[0].set_xticks(layers)
    axes[1].plot(layers, ct_mean, marker="o", linewidth=2, label="Mean maximum-port CT")
    axes[1].plot(layers, ct_worst, marker="s", linewidth=2, label="Worst-channel CT")
    axes[1].set_title("Maximum-Port Crosstalk")
    axes[1].set_xlabel("Number of layers"); axes[1].set_ylabel("dB (lower is better)")
    axes[1].grid(True, alpha=0.3); axes[1].set_xticks(layers); axes[1].legend()
    fig.tight_layout()
    fig.savefig(metrics_dir / "metric_joint_isolation_and_maximum_port_ct.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    csv_path = metrics_dir / "joint_metrics_summary.csv"
    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    summary_data = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    savemat(metrics_dir / "joint_metrics_summary.mat", summary_data)
    savemat(run_dir / "joint_metrics_summary.mat", summary_data)
    with (run_dir / "joint_metrics_summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)

    for summary_path in metrics_dir.glob("metrics_summary_*.mat"):
        data = {key: value for key, value in loadmat(summary_path).items() if not key.startswith("__")}
        data.update({field: summary_data[field] for field in FIELDS})
        savemat(summary_path, data)
    print(f"Created CT figures and summaries for layers {layers.tolist()} in {metrics_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    main(parser.parse_args().run_dir)
