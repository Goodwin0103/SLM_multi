"""Plot the L6 comparison for 10-mode results dated 2026-10-29 onward."""
from pathlib import Path
import csv
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("results/10modes")
records = {}
for directory in sorted(ROOT.iterdir()):
    match = re.search(r"_z([\d.]+)mm_.*_mr([\d.]+)_(2026\d{4}_\d{6})", directory.name)
    summary = directory / "metrics_analysis/joint_metrics_summary.csv"
    if not match or match.group(3) < "20261029_000000" or not summary.exists():
        continue
    with summary.open(newline="") as file:
        rows = list(csv.DictReader(file))
    layer6 = next((row for row in rows if int(row["layer"]) == 6), None)
    if layer6 is not None:
        records[(float(match.group(1)), float(match.group(2)))] = layer6

labels = [f"z={z:g} mm\nmr={mr:.2f}" for z, mr in sorted(records)]
rows = [records[key] for key in sorted(records)]
joint = np.array([float(row["joint_isolation_db_mean"]) for row in rows])
mean_ct = np.array([float(row["maximum_port_ct_db_mean"]) for row in rows])
worst_ct = np.array([float(row["maximum_port_ct_db_worst"]) for row in rows])
x = np.arange(len(rows))

fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
axes[0].bar(x, joint, color="tab:green", alpha=0.85)
axes[0].axhline(0, color="black", linewidth=0.8)
axes[0].set_ylabel("Joint isolation (dB)\nhigher is better")
axes[0].set_title("Six-Layer Joint Isolation Across Configurations")
axes[0].grid(axis="y", alpha=0.3)
for index, value in enumerate(joint):
    axes[0].text(index, value + (0.15 if value >= 0 else -0.5), f"{value:.2f}", ha="center")

width = 0.36
axes[1].bar(x - width/2, mean_ct, width, label="Mean maximum-port CT", color="tab:blue")
axes[1].bar(x + width/2, worst_ct, width, label="Worst-channel CT", color="tab:red")
axes[1].set_ylabel("Crosstalk (dB)\nlower is better")
axes[1].set_title("Six-Layer Maximum-Port Crosstalk Across Configurations")
axes[1].set_xticks(x); axes[1].set_xticklabels(labels)
axes[1].grid(axis="y", alpha=0.3); axes[1].legend()
for index, value in enumerate(worst_ct):
    axes[1].text(index + width/2, value + 0.25, f"{value:.2f}", ha="center", fontsize=9)
fig.tight_layout()
output = ROOT / "six_layer_joint_ct_comparison_20261029_onward.png"
fig.savefig(output, dpi=300, bbox_inches="tight")
plt.close(fig)
print(output)
