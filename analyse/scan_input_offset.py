"""
Test input lateral misalignment robustness of a trained D2NN model.
- Target: 1550 nm, 3 layers
- Test first 6 eigenmodes
- Scan: dx, dy ∈ [-20, +20] μm, step 1 μm
- Also do diagonal (dx=dy) and full 2D (dx, dy) heatmap
- NO retraining; only forward passes with shifted input fields.
- Metric: Mode Isolation (MI) only.
"""
import json
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np
import torch
from scipy.io import savemat

from odnn_io import load_complex_modes_from_mat
from odnn_multiwl_model import D2NNModelMultiWL
from odnn_processing import pad_field_to_layer

# ==================================================================
# ★★★ CONFIG —— 手动修改这里 ★★★
# ==================================================================
# 训练好的 checkpoint 路径（1550nm, 3L）
CKPT_PATH = "results/6modes/1wl_1550.0nm_sp0.5nm_base0_ls110_out_110_zp120um_z40um_pr0.5_c5_mr0.20_20260724_160122/checkpoints/multiwl_3L_m6_1wl_1550nm_sp0.5nm.pth"

# 模式文件
MAT_FILE = "mmf_55modes_GRIN_LP_complex_50_PD1.00_r25.mat"

# 测试前 N 个模式
NUM_MODES_TEST = 6

# 横向偏移扫描范围 (μm)
OFFSET_MIN_UM  = -20.0
OFFSET_MAX_UM  =  20.0
OFFSET_STEP_UM =   1.0

# 是否做 (dx, dy) 二维热图
DO_2D_SCAN = True
COARSE_STEP_UM = 2.0     # 2D 扫描步长

# 输出目录（None = 自动带时间戳）
OUTPUT_DIR = None
# ==================================================================

device = torch.device("cuda:1") if torch.cuda.is_available() else torch.device("cpu")
print(f"Device: {device}")

# ==================================================================
# Load checkpoint & metadata
# ==================================================================
print(f"Loading checkpoint: {CKPT_PATH}")
ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
meta = ckpt["meta"]

num_layers          = int(meta["num_layers"])
layer_size          = int(meta["layer_size"])
field_size          = int(meta["field_size"])
num_modes           = int(meta["num_modes"])
out_size            = int(meta["out_size"])
z_layers            = float(meta["z_layers"])
z_prop              = float(meta["z_prop"])
z_input_first       = float(meta["z_input_to_first"])
pixel_size          = float(meta["pixel_size"])
padding_ratio       = float(meta["padding_ratio"])
padding_ratio_out   = float(meta["padding_ratio_out"])
circle_focus_radius = int(meta["circle_focus_radius"])
circle_detectsize   = int(meta["circle_detectsize"])
margin_ratio        = float(meta["margin_ratio"])
wavelengths         = np.asarray(meta["wavelengths"], dtype=np.float32)
n_wl_meta           = int(meta.get("num_wavelengths", len(wavelengths)))

assert n_wl_meta == 1, f"Expect single-wavelength model, got L={n_wl_meta}"
wl_m  = float(wavelengths[0])
wl_nm = wl_m * 1e9

print(f"  num_layers     = {num_layers}")
print(f"  wavelength     = {wl_nm:.1f} nm")
print(f"  layer_size     = {layer_size}, out_size = {out_size}")
print(f"  pixel_size     = {pixel_size*1e6:.2f} μm  (1 pixel = {pixel_size*1e6:.2f} μm)")
print(f"  z_layers       = {z_layers*1e6:.1f} μm, z_prop = {z_prop*1e6:.1f} μm")

if num_layers != 3:
    print(f"⚠ WARNING: checkpoint has {num_layers} layers (expected 3), continuing...")

# ==================================================================
# Rebuild model & load weights
# ==================================================================
model = D2NNModelMultiWL(
    num_layers=num_layers,
    layer_size=layer_size,
    z_layers=z_layers,
    z_prop=z_prop,
    pixel_size=pixel_size,
    wavelengths=wavelengths,
    device=device,
    padding_ratio=padding_ratio,
    z_input_to_first=z_input_first,
    base_wavelength_idx=0,
    out_size=out_size,
    padding_ratio_out=padding_ratio_out,
).to(device)
model.load_state_dict(ckpt["state_dict"])
model.eval()
print("✔ Model loaded")

# ==================================================================
# Load modes
# ==================================================================
eigenmodes, _mode_info = load_complex_modes_from_mat(MAT_FILE, key="modes_field")
mmf_data = eigenmodes[:, :, :num_modes].transpose(2, 0, 1)
mmf_amp_norm = (np.abs(mmf_data) - np.min(np.abs(mmf_data))) / (
    np.max(np.abs(mmf_data)) - np.min(np.abs(mmf_data)) + 1e-12
)
mmf_data = mmf_amp_norm * np.exp(1j * np.angle(mmf_data))
MMF_data_ts = torch.from_numpy(mmf_data).to(torch.complex64)

TEST_MODE_INDICES = list(range(min(NUM_MODES_TEST, num_modes)))
N_TEST = len(TEST_MODE_INDICES)
print(f"✔ Testing first {N_TEST} modes: indices {TEST_MODE_INDICES}")

# ==================================================================
# Rebuild label layout (must match training script!)
# ==================================================================
def gen_eval_regions_multiwl(H, W, M, L, radius, margin_ratio):
    """Recreate MultiWL label ROIs exactly like the training script."""
    mx = max(int(W * margin_ratio), radius + 5)
    my = max(int(H * margin_ratio), radius + 5)
    inner = radius + 3
    avail_y = H - 2 * my
    band_h = avail_y / max(L, 1)
    band_w = W - 2 * mx
    ncols = max(1, min(M, int(np.ceil(np.sqrt(M * band_w / max(band_h, 1))))))
    nrows = int(np.ceil(M / ncols))

    regions = []
    for mode_idx in range(M):
        for wl_idx in range(L):
            band_y0 = my + wl_idx * band_h
            band_y1 = my + (wl_idx + 1) * band_h
            row = mode_idx // ncols
            col = mode_idx % ncols
            xs = np.linspace(mx, W - 1 - mx, ncols)
            ys = np.linspace(band_y0 + inner, band_y1 - inner, nrows)
            cx = int(round(xs[col])); cy = int(round(ys[row]))
            regions.append((max(0, cx - radius), min(W, cx + radius),
                            max(0, cy - radius), min(H, cy + radius)))
    return regions

eval_regions = gen_eval_regions_multiwl(
    out_size, out_size, num_modes, 1, circle_focus_radius, margin_ratio
)
print(f"✔ {len(eval_regions)} evaluation regions rebuilt")
detect_radius = int(circle_detectsize // 2)

# ==================================================================
# Helpers
# ==================================================================
def make_circle_mask(h, w, r, device):
    yy, xx = torch.meshgrid(torch.arange(h, device=device),
                             torch.arange(w, device=device), indexing="ij")
    cy = (h - 1) / 2.0; cx = (w - 1) / 2.0
    return (((yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2).to(torch.float32)


def region_energies(I_hw, regions, r):
    """Return (M,) energy vector over M ROIs with circular mask."""
    M = len(regions)
    out = torch.zeros(M, device=I_hw.device, dtype=torch.float32)
    for i, (x0, x1, y0, y1) in enumerate(regions):
        patch = I_hw[y0:y1, x0:x1]
        hh, ww = patch.shape
        cmask = make_circle_mask(hh, ww, float(r), device=I_hw.device)
        out[i] = (patch * cmask).sum()
    return out


@torch.no_grad()
def evaluate_offset(dx_um, dy_um):
    """
    Shift each tested eigenmode input by (dx, dy) and evaluate Mode Isolation.
    Returns mi_per_mode (N_TEST,) in dB.
    """
    mi_arr = np.zeros(N_TEST, dtype=np.float64)

    # 把 μm shift 换算成整数像素
    dx_pix = int(round(dx_um * 1e-6 / pixel_size))
    dy_pix = int(round(dy_um * 1e-6 / pixel_size))

    for k, m_idx in enumerate(TEST_MODE_INDICES):
        mode_field = MMF_data_ts[m_idx]
        E = pad_field_to_layer(mode_field, layer_size).to(device).to(torch.complex64)
        if E.ndim == 3:
            E = E.squeeze(0)

        # Lateral shift
        if dy_pix != 0:
            E = torch.roll(E, shifts=dy_pix, dims=0)  # y
        if dx_pix != 0:
            E = torch.roll(E, shifts=dx_pix, dims=1)  # x

        # Forward
        x = E.unsqueeze(0).unsqueeze(0)     # (1, 1, H, W), L=1
        I_pred = model(x)                    # (1, 1, out_H, out_W)
        I_hw = I_pred[0, 0].to(torch.float32)

        # Per-ROI energies
        E_regions = region_energies(I_hw, eval_regions, detect_radius)
        E_np = E_regions.detach().cpu().numpy()
        total = E_np.sum() + 1e-12

        # Mode Isolation (dB)
        E_target = E_np[m_idx]
        E_others = total - E_target
        mi_arr[k] = 10.0 * np.log10(max(E_target, 1e-12) / max(E_others, 1e-12))

    return mi_arr


# ==================================================================
# Output dir
# ==================================================================
if OUTPUT_DIR:
    OUT_ROOT = Path(OUTPUT_DIR)
else:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUT_ROOT = Path(f"results/offset_scan/wl{wl_nm:.0f}nm_{num_layers}L_"
                    f"m{N_TEST}_{ts}")
OUT_ROOT.mkdir(parents=True, exist_ok=True)
print(f"OUT_ROOT = {OUT_ROOT}")

# ==================================================================
# Baseline (zero offset)
# ==================================================================
print("\n--- Zero-offset baseline ---")
mi0 = evaluate_offset(0.0, 0.0)
print(f"  Mean MI (dB):    {mi0.mean():.2f}")
print(f"  Per-mode MI:     {['%.2f' % v for v in mi0]}")

# ==================================================================
# 1D scans (dx, dy, diagonal)
# ==================================================================
offsets_um = np.arange(OFFSET_MIN_UM,
                        OFFSET_MAX_UM + 0.5 * OFFSET_STEP_UM,
                        OFFSET_STEP_UM)
N_OFF = len(offsets_um)
print(f"\n1D scans: {N_OFF} offsets ∈ [{offsets_um[0]:.1f}, {offsets_um[-1]:.1f}] μm, step={OFFSET_STEP_UM}")

def run_1d(axis: str):
    """axis ∈ {'x', 'y', 'diag_xy'}"""
    mi_mat = np.zeros((N_OFF, N_TEST), dtype=np.float64)
    for i, off in enumerate(offsets_um):
        if axis == "x":         dx, dy = off, 0.0
        elif axis == "y":       dx, dy = 0.0, off
        elif axis == "diag_xy": dx, dy = off, off
        else: raise ValueError
        mi = evaluate_offset(dx, dy)
        mi_mat[i] = mi
        if (i + 1) % 10 == 0 or i == N_OFF - 1:
            print(f"  [{axis:>7s}] {i+1:>3d}/{N_OFF}  offset={off:+.1f}μm  "
                  f"MI={mi.mean():.2f}dB")
    return mi_mat

print("\n--- Scan 1: dx (lateral X) ---")
mi_x = run_1d("x")
print("\n--- Scan 2: dy (lateral Y) ---")
mi_y = run_1d("y")
print("\n--- Scan 3: dx=dy (diagonal) ---")
mi_d = run_1d("diag_xy")

# ==================================================================
# 2D scan (dx × dy heatmap)
# ==================================================================
mi_2d = None
coarse = None
if DO_2D_SCAN:
    coarse = np.arange(OFFSET_MIN_UM, OFFSET_MAX_UM + 0.5 * COARSE_STEP_UM, COARSE_STEP_UM)
    N2 = len(coarse)
    print(f"\n--- 2D scan (dx, dy): {N2}×{N2} = {N2*N2} points ---")
    mi_2d = np.zeros((N2, N2), dtype=np.float64)
    for i, dyv in enumerate(coarse):
        for j, dxv in enumerate(coarse):
            mi = evaluate_offset(dxv, dyv)
            mi_2d[i, j] = mi.mean()
        print(f"  row {i+1:>2d}/{N2}  dy={dyv:+.1f}μm  <MI>={mi_2d[i].mean():.2f}dB")

# ==================================================================
# Plots
# ==================================================================
plot_dir = OUT_ROOT / "plots"; plot_dir.mkdir(parents=True, exist_ok=True)

# ----- Fig 1: MI vs offset (dx / dy / diag) -----
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.plot(offsets_um, mi_x.mean(axis=1), marker="o", color="tab:blue",
        linewidth=2, markersize=6, label="dx (lateral X)")
ax.plot(offsets_um, mi_y.mean(axis=1), marker="s", color="tab:orange",
        linewidth=2, markersize=6, label="dy (lateral Y)")
ax.plot(offsets_um, mi_d.mean(axis=1), marker="D", color="tab:green",
        linewidth=2, markersize=6, label="dx=dy (diagonal)")
ax.axhline(mi0.mean(), color="k", linestyle="--", alpha=0.5,
           label=f"baseline = {mi0.mean():.2f} dB")
ax.axhline(mi0.mean() - 3, color="gray", linestyle=":", alpha=0.5, label="−3 dB")
ax.set_xlabel("Lateral offset (μm)", fontsize=12)
ax.set_ylabel("Mean Mode Isolation (dB)", fontsize=12)
ax.set_title(f"MI vs. Lateral Input Misalignment  |  λ={wl_nm:.0f}nm, {num_layers}L, {N_TEST} modes",
             fontsize=13, fontweight="bold")
ax.grid(alpha=0.3, linestyle="--")
ax.legend(fontsize=10, loc="lower center")
fig.tight_layout()
fig.savefig(plot_dir / "1D_MI_vs_lateral_offset.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"✔ Fig1 (MI 1D) -> {plot_dir/'1D_MI_vs_lateral_offset.png'}")

# ----- Fig 2-4: Per-mode breakdown for dx / dy / diag -----
for name, mi_mat in [("dx", mi_x), ("dy", mi_y), ("diag", mi_d)]:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for k, m_idx in enumerate(TEST_MODE_INDICES):
        ax.plot(offsets_um, mi_mat[:, k], marker="o", markersize=4,
                linewidth=1.5, label=f"Mode {m_idx+1}")
    ax.set_title(f"Per-mode MI vs. {name}  |  λ={wl_nm:.0f}nm, {num_layers}L",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel(f"{name} (μm)", fontsize=12)
    ax.set_ylabel("Mode Isolation (dB)", fontsize=12)
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(plot_dir / f"1D_perMode_MI_{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
print(f"✔ Per-mode MI figures saved (dx / dy / diag)")

# ----- Fig 5: 2D heatmap (dx, dy) MI -----
if DO_2D_SCAN and mi_2d is not None:
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ext = [coarse[0], coarse[-1], coarse[0], coarse[-1]]

    im = ax.imshow(mi_2d, origin="lower", extent=ext, cmap="viridis", aspect="equal")
    ax.set_title(f"Mean MI (dB)  —  (dx, dy) heatmap\n"
                 f"λ={wl_nm:.0f}nm, {num_layers}L, {N_TEST} modes",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("dx (μm)", fontsize=12); ax.set_ylabel("dy (μm)", fontsize=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="MI (dB)")
    ax.axhline(0, color="w", alpha=0.4, linestyle=":")
    ax.axvline(0, color="w", alpha=0.4, linestyle=":")
    ax.plot(0, 0, marker="+", color="white", markersize=15, mew=2)
    fig.tight_layout()
    fig.savefig(plot_dir / "2D_MI_heatmap_dxdy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✔ 2D MI heatmap -> {plot_dir/'2D_MI_heatmap_dxdy.png'}")

    # 附加：3dB 容差等高线
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(mi_2d, origin="lower", extent=ext, cmap="viridis", aspect="equal")
    baseline = mi0.mean()
    levels = [baseline - 9, baseline - 6, baseline - 3, baseline - 1]
    cs = ax.contour(mi_2d, levels=levels, extent=ext, colors="white", linewidths=1.5)
    ax.clabel(cs, inline=True, fontsize=9, fmt="%.1f dB")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="MI (dB)")
    ax.plot(0, 0, marker="+", color="white", markersize=15, mew=2)
    ax.set_xlabel("dx (μm)"); ax.set_ylabel("dy (μm)")
    ax.set_title(f"MI Contours: −1/−3/−6/−9 dB drop\n"
                 f"(baseline={baseline:.2f} dB)  |  λ={wl_nm:.0f}nm, {num_layers}L",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(plot_dir / "2D_MI_contours.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✔ 2D MI contour plot -> {plot_dir/'2D_MI_contours.png'}")

# ==================================================================
# Save raw data
# ==================================================================
save_dict = {
    "offsets_um":        offsets_um,
    "wavelength_nm":     wl_nm,
    "num_layers":        num_layers,
    "test_mode_indices": np.asarray(TEST_MODE_INDICES),
    "pixel_size_um":     pixel_size * 1e6,
    "mi_x":     mi_x,      # (N_OFF, N_TEST)
    "mi_y":     mi_y,
    "mi_diag":  mi_d,
    "mi_zero":  mi0,
}
if DO_2D_SCAN and mi_2d is not None:
    save_dict["heatmap_offsets_um"] = coarse
    save_dict["mi_2d"] = mi_2d

savemat(str(OUT_ROOT / "offset_scan_results.mat"), save_dict)
np.savez(str(OUT_ROOT / "offset_scan_results.npz"), **save_dict)
print(f"✔ Raw data saved (.mat and .npz)")

# ==================================================================
# Summary
# ==================================================================
def find_ndb_tolerance(offs, mi_arr, baseline, n_db):
    mean_curve = mi_arr.mean(axis=1)
    threshold = baseline - n_db
    below = np.abs(offs[mean_curve < threshold])
    return float(below.min()) if len(below) else float("inf")

baseline_mi = float(mi0.mean())
summary = {
    "wavelength_nm":       wl_nm,
    "num_layers":          num_layers,
    "num_modes_tested":    N_TEST,
    "baseline_MI_dB":      baseline_mi,
    "1dB_MI_drop_dx_um":   find_ndb_tolerance(offsets_um, mi_x, baseline_mi, 1.0),
    "3dB_MI_drop_dx_um":   find_ndb_tolerance(offsets_um, mi_x, baseline_mi, 3.0),
    "6dB_MI_drop_dx_um":   find_ndb_tolerance(offsets_um, mi_x, baseline_mi, 6.0),
    "1dB_MI_drop_dy_um":   find_ndb_tolerance(offsets_um, mi_y, baseline_mi, 1.0),
    "3dB_MI_drop_dy_um":   find_ndb_tolerance(offsets_um, mi_y, baseline_mi, 3.0),
    "6dB_MI_drop_dy_um":   find_ndb_tolerance(offsets_um, mi_y, baseline_mi, 6.0),
    "1dB_MI_drop_diag_um": find_ndb_tolerance(offsets_um, mi_d, baseline_mi, 1.0),
    "3dB_MI_drop_diag_um": find_ndb_tolerance(offsets_um, mi_d, baseline_mi, 3.0),
    "6dB_MI_drop_diag_um": find_ndb_tolerance(offsets_um, mi_d, baseline_mi, 6.0),
}
with open(OUT_ROOT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n" + "=" * 72)
print("SUMMARY  (Mode Isolation only)")
print("=" * 72)
for k, v in summary.items():
    if isinstance(v, float):
        if v == float("inf"):
            print(f"  {k:<28} >{OFFSET_MAX_UM:.1f} μm (no drop in scan range)")
        else:
            print(f"  {k:<28} {v:.2f}")
    else:
        print(f"  {k:<28} {v}")
print(f"\n✔ All results saved to: {OUT_ROOT}")
