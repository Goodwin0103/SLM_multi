# error_analysis_quantization.py
# ------------------------------------------------------------
# 扫描相位掩模的 bit-depth 量化对已训练 D2NN 的影响 (所有层)
# 指标: MI (dB) / Amplitude Error / Insertion Loss (dB) / Optical Efficiency (%)
#
# N-bit 量化: 2^N 个等间距相位级 (step = 2π / 2^N)
#   1) 相位 wrap 到 [0, 2π)
#   2) round(phase / step) * step
#
# 特殊值 BITS = 0 表示 float 基线 (不量化)
# ------------------------------------------------------------
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import savemat

from odnn_multiwl_model import D2NNModelMultiWL
from odnn_io import load_complex_modes_from_mat
from odnn_multiwl_metrices import evaluate_multiwl_comprehensive_metrics
from odnn_processing import pad_field_to_layer


# ============================================================
# ★★★ 参数区（直接改这里）★★★
# ============================================================
# CKPT_PATH = "results/55modes/.../checkpoints/multiwl_3L_m55_1wl_532nm_sp0.5nm.pth"
CKPT_PATH = "results/6modes/2wl_1530.0nm_sp38.0nm_base0_ls100_out_100_zp120um_z40um_zfirst40umpr0.5_c5_mr0.2020260908_101501_mg/checkpoints/multiwl_3L_m6_2wl_1530nm_sp38.0nm.pth"

MAT_FILE  = "mmf_55modes_GRIN_LP_complex_50_PD1.00_r25.mat"
OUT_DIR   = "results_quantization_analysis/3L"

# ---- Bit-depth 扫描 ----
# 每个元素是 bit 数; 0 表示 float 基线 (不量化)
BITS_LIST = [0, 1, 2, 3, 4, 5, 6, 7, 8]

# ---- 其他 ----
DEVICE = "cuda:1"
SEED   = 20260802
# ============================================================


device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)

out_dir = Path(OUT_DIR); out_dir.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1) 加载 checkpoint & 重建模型
# ============================================================
ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
meta = ckpt["meta"]
print("Loaded checkpoint meta:")
for k, v in meta.items():
    if k != "label_config":
        print(f"  {k}: {v}")

num_layers    = int(meta["num_layers"])
layer_size    = int(meta["layer_size"])
num_modes     = int(meta["num_modes"])
L             = int(meta["num_wavelengths"])
wavelengths   = np.asarray(meta["wavelengths"], dtype=np.float32).reshape(-1)
base_wl_idx   = int(meta["base_wavelength_idx"])
z_layers      = float(meta["z_layers"])
z_prop        = float(meta["z_prop"])
z_in          = float(meta["z_input_to_first"])
pixel_size    = float(meta["pixel_size"])
pad_ratio     = float(meta["padding_ratio"])
out_size      = int(meta["out_size"])
pad_ratio_out = float(meta["padding_ratio_out"])
r_focus       = int(meta["circle_focus_radius"])
r_detect      = int(meta["circle_detectsize"]) // 2
margin_ratio  = float(meta["margin_ratio"])

model = D2NNModelMultiWL(
    num_layers=num_layers, layer_size=layer_size,
    z_layers=z_layers, z_prop=z_prop, pixel_size=pixel_size,
    wavelengths=wavelengths, device=device,
    padding_ratio=pad_ratio, z_input_to_first=z_in,
    base_wavelength_idx=base_wl_idx,
    out_size=out_size, padding_ratio_out=pad_ratio_out,
).to(device)
model.load_state_dict(ckpt["state_dict"])
model.eval()

# 保存干净的 (float) 相位, 作为基线 & 恢复用
clean_phases = [layer.phase.detach().clone() for layer in model.layers]
print(f"✔ Model reloaded: {num_layers} layers, {layer_size}x{layer_size}, "
      f"{L} λ, {num_modes} modes")

# 诊断: 打印相位范围, 判断是 wrap 过的还是连续值
for i, cp in enumerate(clean_phases):
    print(f"  layer[{i}].phase range: [{cp.min().item():.3f}, {cp.max().item():.3f}] rad")


# ============================================================
# 2) 本征模 + ROI (与 mainfor6_wl.py 保持一致)
# ============================================================
eigenmodes, _mi = load_complex_modes_from_mat(MAT_FILE, key="modes_field")
mmf = eigenmodes[:, :, :num_modes].transpose(2, 0, 1)
mmf_amp = np.abs(mmf)
mmf = (mmf_amp - mmf_amp.min()) / (mmf_amp.max() - mmf_amp.min() + 1e-12) \
      * np.exp(1j * np.angle(mmf))
MMF_data_ts = torch.from_numpy(mmf.astype(np.complex64))

H = W = out_size
margin_x = max(int(W * margin_ratio), r_focus + 5)
margin_y = max(int(H * margin_ratio), r_focus + 5)
inner_margin = r_focus + 3
avail_y = H - 2 * margin_y
band_h  = avail_y / max(L, 1)
band_w  = W - 2 * margin_x
ncols = max(1, min(num_modes,
                   int(np.ceil(np.sqrt(num_modes * band_w / max(band_h, 1))))))
nrows = int(np.ceil(num_modes / ncols))

evaluation_regions = []
for m_idx in range(num_modes):
    for wl_idx in range(L):
        band_y0 = margin_y + wl_idx * band_h
        band_y1 = margin_y + (wl_idx + 1) * band_h
        row, col = m_idx // ncols, m_idx % ncols
        xs = np.linspace(margin_x, W - 1 - margin_x, ncols)
        ys = np.linspace(band_y0 + inner_margin, band_y1 - inner_margin, nrows)
        cx, cy = int(round(xs[col])), int(round(ys[row]))
        x0 = max(0, cx - r_focus); x1 = min(W, cx + r_focus)
        y0 = max(0, cy - r_focus); y1 = min(H, cy + r_focus)
        evaluation_regions.append((x0, x1, y0, y1))
print(f"✔ Built {len(evaluation_regions)} evaluation regions")


# ============================================================
# 3) Amplitude Error + Optical Efficiency
# ============================================================
def _circle_mask(h, w, r, dev):
    yy, xx = torch.meshgrid(torch.arange(h, device=dev),
                            torch.arange(w, device=dev), indexing="ij")
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    return (((yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2).float()


@torch.no_grad()
def eval_amp_err_and_efficiency(model, wl_index=None):
    """
    - amp_err : 每个本征模输入下, 从 ROI 取幅度并归一化, 与 one-hot 目标 L1 差, 取均值
    - opt_eff : Σ(E in all target ROIs) / Σ(E on whole detector plane), 逐模平均
    """
    if wl_index is None:
        wl_index = base_wl_idx
    target_eye = np.eye(num_modes, dtype=np.float32)
    amp_errs, effs = [], []

    for m_idx in range(num_modes):
        fld = MMF_data_ts[m_idx].to(device=device, dtype=torch.complex64)
        padded = pad_field_to_layer(fld, layer_size)
        x = padded[None, None].repeat(1, L, 1, 1).contiguous()
        I = model(x)[0, wl_index]              # (H, W)

        total_energy = I.sum().item() + 1e-12

        amps = np.zeros(num_modes, dtype=np.float32)
        roi_energy = 0.0
        for k in range(num_modes):
            x0, x1, y0, y1 = evaluation_regions[k * L + wl_index]
            patch = I[y0:y1, x0:x1]
            hh, ww = patch.shape
            cm = _circle_mask(hh, ww, float(r_detect), device)
            e_k = (patch * cm).sum().item()
            roi_energy += e_k
            amps[k] = np.sqrt(max(e_k, 0.0))

        amps = amps / (np.linalg.norm(amps) + 1e-12)
        amp_errs.append(float(np.mean(np.abs(target_eye[m_idx] - amps))))
        effs.append(float(roi_energy / total_energy))

    return float(np.mean(amp_errs)), float(np.mean(effs))


# ============================================================
# 4) 相位量化 (所有层)
# ============================================================
def quantize_phase(phase_2d: torch.Tensor, n_bits: int) -> torch.Tensor:
    """
    N-bit 量化:
      1. wrap 到 [0, 2π)
      2. 步长 = 2π / 2^N
      3. round(φ/step) * step  (再 wrap 一次以防边界 == 2π)
    n_bits <= 0 表示不量化, 直接返回原相位.
    """
    if n_bits <= 0:
        return phase_2d.clone()
    n_levels = 2 ** int(n_bits)
    step = (2.0 * np.pi) / n_levels

    phase_wrap = torch.remainder(phase_2d, 2.0 * np.pi)
    q = torch.round(phase_wrap / step) * step
    q = torch.remainder(q, 2.0 * np.pi)
    return q


def inject_quantization(model, n_bits: int):
    """对所有层的 phase mask 做统一量化. n_bits=0 -> 恢复 clean."""
    for layer, clean in zip(model.layers, clean_phases):
        if n_bits <= 0:
            layer.phase.data.copy_(clean)
        else:
            layer.phase.data.copy_(quantize_phase(clean, n_bits))


def restore_clean(model):
    for layer, clean in zip(model.layers, clean_phases):
        layer.phase.data.copy_(clean)


# ============================================================
# 5) 扫描 (量化是确定性的, 无需 Monte-Carlo)
# ============================================================
bits_arr     = np.asarray(BITS_LIST, dtype=np.int32)
n_levels_arr = np.array([2**b if b > 0 else 0 for b in bits_arr], dtype=np.int32)
step_rad     = np.array([2*np.pi/(2**b) if b > 0 else 0.0 for b in bits_arr],
                        dtype=np.float64)
N = len(bits_arr)

print(f"\nQuantization sweep (all {num_layers} layers):")
for b, nl, st in zip(bits_arr, n_levels_arr, step_rad):
    if b == 0:
        print(f"  {b}-bit -> float baseline (no quantization)")
    else:
        print(f"  {b}-bit -> {nl:4d} levels, step = {st:.4f} rad = {np.degrees(st):.3f}°")

MI  = np.zeros(N)
AMP = np.zeros(N)
IL  = np.zeros(N)
EFF = np.zeros(N)

for i, b in enumerate(bits_arr):
    inject_quantization(model, int(b))

    m = evaluate_multiwl_comprehensive_metrics(
        model, evaluation_regions,
        detect_radius=r_detect, device=device,
        num_modes=num_modes, num_wavelengths=L,
        wavelengths_m=wavelengths, mmf_modes=MMF_data_ts,
        layer_size=layer_size,
    )
    MI[i] = float(m["mode_isolation_db_mean"])
    IL[i] = float(m["insertion_loss_db_mean"])

    amp, eff = eval_amp_err_and_efficiency(model)
    AMP[i] = amp; EFF[i] = eff

    tag = "float" if b == 0 else f"{b}-bit ({2**b} levels)"
    print(f"{tag:>18s} | MI={MI[i]:+6.2f} dB | AmpErr={AMP[i]:.4f} | "
          f"IL={IL[i]:.2f} dB | η={EFF[i]*100:.2f} %")

restore_clean(model)


# ============================================================
# 6) 保存量化后的相位掩模 (可视化 + 备份)
# ============================================================
mask_dir = out_dir / "quantized_masks"
mask_dir.mkdir(parents=True, exist_ok=True)

mask_export = {}
for b in bits_arr:
    if b == 0:
        stacked = np.stack([torch.remainder(cp, 2*np.pi).cpu().numpy()
                            for cp in clean_phases], axis=0)
        key = "phase_masks_float"
    else:
        stacked = np.stack(
            [quantize_phase(cp, int(b)).cpu().numpy() for cp in clean_phases],
            axis=0,
        )
        key = f"phase_masks_{b}bit"
    mask_export[key] = stacked.astype(np.float32)

savemat(str(mask_dir / "quantized_masks_all_bits.mat"), mask_export)
print(f"\n✔ Quantized masks saved -> {mask_dir / 'quantized_masks_all_bits.mat'}")

# 每层生成一张不同 bit-depth 的对比 grid
for layer_idx in range(num_layers):
    fig, axes = plt.subplots(1, N, figsize=(2.5*N, 3))
    if N == 1:
        axes = [axes]
    for j, b in enumerate(bits_arr):
        key = "phase_masks_float" if b == 0 else f"phase_masks_{b}bit"
        img = mask_export[key][layer_idx]
        axes[j].imshow(img, cmap="twilight", vmin=0, vmax=2*np.pi)
        title = "float" if b == 0 else f"{b}-bit"
        axes[j].set_title(title, fontsize=10)
        axes[j].axis("off")
    fig.suptitle(f"Layer {layer_idx} — phase quantization", fontweight="bold")
    fig.tight_layout()
    fig.savefig(mask_dir / f"layer{layer_idx}_quantization_grid.png",
                dpi=200, bbox_inches="tight")
    plt.close(fig)
print(f"✔ Per-layer quantization grids saved to {mask_dir}")


# ============================================================
# 7) 绘图 (2x2)
# ============================================================
xtick_labels = ["float" if b == 0 else str(b) for b in bits_arr]

fig, axes = plt.subplots(2, 2, figsize=(12, 9))

def _plot(ax, y, ylabel, title, color, scale=1.0):
    ax.plot(bits_arr, y*scale, marker="o", color=color,
            linewidth=2, markersize=7)
    ax.set_xlabel("Phase bit-depth")
    ax.set_ylabel(ylabel); ax.set_title(title)
    ax.set_xticks(bits_arr)
    ax.set_xticklabels(xtick_labels)
    ax.grid(alpha=0.3)

_plot(axes[0,0], MI,       "Mode Isolation (dB)",     "MI vs. Bit-depth",         "tab:green")
_plot(axes[0,1], AMP,      "Amplitude Error",          "Amp Error vs. Bit-depth", "tab:red")
_plot(axes[1,0], IL,       "Insertion Loss (dB)",      "IL vs. Bit-depth",         "tab:cyan")
_plot(axes[1,1], EFF*100,  "Optical Efficiency (%)",   "η vs. Bit-depth",          "tab:purple")

fig.suptitle(
    f"Quantization sweep — {num_layers}-layer D2NN (all layers quantized) | "
    f"mask={layer_size}x{layer_size}",
    fontweight="bold", fontsize=11,
)
fig.tight_layout()
png = out_dir / "quantization_sweep.png"
fig.savefig(png, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"\n✔ Metric plot saved -> {png}")


# ============================================================
# 8) 保存 .mat
# ============================================================
mat = out_dir / "quantization_sweep.mat"
savemat(str(mat), {
    "bits":              bits_arr.astype(np.int32),          # 0 = float baseline
    "n_levels":          n_levels_arr,                        # 2^bits (0 for float)
    "step_rad":          step_rad,                            # 2π/2^bits
    "step_deg":          np.degrees(step_rad),
    "MI_db":             MI.astype(np.float64),
    "amp_err":           AMP.astype(np.float64),
    "IL_db":             IL.astype(np.float64),
    "optical_eff":       EFF.astype(np.float64),
    "num_layers":        np.array([num_layers], dtype=np.int32),
    "layer_size":        np.array([layer_size], dtype=np.int32),
    "wavelength_base_m": np.array([float(wavelengths[base_wl_idx])]),
})
print(f"✔ Data saved -> {mat}")

print("\n✅ Done.")
