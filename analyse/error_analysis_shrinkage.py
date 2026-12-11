# error_analysis_shrinkage.py
# ------------------------------------------------------------
# 扫描 polymer shrinkage 对已训练 D2NN 相位掩模的影响
# 指标: MI (dB) / Amplitude Error / Insertion Loss (dB) / Optical Efficiency (%)
# 收缩模型:
#   isotropic: 横向 resample + 相位幅度 *= (1-s)
#   axial    : 只做相位 *= (1-s)
#   lateral  : 只做横向 resample
# ------------------------------------------------------------
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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
CKPT_PATH = "results/6modes/1wl_1550.0nm_sp0.5nm_base0_ls110_out_110_zp120um_z40um_pr0.5_c5_mr0.20_20260724_160122/checkpoints/multiwl_3L_m6_1wl_1550nm_sp0.5nm.pth"
MAT_FILE  = "mmf_55modes_GRIN_LP_complex_50_PD1.00_r25.mat"
OUT_DIR   = "results_shrinkage_analysis/3L"

# ---- 收缩率扫描 (0.0 - 0.30 = 0% - 30%) ----
SHRINK_MAX      = 0.02
N_LEVELS        = 20

# ---- 收缩模型 ----
# "isotropic": 轴向 + 横向都收缩 (2PP 典型)
# "axial"    : 只轴向 -> phase *= (1-s)
# "lateral"  : 只横向 -> resample only
SHRINK_MODE = "lateral"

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

clean_phases = [layer.phase.detach().clone() for layer in model.layers]
print(f"✔ Model reloaded: {num_layers} layers, {layer_size}x{layer_size}, "
      f"{L} λ, {num_modes} modes")
print(f"✔ Shrinkage mode: {SHRINK_MODE}")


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
    if wl_index is None:
        wl_index = base_wl_idx
    target_eye = np.eye(num_modes, dtype=np.float32)
    amp_errs, effs = [], []

    for m_idx in range(num_modes):
        fld = MMF_data_ts[m_idx].to(device=device, dtype=torch.complex64)
        padded = pad_field_to_layer(fld, layer_size)
        x = padded[None, None].repeat(1, L, 1, 1).contiguous()
        I = model(x)[0, wl_index]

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
# 4) 收缩注入
# ============================================================
def apply_lateral_shrink(phase_2d: torch.Tensor, s_xy: float) -> torch.Tensor:
    """横向各向同性收缩: resample 到 (1-s)N, 再零填充回 NxN, 中心对齐."""
    if s_xy <= 0:
        return phase_2d.clone()
    Hh, Ww = phase_2d.shape
    scale = 1.0 - float(s_xy)
    Hs = max(1, int(round(Hh * scale)))
    Ws = max(1, int(round(Ww * scale)))
    ph = phase_2d[None, None].float()
    ph_small = F.interpolate(ph, size=(Hs, Ws),
                             mode="bilinear", align_corners=True)[0, 0]
    out = torch.zeros_like(phase_2d)
    y0 = (Hh - Hs) // 2
    x0 = (Ww - Ws) // 2
    out[y0:y0+Hs, x0:x0+Ws] = ph_small
    return out


def inject_shrinkage(model, s: float, mode: str):
    for layer, clean in zip(model.layers, clean_phases):
        if s <= 0:
            layer.phase.data.copy_(clean)
            continue

        if mode == "axial":
            new_phase = clean * (1.0 - s)
        elif mode == "lateral":
            new_phase = apply_lateral_shrink(clean, s)
        elif mode == "isotropic":
            new_phase = apply_lateral_shrink(clean, s) * (1.0 - s)
        else:
            raise ValueError(f"Unknown SHRINK_MODE: {mode}")

        layer.phase.data.copy_(new_phase)


def restore_clean(model):
    for layer, clean in zip(model.layers, clean_phases):
        layer.phase.data.copy_(clean)


# ============================================================
# 5) 扫描（收缩是确定性变换，无需 Monte-Carlo）
# ============================================================
shrink_list = np.linspace(0.0, SHRINK_MAX, N_LEVELS, dtype=np.float32)
print(f"\nShrinkage sweep: {shrink_list*100} %")

MI  = np.zeros(N_LEVELS)
AMP = np.zeros(N_LEVELS)
IL  = np.zeros(N_LEVELS)
EFF = np.zeros(N_LEVELS)

for i, s in enumerate(shrink_list):
    inject_shrinkage(model, float(s), SHRINK_MODE)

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

    print(f"s={s*100:5.2f} % | MI={MI[i]:+6.2f} dB | AmpErr={AMP[i]:.4f} | "
          f"IL={IL[i]:.2f} dB | η={EFF[i]*100:.2f} %")

restore_clean(model)


# ============================================================
# 6) 绘图 (2x2)
# ============================================================
x_plot = shrink_list * 100   # 横轴用百分比
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

def _plot(ax, y, ylabel, title, color, scale=1.0):
    ax.plot(x_plot, y*scale, marker="o", color=color, linewidth=2, markersize=6)
    ax.set_xlabel("Polymer shrinkage s (%)")
    ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(alpha=0.3)

_plot(axes[0,0], MI,       "Mode Isolation (dB)",     "MI vs. Shrinkage",    "tab:green")
_plot(axes[0,1], AMP,      "Amplitude Error",          "Amp Error vs. Shrinkage", "tab:red")
_plot(axes[1,0], IL,       "Insertion Loss (dB)",      "IL vs. Shrinkage",    "tab:cyan")
_plot(axes[1,1], EFF*100,  "Optical Efficiency (%)",   "η vs. Shrinkage",     "tab:purple")

fig.suptitle(f"Shrinkage sweep — {num_layers}-layer D2NN, mode={SHRINK_MODE}",
             fontweight="bold")
fig.tight_layout()
png = out_dir / f"shrinkage_sweep_{SHRINK_MODE}.png"
fig.savefig(png, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"\n✔ Plot saved -> {png}")


# ============================================================
# 7) 保存 .mat
# ============================================================
mat = out_dir / f"shrinkage_sweep_{SHRINK_MODE}.mat"
savemat(str(mat), {
    "shrinkage":         shrink_list.astype(np.float64),         # 0..1
    "shrinkage_percent": (shrink_list*100).astype(np.float64),
    "MI_db":             MI.astype(np.float64),
    "amp_err":           AMP.astype(np.float64),
    "IL_db":             IL.astype(np.float64),
    "optical_eff":       EFF.astype(np.float64),
    "num_layers":        np.array([num_layers]),
    "shrink_mode":       np.array([SHRINK_MODE], dtype=object),
    "wavelength_base_m": np.array([float(wavelengths[base_wl_idx])]),
})
print(f"✔ Data saved -> {mat}")
