# error_analysis_shrinkage.py
# ------------------------------------------------------------
# 扫描 polymer shrinkage 对已训练 D2NN 相位掩模的影响
# 指标: MI (dB) / Amplitude Error / Insertion Loss (dB) / Optical Efficiency (%)
#
# 收缩量以【像素数】给出（每边收缩多少像素），再反推百分比。
# 例: layer_size=110, SHRINK_PX=6 -> 图案缩到 98x98, 等效单边 s = 6/110 ≈ 5.45%
#
# 可选择只对部分层做 shrinkage:
#   None / "all"        : 所有层
#   "first" / "last"    : 只第一层 / 只最后一层
#   "middle"            : 只中间层(排除首尾)
#   [0]  [0,2]  [-1]    : 指定层索引 (支持负数)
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
### ============================================================    
# ============================================================
# CKPT_PATH = "results/55modes/.../checkpoints/multiwl_3L_m55_1wl_532nm_sp0.5nm.pth"
CKPT_PATH = "results/6modes/1wl_1550.0nm_sp0.5nm_base0_ls110_out_110_zp120um_z40um_pr0.5_c5_mr0.20_20260724_160122/checkpoints/multiwl_3L_m6_1wl_1550nm_sp0.5nm.pth"
MAT_FILE  = "mmf_55modes_GRIN_LP_complex_50_PD1.00_r25.mat"
OUT_DIR   = "results_shrinkage_analysis/3L_1"

# ---- 收缩量扫描 (单位: 像素, 每边收缩多少) ----
# layer_size=110 时: 11 px ≈ 10%, 22 px ≈ 20%, 33 px ≈ 30%
SHRINK_PX_LIST = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15]

# ---- 收缩模型 ----
# "isotropic": 横向 resample + 相位幅度 *= (1 - shrink_px/layer_size)   (2PP 典型)
# "axial"    : 只做相位 *= (1 - shrink_px/layer_size)
# "lateral"  : 只做横向 resample
SHRINK_MODE = "isotropic"

# ---- 指定哪些层受影响 ----
# None / "all"            : 所有层 (默认)
# "first" / "last"        : 只第一层 / 只最后一层
# "middle"                : 只中间层 (排除第一和最后)
# [0]  [0,2]  [-1]  [1,2] : 用列表精确指定, 支持负数索引
LAYERS_TO_SHRINK = [0,1] 
# LAYERS_TO_SHRINK =  "all"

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

# Sanity check：确保收缩像素数合法
if max(SHRINK_PX_LIST) >= layer_size:
    raise ValueError(f"SHRINK_PX must be < layer_size ({layer_size})")
if min(SHRINK_PX_LIST) < 0:
    raise ValueError("SHRINK_PX must be >= 0")


# ============================================================
# 2) 解析 LAYERS_TO_SHRINK
# ============================================================
def _resolve_target_layers(spec, num_layers: int) -> list:
    """把 LAYERS_TO_SHRINK 归一成一个 int 列表."""
    if spec is None or spec == "all":
        return list(range(num_layers))
    if isinstance(spec, str):
        if spec == "first":
            return [0]
        if spec == "last":
            return [num_layers - 1]
        if spec == "middle":
            return list(range(1, num_layers - 1)) if num_layers >= 3 else []
        raise ValueError(f"Unknown LAYERS_TO_SHRINK string: {spec!r}")
    # list/tuple of ints, allow negative indexing
    out = []
    for i in spec:
        i = int(i)
        if i < 0:
            i += num_layers
        if not (0 <= i < num_layers):
            raise ValueError(f"Layer index {i} out of range [0, {num_layers})")
        out.append(i)
    return sorted(set(out))


target_layers = _resolve_target_layers(LAYERS_TO_SHRINK, num_layers)
unaffected_layers = [i for i in range(num_layers) if i not in target_layers]

# 生成简短标签, 用于文件名和图标题
if LAYERS_TO_SHRINK in (None, "all"):
    layer_tag = "all"
elif isinstance(LAYERS_TO_SHRINK, str):
    layer_tag = LAYERS_TO_SHRINK
else:
    layer_tag = "L" + "-".join(str(i) for i in target_layers)

print(f"✔ Layers affected by shrinkage:   {target_layers}")
print(f"✔ Layers kept clean (unchanged):  {unaffected_layers}")
print(f"✔ Layer tag (file suffix): {layer_tag}")

if not target_layers:
    raise ValueError(
        f"No layers selected for shrinkage! "
        f"(LAYERS_TO_SHRINK={LAYERS_TO_SHRINK!r}, num_layers={num_layers})"
    )


# ============================================================
# 3) 本征模 + ROI (与 mainfor6_wl.py 保持一致)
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
# 4) Amplitude Error + Optical Efficiency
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
# 5) 收缩注入 (按像素, 支持选层)
# ============================================================
def apply_lateral_shrink_pixels(phase_2d: torch.Tensor, shrink_px: int) -> torch.Tensor:
    """
    横向按像素收缩: 整张 (N,N) resample 到 (N-2*shrink_px, N-2*shrink_px),
    再零填充回 NxN, 中心对齐.
    """
    if shrink_px <= 0:
        return phase_2d.clone()
    Hh, Ww = phase_2d.shape
    new_H = Hh - 2 * shrink_px
    new_W = Ww - 2 * shrink_px
    if new_H <= 0 or new_W <= 0:
        raise ValueError(f"shrink_px={shrink_px} too large for size {Hh}x{Ww}")

    ph = phase_2d[None, None].float()
    ph_small = F.interpolate(ph, size=(new_H, new_W),
                             mode="bilinear", align_corners=True)[0, 0]
    out = torch.zeros_like(phase_2d)
    out[shrink_px:shrink_px + new_H, shrink_px:shrink_px + new_W] = ph_small
    return out


def inject_shrinkage_px(model, shrink_px: int, mode: str,
                        layer_size: int, target_layers: list):
    """
    只对 target_layers 里列出的层做 shrinkage, 其它层保持 clean_phase 不变.
    s_equiv = shrink_px / layer_size  (单边收缩比例, 用于轴向)
    """
    s_equiv = shrink_px / float(layer_size)
    target_set = set(target_layers)

    for idx, (layer, clean) in enumerate(zip(model.layers, clean_phases)):
        # 未选中的层 or 收缩为 0 -> 恢复干净相位
        if idx not in target_set or shrink_px <= 0:
            layer.phase.data.copy_(clean)
            continue

        if mode == "axial":
            new_phase = clean * (1.0 - s_equiv)
        elif mode == "lateral":
            new_phase = apply_lateral_shrink_pixels(clean, shrink_px)
        elif mode == "isotropic":
            new_phase = apply_lateral_shrink_pixels(clean, shrink_px) * (1.0 - s_equiv)
        else:
            raise ValueError(f"Unknown SHRINK_MODE: {mode}")

        layer.phase.data.copy_(new_phase)


def restore_clean(model):
    for layer, clean in zip(model.layers, clean_phases):
        layer.phase.data.copy_(clean)


# ============================================================
# 6) 扫描 (shrinkage 是确定性变换, 无需 Monte-Carlo)
# ============================================================
shrink_px_arr = np.asarray(SHRINK_PX_LIST, dtype=np.int32)
shrink_pct    = shrink_px_arr.astype(np.float32) / layer_size * 100.0  # 单边收缩百分比
n_levels      = len(shrink_px_arr)

print(f"\nShrinkage sweep:")
print(f"  pixels : {shrink_px_arr}")
print(f"  percent: {np.round(shrink_pct, 3)} %")
print(f"  effective mask size after shrink: "
      f"{[int(layer_size - 2*p) for p in shrink_px_arr]}")

MI  = np.zeros(n_levels)
AMP = np.zeros(n_levels)
IL  = np.zeros(n_levels)
EFF = np.zeros(n_levels)

for i, sh_px in enumerate(shrink_px_arr):
    inject_shrinkage_px(model, int(sh_px), SHRINK_MODE, layer_size, target_layers)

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

    print(f"shrink={sh_px:3d} px ({shrink_pct[i]:5.2f} %) | "
          f"MI={MI[i]:+6.2f} dB | AmpErr={AMP[i]:.4f} | "
          f"IL={IL[i]:.2f} dB | η={EFF[i]*100:.2f} %")

restore_clean(model)


# ============================================================
# 7) 绘图 (2x2)  - 下轴: pixels, 上轴: %
# ============================================================
def _add_twin_percent_axis(ax):
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ticks = ax.get_xticks()
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([f"{v/layer_size*100:.1f}" for v in ticks], fontsize=8)
    ax2.set_xlabel("Equivalent single-side shrinkage (%)", fontsize=9)


fig, axes = plt.subplots(2, 2, figsize=(12, 9))

def _plot(ax, y, ylabel, title, color, scale=1.0):
    ax.plot(shrink_px_arr, y*scale, marker="o", color=color,
            linewidth=2, markersize=6)
    ax.set_xlabel("Polymer shrinkage (pixels per edge)")
    ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(alpha=0.3)
    _add_twin_percent_axis(ax)

_plot(axes[0,0], MI,       "Mode Isolation (dB)",     "MI vs. Shrinkage",         "tab:green")
_plot(axes[0,1], AMP,      "Amplitude Error",          "Amp Error vs. Shrinkage", "tab:red")
_plot(axes[1,0], IL,       "Insertion Loss (dB)",      "IL vs. Shrinkage",         "tab:cyan")
_plot(axes[1,1], EFF*100,  "Optical Efficiency (%)",   "η vs. Shrinkage",          "tab:purple")

fig.suptitle(
    f"Shrinkage sweep — {num_layers}-layer D2NN | "
    f"mode={SHRINK_MODE} | affected layers: {target_layers} ({layer_tag}) | "
    f"mask={layer_size}x{layer_size}",
    fontweight="bold", fontsize=11,
)
fig.tight_layout()
png = out_dir / f"shrinkage_sweep_{SHRINK_MODE}_px_{layer_tag}.png"
fig.savefig(png, dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"\n✔ Plot saved -> {png}")


# ============================================================
# 8) 保存 .mat
# ============================================================
mat = out_dir / f"shrinkage_sweep_{SHRINK_MODE}_px_{layer_tag}.mat"
savemat(str(mat), {
    "shrink_pixels":     shrink_px_arr.astype(np.int32),
    "shrink_percent":    shrink_pct.astype(np.float64),
    "effective_size":    np.array([layer_size - 2*p for p in shrink_px_arr], dtype=np.int32),
    "MI_db":             MI.astype(np.float64),
    "amp_err":           AMP.astype(np.float64),
    "IL_db":             IL.astype(np.float64),
    "optical_eff":       EFF.astype(np.float64),
    "num_layers_total":  np.array([num_layers], dtype=np.int32),
    "layers_shrunk":     np.array(target_layers, dtype=np.int32),
    "layers_unaffected": np.array(unaffected_layers, dtype=np.int32),
    "layer_tag":         np.array([layer_tag], dtype=object),
    "layer_size":        np.array([layer_size], dtype=np.int32),
    "shrink_mode":       np.array([SHRINK_MODE], dtype=object),
    "wavelength_base_m": np.array([float(wavelengths[base_wl_idx])]),
})
print(f"✔ Data saved -> {mat}")
