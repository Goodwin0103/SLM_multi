# error_analysis_relative_shift.py
# ------------------------------------------------------------
# 两层之间的相对偏移误差分析:
#   固定 REFERENCE_LAYER, 只对 SHIFTED_LAYER 施加 (dx, dy) 偏移,
#   扫描一个 2D 范围, 产出 1D 曲线 + 2D 热图.
#
# 指标: MI (dB) / Amplitude Error / Insertion Loss (dB) / Optical Efficiency (%)
# ------------------------------------------------------------
import json
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from pathlib import Path
from datetime import datetime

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
# ★★★ CONFIG —— 手动修改这里 ★★★
# ============================================================
CKPT_PATH = "results/6modes/1wl_1550.0nm_sp0.5nm_base0_ls110_out_110_zp120um_z40um_pr0.5_c5_mr0.20_20260724_160122/checkpoints/multiwl_3L_m6_1wl_1550nm_sp0.5nm.pth"
MAT_FILE  = "mmf_55modes_GRIN_LP_complex_50_PD1.00_r25.mat"
OUTPUT_DIR = None      # None -> 自动带时间戳

# ---- 相对偏移: 固定 REFERENCE_LAYER, 移动 SHIFTED_LAYER ----
# 层索引 0-based; 3 层模型即 {0, 1, 2}
REFERENCE_LAYER = 1
SHIFTED_LAYER   = 1     # 要研究 L0-L1 相对偏移, 就设 0 & 1

# ---- 偏移扫描范围 (μm) ----
OFFSET_MIN_UM  = -10.0
OFFSET_MAX_UM  =  10.0
OFFSET_STEP_UM =   1.0     # 1D 精细步长
COARSE_STEP_UM =   1.0     # 2D 粗步长

# ---- 开关 ----
DO_1D_SCANS = True
DO_2D_SCAN  = True

# ---- 测试模式数 ----
NUM_MODES_TEST = 6

# ---- 其他 ----
DEVICE = "cuda:1"
SEED   = 20260802
# ============================================================


device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)
print(f"Device: {device}")


# ============================================================
# 1) 加载 checkpoint & 重建模型
# ============================================================
print(f"Loading checkpoint: {CKPT_PATH}")
ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
meta = ckpt["meta"]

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

lam_base = float(wavelengths[base_wl_idx])
wl_nm    = lam_base * 1e9

# 校验层索引
if not (0 <= REFERENCE_LAYER < num_layers):
    raise ValueError(f"REFERENCE_LAYER={REFERENCE_LAYER} out of range [0, {num_layers})")
if not (0 <= SHIFTED_LAYER < num_layers):
    raise ValueError(f"SHIFTED_LAYER={SHIFTED_LAYER} out of range [0, {num_layers})")
if REFERENCE_LAYER == SHIFTED_LAYER:
    raise ValueError("REFERENCE_LAYER and SHIFTED_LAYER must be different!")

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
print(f"✔ Model: {num_layers}L, {layer_size}x{layer_size}, "
      f"{L}λ, {num_modes} modes, λ_base={wl_nm:.1f} nm")
print(f"✔ Pixel: {pixel_size*1e6:.3f} μm/px")
print(f"✔ Reference layer (fixed):  L{REFERENCE_LAYER}")
print(f"✔ Shifted   layer (moving): L{SHIFTED_LAYER}")
print(f"✔ Studying relative offset between L{REFERENCE_LAYER} and L{SHIFTED_LAYER}")


# ============================================================
# 2) 输出目录
# ============================================================
if OUTPUT_DIR:
    OUT_ROOT = Path(OUTPUT_DIR)
else:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUT_ROOT = Path(
        f"results/relative_shift/wl{wl_nm:.0f}nm_{num_layers}L_"
        f"L{REFERENCE_LAYER}vsL{SHIFTED_LAYER}_{ts}"
    )
OUT_ROOT.mkdir(parents=True, exist_ok=True)
plot_dir = OUT_ROOT / "plots"; plot_dir.mkdir(parents=True, exist_ok=True)
print(f"OUT_ROOT = {OUT_ROOT}")


# ============================================================
# 3) 本征模 + ROI (与 mainfor6_wl.py 保持一致)
# ============================================================
eigenmodes, _mode_info = load_complex_modes_from_mat(MAT_FILE, key="modes_field")
mmf = eigenmodes[:, :, :num_modes].transpose(2, 0, 1)
mmf_amp = np.abs(mmf)
mmf = (mmf_amp - mmf_amp.min()) / (mmf_amp.max() - mmf_amp.min() + 1e-12) \
      * np.exp(1j * np.angle(mmf))
MMF_data_ts = torch.from_numpy(mmf.astype(np.complex64))

N_TEST = min(NUM_MODES_TEST, num_modes)
TEST_MODE_INDICES = list(range(N_TEST))
print(f"✔ Testing first {N_TEST} modes: {TEST_MODE_INDICES}")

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
# 4) 指标: MI (per-mode) + AmpErr + IL + OptEff
# ============================================================
def _circle_mask(h, w, r, dev):
    yy, xx = torch.meshgrid(torch.arange(h, device=dev),
                            torch.arange(w, device=dev), indexing="ij")
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    return (((yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2).float()


def _region_energies(I_hw, regions, r, dev):
    M = len(regions)
    out = torch.zeros(M, device=dev, dtype=torch.float32)
    for i, (x0, x1, y0, y1) in enumerate(regions):
        patch = I_hw[y0:y1, x0:x1]
        hh, ww = patch.shape
        cm = _circle_mask(hh, ww, float(r), dev)
        out[i] = (patch * cm).sum()
    return out


@torch.no_grad()
def evaluate_all_metrics(wl_index=None):
    """
    对 N_TEST 个本征模逐个仿真, 返回:
      mi_per_mode (N_TEST,) — 每个本征模的 MI (dB)
      amp_err (scalar)      — 平均振幅误差
      il_db   (scalar)      — 平均插入损耗
      opt_eff (scalar)      — 平均光效率
    """
    if wl_index is None:
        wl_index = base_wl_idx
    target_eye = np.eye(num_modes, dtype=np.float32)

    mi_arr, amp_arr, il_arr, eff_arr = [], [], [], []

    for m_idx in TEST_MODE_INDICES:
        fld = MMF_data_ts[m_idx].to(device=device, dtype=torch.complex64)
        padded = pad_field_to_layer(fld, layer_size)
        x = padded[None, None].repeat(1, L, 1, 1).contiguous()
        I = model(x)[0, wl_index]              # (H, W)

        # 输入能量 (标准化到 out_size 平面)
        E_in = float((torch.abs(padded) ** 2).sum().item()) + 1e-12
        E_out_total = float(I.sum().item()) + 1e-12

        # 各 ROI 能量
        wl_regions = [evaluation_regions[k * L + wl_index] for k in range(num_modes)]
        E_regions = _region_energies(I, wl_regions, r_detect, device).cpu().numpy()

        roi_total = float(E_regions.sum()) + 1e-12
        E_target  = float(E_regions[m_idx])
        E_others  = roi_total - E_target

        # 1) MI
        mi_arr.append(10.0 * np.log10(max(E_target, 1e-12) / max(E_others, 1e-12)))

        # 2) Amplitude Error (归一化幅度 vs one-hot)
        amps = np.sqrt(np.clip(E_regions, 0.0, None))
        amps = amps / (np.linalg.norm(amps) + 1e-12)
        amp_arr.append(float(np.mean(np.abs(target_eye[m_idx][:num_modes] - amps))))

        # 3) Insertion Loss
        il_arr.append(-10.0 * np.log10(max(E_target, 1e-12) / max(E_in, 1e-12)))

        # 4) Optical Efficiency (target-ROI 总能量 / 全画面能量)
        eff_arr.append(float(roi_total / E_out_total))

    return (np.asarray(mi_arr, dtype=np.float64),
            float(np.mean(amp_arr)),
            float(np.mean(il_arr)),
            float(np.mean(eff_arr)))


# ============================================================
# 5) 相位平移 (双线性, 支持亚像素)
# ============================================================
def shift_phase_bilinear(phase_2d: torch.Tensor,
                         dx_pix: float, dy_pix: float) -> torch.Tensor:
    if abs(dx_pix) < 1e-9 and abs(dy_pix) < 1e-9:
        return phase_2d.clone()
    dev = phase_2d.device
    Hh, Ww = phase_2d.shape
    sx = 2.0 * dx_pix / (Ww - 1)
    sy = 2.0 * dy_pix / (Hh - 1)
    yy = torch.linspace(-1, 1, Hh, device=dev)
    xx = torch.linspace(-1, 1, Ww, device=dev)
    gy, gx = torch.meshgrid(yy, xx, indexing="ij")
    grid = torch.stack([gx - sx, gy - sy], dim=-1)[None]
    out = F.grid_sample(
        phase_2d[None, None].float(), grid,
        mode="bilinear", padding_mode="zeros", align_corners=True,
    )
    return out[0, 0]


def apply_relative_shift(dx_um: float, dy_um: float):
    """
    参考层 (REFERENCE_LAYER) 保持 clean, 只有 SHIFTED_LAYER 平移 (dx, dy).
    其它层也保持 clean.
    """
    dx_pix = dx_um * 1e-6 / pixel_size
    dy_pix = dy_um * 1e-6 / pixel_size

    for idx, (layer, clean) in enumerate(zip(model.layers, clean_phases)):
        if idx == SHIFTED_LAYER and (abs(dx_pix) > 1e-9 or abs(dy_pix) > 1e-9):
            layer.phase.data.copy_(shift_phase_bilinear(clean, dx_pix, dy_pix))
        else:
            layer.phase.data.copy_(clean)


def restore_clean():
    for layer, clean in zip(model.layers, clean_phases):
        layer.phase.data.copy_(clean)


# ============================================================
# 6) 单点评估
# ============================================================
def eval_point(dx_um, dy_um):
    apply_relative_shift(dx_um, dy_um)
    mi_arr, amp, il, eff = evaluate_all_metrics()
    return mi_arr, amp, il, eff


# ============================================================
# 7) 基线 (0 偏移)
# ============================================================
print("\n--- Zero-offset baseline ---")
mi0_arr, amp0, il0, eff0 = eval_point(0.0, 0.0)
mi0 = float(mi0_arr.mean())
print(f"  Mean MI  = {mi0:+.2f} dB   per-mode: {['%.2f' % v for v in mi0_arr]}")
print(f"  AmpErr   = {amp0:.4f}")
print(f"  IL       = {il0:.2f} dB")
print(f"  η        = {eff0*100:.2f} %")


# ============================================================
# 8) 1D 扫描 (dx / dy / 对角)
# ============================================================
offsets_um = np.arange(OFFSET_MIN_UM,
                       OFFSET_MAX_UM + 0.5 * OFFSET_STEP_UM,
                       OFFSET_STEP_UM, dtype=np.float64)
N1 = len(offsets_um)

if DO_1D_SCANS:
    print(f"\n=== 1D scans: {N1} points ∈ [{OFFSET_MIN_UM:.1f}, "
          f"{OFFSET_MAX_UM:.1f}] μm, step={OFFSET_STEP_UM} ===")

    def run_1d(axis: str):
        mi_mat  = np.zeros((N1, N_TEST), dtype=np.float64)
        amp_arr = np.zeros(N1, dtype=np.float64)
        il_arr  = np.zeros(N1, dtype=np.float64)
        eff_arr = np.zeros(N1, dtype=np.float64)
        for i, off in enumerate(offsets_um):
            if axis == "dx":       dx, dy = float(off), 0.0
            elif axis == "dy":     dx, dy = 0.0, float(off)
            else:                  dx, dy = float(off), float(off)
            mi, amp, il, eff = eval_point(dx, dy)
            mi_mat[i]  = mi
            amp_arr[i] = amp
            il_arr[i]  = il
            eff_arr[i] = eff
            if (i + 1) % 10 == 0 or i == N1 - 1:
                print(f"  [{axis:>4s}] {i+1:>3d}/{N1}  off={off:+6.1f}μm  "
                      f"MI={mi.mean():+6.2f}dB  AmpErr={amp:.4f}  "
                      f"IL={il:.2f}dB  η={eff*100:.2f}%")
        return mi_mat, amp_arr, il_arr, eff_arr

    print("\n--- dx scan ---")
    mi_x, amp_x, il_x, eff_x = run_1d("dx")
    print("\n--- dy scan ---")
    mi_y, amp_y, il_y, eff_y = run_1d("dy")
    print("\n--- diag scan ---")
    mi_d, amp_d, il_d, eff_d = run_1d("diag")
    restore_clean()


# ============================================================
# 9) 2D 扫描 (dx × dy)
# ============================================================
mi_2d = amp_2d = il_2d = eff_2d = coarse = None
if DO_2D_SCAN:
    coarse = np.arange(OFFSET_MIN_UM,
                       OFFSET_MAX_UM + 0.5 * COARSE_STEP_UM,
                       COARSE_STEP_UM, dtype=np.float64)
    N2 = len(coarse)
    print(f"\n=== 2D scan: {N2}×{N2} = {N2*N2} points, step={COARSE_STEP_UM}μm ===")

    mi_2d  = np.zeros((N2, N2), dtype=np.float64)
    amp_2d = np.zeros((N2, N2), dtype=np.float64)
    il_2d  = np.zeros((N2, N2), dtype=np.float64)
    eff_2d = np.zeros((N2, N2), dtype=np.float64)

    for i, dyv in enumerate(coarse):
        for j, dxv in enumerate(coarse):
            mi, amp, il, eff = eval_point(float(dxv), float(dyv))
            mi_2d[i, j]  = mi.mean()
            amp_2d[i, j] = amp
            il_2d[i, j]  = il
            eff_2d[i, j] = eff
        print(f"  row {i+1:>2d}/{N2}  dy={dyv:+.1f}μm  "
              f"<MI>={mi_2d[i].mean():+.2f}dB  <AmpErr>={amp_2d[i].mean():.4f}")

    restore_clean()


# ============================================================
# 10) 绘图
# ============================================================
pair_tag = f"L{REFERENCE_LAYER}(ref) vs L{SHIFTED_LAYER}(shifted)"
suptitle_common = (f"Relative shift — {num_layers}L D2NN, λ={wl_nm:.0f}nm, "
                   f"{N_TEST} modes | {pair_tag}")


# ---- Fig 1: MI 1D 曲线 (dx/dy/diag) - 与 test input 保持相同风格 ----
if DO_1D_SCANS:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(offsets_um, mi_x.mean(axis=1), marker="o", color="tab:blue",
            linewidth=2, markersize=6, label="dx (lateral X)")
    ax.plot(offsets_um, mi_y.mean(axis=1), marker="s", color="tab:orange",
            linewidth=2, markersize=6, label="dy (lateral Y)")
    ax.plot(offsets_um, mi_d.mean(axis=1), marker="D", color="tab:green",
            linewidth=2, markersize=6, label="dx=dy (diagonal)")
    ax.axhline(mi0, color="k", linestyle="--", alpha=0.5,
               label=f"baseline = {mi0:.2f} dB")
    ax.axhline(mi0 - 3, color="gray", linestyle=":", alpha=0.5, label="−3 dB")
    ax.set_xlabel(f"Relative offset of L{SHIFTED_LAYER} (μm)", fontsize=12)
    ax.set_ylabel("Mean Mode Isolation (dB)", fontsize=12)
    ax.set_title(f"MI vs. relative shift  |  {pair_tag}",
                 fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=10, loc="lower center")
    fig.tight_layout()
    fig.savefig(plot_dir / "1D_MI_vs_relative_offset.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✔ Fig1 (MI 1D) -> {plot_dir/'1D_MI_vs_relative_offset.png'}")


    # ---- Fig 2: 四指标 1D 曲线 (MI/AmpErr/IL/η, 每张三条 dx/dy/diag) ----
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    def _plot(ax, y_x, y_y, y_d, base, ylabel, title, scale=1.0):
        ax.plot(offsets_um, y_x*scale, "o-", color="tab:blue",
                lw=2, ms=5, label="dx")
        ax.plot(offsets_um, y_y*scale, "s-", color="tab:orange",
                lw=2, ms=5, label="dy")
        ax.plot(offsets_um, y_d*scale, "D-", color="tab:green",
                lw=2, ms=5, label="dx=dy (diag)")
        ax.axhline(base*scale, color="k", ls="--", alpha=0.5,
                   label=f"baseline={base*scale:.3f}")
        ax.set_xlabel(f"Relative offset of L{SHIFTED_LAYER} (μm)")
        ax.set_ylabel(ylabel); ax.set_title(title)
        ax.grid(alpha=0.3); ax.legend(fontsize=9, loc="best")

    _plot(axes[0,0], mi_x.mean(axis=1), mi_y.mean(axis=1), mi_d.mean(axis=1),
          mi0,  "MI (dB)",              "MI vs. Relative Offset")
    _plot(axes[0,1], amp_x, amp_y, amp_d,
          amp0, "Amplitude Error",      "AmpErr vs. Relative Offset")
    _plot(axes[1,0], il_x, il_y, il_d,
          il0,  "Insertion Loss (dB)",  "IL vs. Relative Offset")
    _plot(axes[1,1], eff_x*100, eff_y*100, eff_d*100,
          eff0*100, "Optical Efficiency (%)", "η vs. Relative Offset")

    fig.suptitle(suptitle_common, fontweight="bold", fontsize=12)
    fig.tight_layout()
    fig.savefig(plot_dir / "1D_all_metrics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✔ Fig2 (all 4 metrics 1D) -> {plot_dir/'1D_all_metrics.png'}")


    # ---- Fig 3-5: per-mode breakdown (只画 MI, 因为 amp/il/eff 是逐模平均) ----
    for name, mi_mat in [("dx", mi_x), ("dy", mi_y), ("diag", mi_d)]:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for k, m_idx in enumerate(TEST_MODE_INDICES):
            ax.plot(offsets_um, mi_mat[:, k], marker="o", markersize=4,
                    linewidth=1.5, label=f"Mode {m_idx+1}")
        ax.set_xlabel(f"{name} of L{SHIFTED_LAYER} (μm)", fontsize=12)
        ax.set_ylabel("Mode Isolation (dB)", fontsize=12)
        ax.set_title(f"Per-mode MI vs. {name}  |  {pair_tag}",
                     fontsize=13, fontweight="bold")
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(plot_dir / f"1D_perMode_MI_{name}.png",
                    dpi=300, bbox_inches="tight")
        plt.close(fig)
    print(f"✔ Per-mode MI figures saved (dx/dy/diag)")


# ---- Fig 6: 4 张热图 (MI / AmpErr / IL / η) + MI 单独等高线图 ----
if DO_2D_SCAN and mi_2d is not None:
    ext = [coarse[0], coarse[-1], coarse[0], coarse[-1]]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    def _heat(ax, Z, title, cmap, cb_label, baseline=None):
        im = ax.imshow(Z, origin="lower", extent=ext, cmap=cmap, aspect="equal",
                       interpolation="bilinear")
        ax.set_xlabel(f"dx of L{SHIFTED_LAYER} (μm)")
        ax.set_ylabel(f"dy of L{SHIFTED_LAYER} (μm)")
        ax.set_title(title, fontsize=11)
        ax.axhline(0, color="w", alpha=0.4, ls=":")
        ax.axvline(0, color="w", alpha=0.4, ls=":")
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(cb_label)
        if baseline is not None:
            levels = [baseline - 9, baseline - 6, baseline - 3, baseline - 1]
            try:
                cs = ax.contour(Z, levels=levels, extent=ext,
                                colors="white", linewidths=1.0, alpha=0.7)
                ax.clabel(cs, inline=True, fontsize=7, fmt="%.1f")
            except Exception:
                pass

    _heat(axes[0,0], mi_2d,       "MI (dB)",                "viridis", "MI (dB)",   baseline=mi0)
    _heat(axes[0,1], amp_2d,      "Amplitude Error",         "magma",   "AmpErr")
    _heat(axes[1,0], il_2d,       "Insertion Loss (dB)",     "cividis", "IL (dB)")
    _heat(axes[1,1], eff_2d*100,  "Optical Efficiency (%)",  "plasma",  "η (%)")

    fig.suptitle(suptitle_common + f" | step={COARSE_STEP_UM}μm",
                 fontweight="bold", fontsize=13)
    fig.tight_layout()
    fig.savefig(plot_dir / "2D_heatmaps_all_metrics.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✔ 2D heatmaps -> {plot_dir/'2D_heatmaps_all_metrics.png'}")

    # 单独 MI 等高线 (工艺容差窗口)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(mi_2d, origin="lower", extent=ext, cmap="viridis", aspect="equal",
                   interpolation="bilinear")
    levels = [mi0 - 9, mi0 - 6, mi0 - 3, mi0 - 1]
    cs = ax.contour(mi_2d, levels=levels, extent=ext,
                    colors="white", linewidths=1.5)
    ax.clabel(cs, inline=True, fontsize=10, fmt="%.1f dB")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="MI (dB)")
    ax.set_xlabel(f"dx of L{SHIFTED_LAYER} (μm)", fontsize=12)
    ax.set_ylabel(f"dy of L{SHIFTED_LAYER} (μm)", fontsize=12)
    ax.set_title(f"MI tolerance window — baseline={mi0:.2f} dB\n"
                 f"{pair_tag}  |  contours: −1 / −3 / −6 / −9 dB",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plot_dir / "2D_MI_tolerance_contours.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"✔ MI tolerance contours -> {plot_dir/'2D_MI_tolerance_contours.png'}")


# ============================================================
# 11) 容差摘要 (MI drop)
# ============================================================
def find_ndb_tolerance(offs, mi_arr, baseline, n_db):
    mean_curve = mi_arr.mean(axis=1) if mi_arr.ndim == 2 else mi_arr
    below = np.abs(offs[mean_curve < baseline - n_db])
    return float(below.min()) if len(below) else float("inf")

summary = {
    "reference_layer":     REFERENCE_LAYER,
    "shifted_layer":       SHIFTED_LAYER,
    "wavelength_nm":       wl_nm,
    "num_layers":          num_layers,
    "num_modes_tested":    N_TEST,
    "baseline_MI_dB":      mi0,
    "baseline_AmpErr":     amp0,
    "baseline_IL_dB":      il0,
    "baseline_OpticalEff": eff0,
}
if DO_1D_SCANS:
    for name, y in [("dx", mi_x), ("dy", mi_y), ("diag", mi_d)]:
        for nd in [1.0, 3.0, 6.0]:
            summary[f"{nd:.0f}dB_MI_drop_{name}_um"] = \
                find_ndb_tolerance(offsets_um, y, mi0, nd)

with open(OUT_ROOT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)


# ============================================================
# 12) 保存原始数据
# ============================================================
save_dict = {
    "reference_layer":   np.array([REFERENCE_LAYER], dtype=np.int32),
    "shifted_layer":     np.array([SHIFTED_LAYER], dtype=np.int32),
    "wavelength_nm":     np.array([wl_nm]),
    "num_layers":        np.array([num_layers], dtype=np.int32),
    "test_mode_indices": np.asarray(TEST_MODE_INDICES, dtype=np.int32),
    "pixel_size_um":     np.array([pixel_size * 1e6]),
    "baseline_MI_dB":    np.array([mi0]),
    "baseline_AmpErr":   np.array([amp0]),
    "baseline_IL_dB":    np.array([il0]),
    "baseline_OptEff":   np.array([eff0]),
    "mi_zero_per_mode":  mi0_arr,
}
if DO_1D_SCANS:
    save_dict.update({
        "offsets_um": offsets_um,
        "mi_x":     mi_x,     "amp_x": amp_x, "il_x": il_x, "eff_x": eff_x,
        "mi_y":     mi_y,     "amp_y": amp_y, "il_y": il_y, "eff_y": eff_y,
        "mi_diag":  mi_d,     "amp_diag": amp_d, "il_diag": il_d, "eff_diag": eff_d,
    })
if DO_2D_SCAN:
    save_dict.update({
        "heatmap_offsets_um": coarse,
        "mi_2d":  mi_2d,
        "amp_2d": amp_2d,
        "il_2d":  il_2d,
        "eff_2d": eff_2d,
    })

savemat(str(OUT_ROOT / "relative_shift_results.mat"), save_dict)
np.savez(str(OUT_ROOT / "relative_shift_results.npz"), **save_dict)
print(f"✔ Raw data saved (.mat and .npz)")


# ============================================================
# 13) 打印摘要
# ============================================================
print("\n" + "=" * 72)
print(f"SUMMARY  |  {pair_tag}")
print("=" * 72)
for k, v in summary.items():
    if isinstance(v, float):
        if v == float("inf"):
            print(f"  {k:<28} >{OFFSET_MAX_UM:.1f} μm (no drop in scan range)")
        else:
            print(f"  {k:<28} {v:.3f}")
    else:
        print(f"  {k:<28} {v}")

print(f"\n✔ All results saved to: {OUT_ROOT}")
print("✅ Done.")
