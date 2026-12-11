# error_analysis_relative_shift_with_fields.py
# ------------------------------------------------------------
# 扫描 shift(某一层的 x/y 位移) 对已训练 D2NN 的影响
# 除了 MI/AmpErr/IL/η 之外, 【为每个 shift 保存完整的 D2NN 输出光场】
# ------------------------------------------------------------
import json
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.io import savemat

from odnn_multiwl_model import D2NNModelMultiWL
from odnn_io import load_complex_modes_from_mat
from odnn_processing import pad_field_to_layer


# ============================================================
# ★★★ CONFIG ★★★
# ============================================================
CKPT_PATH = "results/6modes/1wl_1550.0nm_sp0.5nm_base0_ls110_out_110_zp120um_z40um_pr0.5_c5_mr0.20_20260724_160122/checkpoints/multiwl_3L_m6_1wl_1550nm_sp0.5nm.pth"
MAT_FILE  = "mmf_55modes_GRIN_LP_complex_50_PD1.00_r25.mat"
OUTPUT_DIR = None                          # None -> auto timestamp

# ---- 扫描哪一层 ----
SHIFTED_LAYER = 1                          # 0-based: 0=first mask, 1=middle, ...

# ---- 扫描类型 ----
# "1d_x"    : 沿 x 方向扫 (dy=0)
# "1d_y"    : 沿 y 方向扫 (dx=0)
# "1d_diag" : 对角 (dx=dy)
SCAN_TYPE = "1d_x"

# ---- 扫描范围 (μm) ----
SHIFT_MIN_UM  = -5.0
SHIFT_MAX_UM  =  5.0
SHIFT_STEP_UM =  0.5                       # 21 points

# ---- 测试模式数 ----
NUM_MODES_TEST = 6

# ---- 输出场保存选项 ----
# "all"          : 保存所有 shift 的输出场 (可能占空间)
# "keypoints"    : 只保存 baseline + 极值点 (通常 5-7 个)
SAVE_FIELDS_MODE = "all"

# ---- 可视化控制 ----
MAX_GRID_SHIFTS = 15                       # 网格图最多显示多少个 shift (超过就抽稀)
PER_SHIFT_FIGURES = True                   # 每个 shift 出一张单独的图
PER_MODE_EVOLUTION = True                  # 每个 mode 的演化图

DEVICE = "cuda:1"
SEED   = 20260812
# ============================================================


device = torch.device(DEVICE if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)
print(f"Device: {device}")


# ============================================================
# 1) 加载 checkpoint & 元数据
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
px_um    = pixel_size * 1e6

if not (0 <= SHIFTED_LAYER < num_layers):
    raise ValueError(f"SHIFTED_LAYER={SHIFTED_LAYER} out of range [0, {num_layers})")

print(f"✔ Model: {num_layers}L, λ={wl_nm:.1f}nm, "
      f"layer_size={layer_size}, out_size={out_size}, "
      f"pixel={px_um:.3f}μm")
print(f"✔ Shifting layer L{SHIFTED_LAYER}, scan: {SCAN_TYPE}")


# ============================================================
# 2) 生成扫描点
# ============================================================
shifts_um = np.arange(SHIFT_MIN_UM,
                      SHIFT_MAX_UM + 0.5 * SHIFT_STEP_UM,
                      SHIFT_STEP_UM, dtype=np.float64)
N_SCAN = len(shifts_um)

if SCAN_TYPE == "1d_x":
    dx_um = shifts_um; dy_um = np.zeros_like(shifts_um)
elif SCAN_TYPE == "1d_y":
    dx_um = np.zeros_like(shifts_um); dy_um = shifts_um
elif SCAN_TYPE == "1d_diag":
    dx_um = shifts_um; dy_um = shifts_um
else:
    raise ValueError(f"Unknown SCAN_TYPE: {SCAN_TYPE}")

# 像素单位
dx_px = dx_um / px_um
dy_px = dy_um / px_um

baseline_idx = int(np.argmin(np.abs(shifts_um)))
print(f"\n✔ {N_SCAN} scan points, Δ range [{SHIFT_MIN_UM}, {SHIFT_MAX_UM}] μm")
print(f"  baseline (Δ=0) at index {baseline_idx}")


# ============================================================
# 3) 输出目录
# ============================================================
if OUTPUT_DIR:
    OUT_ROOT = Path(OUTPUT_DIR)
else:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUT_ROOT = Path(
        f"results/shift_analysis/wl{wl_nm:.0f}nm_{num_layers}L_L{SHIFTED_LAYER}_"
        f"{SCAN_TYPE}_{ts}"
    )
OUT_ROOT.mkdir(parents=True, exist_ok=True)
plot_dir   = OUT_ROOT / "plots";  plot_dir.mkdir(exist_ok=True)
fields_dir = OUT_ROOT / "plots" / "output_fields"; fields_dir.mkdir(exist_ok=True)
print(f"OUT_ROOT = {OUT_ROOT}")


# ============================================================
# 4) 加载本征模 + 构造 ROI
# ============================================================
eigenmodes, _ = load_complex_modes_from_mat(MAT_FILE, key="modes_field")
mmf = eigenmodes[:, :, :num_modes].transpose(2, 0, 1)
mmf_amp = np.abs(mmf)
mmf = ((mmf_amp - mmf_amp.min()) / (mmf_amp.max() - mmf_amp.min() + 1e-12)
       * np.exp(1j * np.angle(mmf))).astype(np.complex64)
MMF_data_ts = torch.from_numpy(mmf)

N_TEST = min(NUM_MODES_TEST, num_modes)
TEST_MODE_INDICES = list(range(N_TEST))
print(f"✔ Testing first {N_TEST} modes")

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
roi_centers = []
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
        if wl_idx == base_wl_idx:
            roi_centers.append((cx, cy))


# ============================================================
# 5) 指标计算 (★ 现在同时返回 out_fields ★)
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
def evaluate_all_metrics(model, wl_index=None):
    """
    Returns:
        mi_arr:       (N_TEST,) MI per test mode (dB)
        amp:          scalar amplitude error (mean over modes)
        il:           scalar insertion loss (dB, mean)
        eff:          scalar optical efficiency (mean)
        out_fields:   (N_TEST, out_size, out_size)  ★新增★
    """
    if wl_index is None:
        wl_index = base_wl_idx
    target_eye = np.eye(num_modes, dtype=np.float32)
    mi_arr, amp_arr, il_arr, eff_arr = [], [], [], []
    out_fields = np.zeros((N_TEST, out_size, out_size), dtype=np.float32)

    for k, m_idx in enumerate(TEST_MODE_INDICES):
        fld = MMF_data_ts[m_idx].to(device=device, dtype=torch.complex64)
        padded = pad_field_to_layer(fld, layer_size)
        x = padded[None, None].repeat(1, L, 1, 1).contiguous()
        I = model(x)[0, wl_index]

        # ★ 保存输出场 ★
        out_fields[k] = I.detach().cpu().numpy().astype(np.float32)

        E_in = float((torch.abs(padded) ** 2).sum().item()) + 1e-12
        E_out_total = float(I.sum().item()) + 1e-12

        wl_regions = [evaluation_regions[j * L + wl_index] for j in range(num_modes)]
        E_regions = _region_energies(I, wl_regions, r_detect, device).cpu().numpy()

        roi_total = float(E_regions.sum()) + 1e-12
        E_target  = float(E_regions[m_idx])
        E_others  = roi_total - E_target

        mi_arr.append(10.0 * np.log10(max(E_target, 1e-12) / max(E_others, 1e-12)))
        amps = np.sqrt(np.clip(E_regions, 0.0, None))
        amps = amps / (np.linalg.norm(amps) + 1e-12)
        amp_arr.append(float(np.mean(np.abs(target_eye[m_idx][:num_modes] - amps))))
        il_arr.append(-10.0 * np.log10(max(E_target, 1e-12) / max(E_in, 1e-12)))
        eff_arr.append(float(roi_total / E_out_total))

    return (np.asarray(mi_arr, dtype=np.float64),
            float(np.mean(amp_arr)),
            float(np.mean(il_arr)),
            float(np.mean(eff_arr)),
            out_fields)


# ============================================================
# 6) 用给定 shift 构造模型 (monkey-patch 版, 通用)
# ============================================================
def build_shifted_model(dx_px_val: float, dy_px_val: float):
    """
    构造 model, 然后对 layer[SHIFTED_LAYER] 的相位掩模做 shift.
    dx_px_val, dy_px_val: pixel 单位的位移
    """
    m = D2NNModelMultiWL(
        num_layers=num_layers, layer_size=layer_size,
        z_layers=z_layers, z_prop=z_prop,
        pixel_size=pixel_size, wavelengths=wavelengths, device=device,
        padding_ratio=pad_ratio,
        z_input_to_first=z_in,
        base_wavelength_idx=base_wl_idx,
        out_size=out_size, padding_ratio_out=pad_ratio_out,
    ).to(device)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()

    if abs(dx_px_val) < 1e-6 and abs(dy_px_val) < 1e-6:
        return m           # baseline, 不动

    # ---- 对 SHIFTED_LAYER 的相位参数做整数像素平移 ----
    # 假设 layer 的参数名叫 "phase" 或 "weight", 优先尝试常见名字
    target_layer = m.layers[SHIFTED_LAYER]
    param_names = ["phase", "phase_param", "weight", "phi"]
    param = None
    param_name = None
    for pn in param_names:
        if hasattr(target_layer, pn):
            p = getattr(target_layer, pn)
            if isinstance(p, torch.nn.Parameter) or isinstance(p, torch.Tensor):
                param = p; param_name = pn; break
    if param is None:
        raise RuntimeError(f"Cannot find phase parameter on layer[{SHIFTED_LAYER}]. "
                           f"Available attrs: {[n for n in dir(target_layer) if not n.startswith('_')]}")

    # 用 torch.roll 做整数像素 shift (最简单可靠)
    dx_int = int(round(dx_px_val))
    dy_int = int(round(dy_px_val))
    shifted = torch.roll(param.data, shifts=(dy_int, dx_int), dims=(-2, -1))
    param.data.copy_(shifted)
    return m


# ============================================================
# 7) 扫描循环 (收集标量指标 + 输出场)
# ============================================================
MI_mat  = np.zeros((N_SCAN, N_TEST), dtype=np.float64)
MI_mean = np.zeros(N_SCAN, dtype=np.float64)
AMP     = np.zeros(N_SCAN, dtype=np.float64)
IL      = np.zeros(N_SCAN, dtype=np.float64)
EFF     = np.zeros(N_SCAN, dtype=np.float64)

# ★ 收集所有 shift 下的输出场 ★
ALL_OUT_FIELDS = np.zeros((N_SCAN, N_TEST, out_size, out_size), dtype=np.float32)

print(f"\n=== Scanning {N_SCAN} shifts ===")
print(f"Memory for output fields: "
      f"{ALL_OUT_FIELDS.nbytes / 1e6:.2f} MB")

for i in range(N_SCAN):
    m = build_shifted_model(dx_px[i], dy_px[i])
    mi, amp, il, eff, out_fields = evaluate_all_metrics(m)

    MI_mat[i] = mi
    MI_mean[i] = mi.mean()
    AMP[i] = amp; IL[i] = il; EFF[i] = eff
    ALL_OUT_FIELDS[i] = out_fields                     # ★ 存入 ★

    is_bl = "  ← baseline" if i == baseline_idx else ""
    print(f"  [{i+1:>2d}/{N_SCAN}] Δ=({dx_um[i]:+5.2f}, {dy_um[i]:+5.2f}) μm | "
          f"MI={MI_mean[i]:+6.2f}dB | AmpErr={AMP[i]:.4f} | "
          f"IL={IL[i]:.2f}dB | η={EFF[i]*100:.2f}%{is_bl}")

    del m
    if torch.cuda.is_available(): torch.cuda.empty_cache()

mi0  = MI_mean[baseline_idx]
amp0 = AMP[baseline_idx]
il0  = IL[baseline_idx]
eff0 = EFF[baseline_idx]

print(f"\nBaseline: MI={mi0:+.2f}dB | AmpErr={amp0:.4f} | "
      f"IL={il0:.2f}dB | η={eff0*100:.2f}%")


# ============================================================
# 8) 常规指标图 (MI/AmpErr/IL/η vs shift)
# ============================================================
scan_axis = shifts_um
xlabel = ("dx (μm)" if SCAN_TYPE == "1d_x"
          else "dy (μm)" if SCAN_TYPE == "1d_y"
          else "diag (μm)")

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
def _plot(ax, y, base, ylabel, title, color, marker, scale=1.0):
    ax.plot(scan_axis, y*scale, marker=marker, color=color, lw=2, ms=6)
    ax.axhline(base*scale, color="k", ls="--", alpha=0.5,
               label=f"baseline={base*scale:.3f}")
    ax.axvline(0, color="r", ls=":", alpha=0.6, label="Δ=0")
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(alpha=0.3); ax.legend(fontsize=9)

_plot(axes[0,0], MI_mean, mi0,  "MI (dB)",              "MI",     "tab:green",  "o")
_plot(axes[0,1], AMP,     amp0, "Amplitude Error",       "AmpErr", "tab:red",    "s")
_plot(axes[1,0], IL,      il0,  "Insertion Loss (dB)",   "IL",     "tab:cyan",   "^")
_plot(axes[1,1], EFF*100, eff0*100, "Optical Efficiency (%)", "η", "tab:purple", "D")

fig.suptitle(f"Shift analysis — {num_layers}L D2NN, L{SHIFTED_LAYER}, "
             f"{SCAN_TYPE}, λ={wl_nm:.0f}nm",
             fontweight="bold", fontsize=12)
fig.tight_layout()
fig.savefig(plot_dir / "1D_all_metrics.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"\n✔ Metrics plot -> {plot_dir/'1D_all_metrics.png'}")


# ============================================================
# 9) ★ 输出光场可视化 ★
# ============================================================
# --- Fig A: 大网格 (行=shift, 列=mode) ---
# 如果 shift 太多, 抽稀
if N_SCAN > MAX_GRID_SHIFTS:
    idx_grid = np.linspace(0, N_SCAN - 1, MAX_GRID_SHIFTS).astype(int)
    # 保证 baseline 一定在里面
    if baseline_idx not in idx_grid:
        idx_grid = np.sort(np.concatenate([idx_grid, [baseline_idx]]))
else:
    idx_grid = np.arange(N_SCAN)
n_rows = len(idx_grid)

# 每列用统一 vmax (每个 mode 一个 vmax, 方便对比)
vmax_per_mode = ALL_OUT_FIELDS.max(axis=(0, 2, 3))    # (N_TEST,)

fig, axes = plt.subplots(n_rows, N_TEST,
                          figsize=(1.6 * N_TEST, 1.6 * n_rows))
if n_rows == 1: axes = axes[None, :]
if N_TEST == 1: axes = axes[:, None]

for ri, si in enumerate(idx_grid):
    for k in range(N_TEST):
        ax = axes[ri, k]
        ax.imshow(ALL_OUT_FIELDS[si, k], cmap="inferno",
                  vmin=0, vmax=vmax_per_mode[k])
        # 目标 ROI 圈
        cx, cy = roi_centers[TEST_MODE_INDICES[k]]
        ax.add_patch(plt.Circle((cx, cy), r_detect, fill=False,
                                edgecolor="lime", lw=0.8, alpha=0.7))
        ax.axis("off")
        if k == 0:
            tag = "★" if si == baseline_idx else ""
            ax.text(-0.25, 0.5,
                    f"Δ={shifts_um[si]:+.2f}μm{tag}\n"
                    f"MI={MI_mean[si]:+.1f}dB",
                    transform=ax.transAxes,
                    ha="right", va="center", fontsize=8)
        if ri == 0:
            ax.set_title(f"Mode {TEST_MODE_INDICES[k]}", fontsize=9)

fig.suptitle(f"D2NN output intensities vs. shift  |  "
             f"{n_rows} shifts × {N_TEST} modes",
             fontweight="bold", fontsize=11)
fig.tight_layout()
fig.savefig(fields_dir / "grid_all_shifts.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"✔ Grid figure -> {fields_dir/'grid_all_shifts.png'}")


# --- Fig B: 每个 shift 一张单独的图 ---
if PER_SHIFT_FIGURES:
    for si in range(N_SCAN):
        fig, axes = plt.subplots(1, N_TEST, figsize=(2.2 * N_TEST, 2.7))
        if N_TEST == 1: axes = [axes]
        for k in range(N_TEST):
            axes[k].imshow(ALL_OUT_FIELDS[si, k], cmap="inferno",
                           vmin=0, vmax=vmax_per_mode[k])
            cx, cy = roi_centers[TEST_MODE_INDICES[k]]
            axes[k].add_patch(plt.Circle((cx, cy), r_detect, fill=False,
                                          edgecolor="lime", lw=0.8, alpha=0.7))
            axes[k].set_title(f"Mode {TEST_MODE_INDICES[k]}", fontsize=10)
            axes[k].axis("off")
        tag = "  ★baseline" if si == baseline_idx else ""
        fig.suptitle(f"Shift Δ=({dx_um[si]:+.2f}, {dy_um[si]:+.2f}) μm{tag}  |  "
                     f"MI={MI_mean[si]:+.2f}dB, η={EFF[si]*100:.1f}%",
                     fontweight="bold")
        fig.tight_layout()

        fname = (f"shift_{si:03d}_dx_{dx_um[si]:+07.2f}_dy_{dy_um[si]:+07.2f}um.png"
                 .replace("+", "p").replace("-", "m"))
        fig.savefig(fields_dir / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
    print(f"✔ Per-shift figures ({N_SCAN}) -> {fields_dir}/shift_*.png")


# --- Fig C: 每个 mode 随 shift 演化 ---
if PER_MODE_EVOLUTION:
    for k in range(N_TEST):
        # 演化行 (最多 15 张)
        if N_SCAN > MAX_GRID_SHIFTS:
            evo_idx = np.linspace(0, N_SCAN - 1, MAX_GRID_SHIFTS).astype(int)
            if baseline_idx not in evo_idx:
                evo_idx = np.sort(np.concatenate([evo_idx, [baseline_idx]]))
        else:
            evo_idx = np.arange(N_SCAN)

        fig, axes = plt.subplots(1, len(evo_idx),
                                  figsize=(1.4 * len(evo_idx), 1.8))
        if len(evo_idx) == 1: axes = [axes]
        vmax_k = vmax_per_mode[k]
        for ax, si in zip(axes, evo_idx):
            ax.imshow(ALL_OUT_FIELDS[si, k], cmap="inferno", vmin=0, vmax=vmax_k)
            cx, cy = roi_centers[TEST_MODE_INDICES[k]]
            ax.add_patch(plt.Circle((cx, cy), r_detect, fill=False,
                                     edgecolor="lime", lw=0.6, alpha=0.7))
            tag = "★" if si == baseline_idx else ""
            ax.set_title(f"{shifts_um[si]:+.1f}{tag}", fontsize=8)
            ax.axis("off")
        fig.suptitle(f"Mode {TEST_MODE_INDICES[k]} — output evolution vs shift",
                     fontweight="bold")
        fig.tight_layout()
        fig.savefig(fields_dir / f"mode_{TEST_MODE_INDICES[k]}_evolution.png",
                    dpi=150, bbox_inches="tight")
        plt.close(fig)
    print(f"✔ Per-mode evolution figures ({N_TEST}) -> {fields_dir}/mode_*.png")


# ============================================================
# 10) 保存 .mat / .npz
# ============================================================
# 决定要保存哪些帧
if SAVE_FIELDS_MODE == "all":
    fields_to_save = ALL_OUT_FIELDS
    field_shifts   = shifts_um
    field_dx       = dx_um
    field_dy       = dy_um
elif SAVE_FIELDS_MODE == "keypoints":
    # baseline + 极值
    keep = sorted(set([0, baseline_idx, N_SCAN - 1,
                        max(0, baseline_idx - N_SCAN//4),
                        min(N_SCAN-1, baseline_idx + N_SCAN//4)]))
    fields_to_save = ALL_OUT_FIELDS[keep]
    field_shifts   = shifts_um[keep]
    field_dx       = dx_um[keep]
    field_dy       = dy_um[keep]
    print(f"\n✔ Saving key-point fields at shifts: {field_shifts}")
else:
    raise ValueError(f"Unknown SAVE_FIELDS_MODE: {SAVE_FIELDS_MODE}")

save_dict = {
    # 扫描信息
    "shifts_um":         shifts_um,
    "dx_um":             dx_um,
    "dy_um":             dy_um,
    "scan_type":         SCAN_TYPE,
    "shifted_layer":     np.int32(SHIFTED_LAYER),
    "baseline_idx":      np.int32(baseline_idx),

    # 标量指标
    "MI_per_mode_db":    MI_mat,
    "MI_mean_db":        MI_mean,
    "amp_err":           AMP,
    "IL_db":             IL,
    "optical_eff":       EFF,

    # ★ 输出光场 ★
    "output_fields":     fields_to_save.astype(np.float32),   # (N_saved, N_TEST, H, W)
    "field_shifts_um":   field_shifts,
    "field_dx_um":       field_dx,
    "field_dy_um":       field_dy,
    "roi_centers_x":     np.array([c[0] for c in roi_centers], dtype=np.int32),
    "roi_centers_y":     np.array([c[1] for c in roi_centers], dtype=np.int32),
    "r_detect":          np.int32(r_detect),

    # baseline 参考
    "baseline_MI_dB":    np.float32(mi0),
    "baseline_AmpErr":   np.float32(amp0),
    "baseline_IL_dB":    np.float32(il0),
    "baseline_OptEff":   np.float32(eff0),

    # 元数据
    "wavelength_nm":     np.float32(wl_nm),
    "num_layers":        np.int32(num_layers),
    "test_mode_indices": np.asarray(TEST_MODE_INDICES, dtype=np.int32),
    "layer_size":        np.int32(layer_size),
    "out_size":          np.int32(out_size),
    "pixel_size_um":     np.float32(px_um),
    "save_fields_mode":  SAVE_FIELDS_MODE,
    "note":              ("output_fields[i, k, :, :] = |E_out|^2 for the k-th test "
                          "mode at the i-th saved shift point."),
}

savemat(str(OUT_ROOT / "shift_analysis_with_fields.mat"),
        save_dict, do_compression=True)
np.savez(str(OUT_ROOT / "shift_analysis_with_fields.npz"), **save_dict)
print(f"\n✔ Data saved:")
print(f"    {OUT_ROOT / 'shift_analysis_with_fields.mat'}")
print(f"    {OUT_ROOT / 'shift_analysis_with_fields.npz'}")
print(f"    total output_fields size: {fields_to_save.nbytes / 1e6:.2f} MB")


# ============================================================
# 11) summary.json
# ============================================================
def find_tol(dvals, mi_curve, base, n_db):
    threshold = base - n_db
    below = mi_curve < threshold
    neg = below & (dvals < 0)
    pos = below & (dvals > 0)
    neg_bound = -float(np.max(dvals[neg])) if neg.any() else float("inf")
    pos_bound =  float(np.min(dvals[pos])) if pos.any() else float("inf")
    return neg_bound, pos_bound

summary = {
    "wavelength_nm":    wl_nm,
    "num_layers":       num_layers,
    "shifted_layer":    SHIFTED_LAYER,
    "scan_type":        SCAN_TYPE,
    "num_shifts":       N_SCAN,
    "num_modes_tested": N_TEST,
    "baseline_MI_dB":   mi0,
    "baseline_AmpErr":  amp0,
    "baseline_IL_dB":   il0,
    "baseline_OptEff":  eff0,
    "output_fields_shape": list(fields_to_save.shape),
    "save_fields_mode": SAVE_FIELDS_MODE,
}
for n_db in [1.0, 3.0, 6.0]:
    neg, pos = find_tol(shifts_um, MI_mean, mi0, n_db)
    summary[f"{n_db:.0f}dB_MI_drop_neg_um"] = neg if neg != float("inf") else 1e9
    summary[f"{n_db:.0f}dB_MI_drop_pos_um"] = pos if pos != float("inf") else 1e9

with open(OUT_ROOT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)


# ============================================================
# 12) 打印摘要
# ============================================================
print("\n" + "=" * 74)
print("SUMMARY")
print("=" * 74)
for k, v in summary.items():
    if isinstance(v, float):
        if v >= 1e8:
            print(f"  {k:<28} beyond scan range")
        else:
            print(f"  {k:<28} {v:.3f}")
    else:
        print(f"  {k:<28} {v}")
print(f"\n  Output dir : {OUT_ROOT}")
print("✅ Done.")
