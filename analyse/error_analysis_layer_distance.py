# error_analysis_gap_comparison.py
# ------------------------------------------------------------
# 一次运行三个配置, 把结果叠加到同一张图上做对比:
#   Config A: 只扫 gap 0 (L0→L1),  gap 1 固定 40μm
#   Config B: 只扫 gap 1 (L1→L2),  gap 0 固定 40μm
#   Config C: 两个 gap 同步扫描 (等价于总 z_layers 变化)
#
# 指标: MI / Amplitude Error / Insertion Loss / Optical Efficiency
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
OUTPUT_DIR = None

# ---- 要对比的配置 (每一项是 list of gap indices) ----
# 3-layer 模型: gap 0 = L0→L1, gap 1 = L1→L2
CONFIGS = [
    {"gaps": [0],    "label": "L0→L1 only",       "color": "tab:blue",   "marker": "o"},
    {"gaps": [1],    "label": "L1→L2 only",       "color": "tab:orange", "marker": "s"},
    {"gaps": [0, 1], "label": "L0→L1 & L1→L2 (sync)", "color": "tab:green",  "marker": "D"},
]

# ---- 扫描范围 (相对设计 40 μm 的 Δ) ----
DELTA_MIN_UM  = -10.0
DELTA_MAX_UM  =  10.0
DELTA_STEP_UM =   1.0

# ---- 测试模式数 ----
NUM_MODES_TEST = 6

DEVICE = "cuda:1"
SEED   = 20260802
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
z_layers_ref  = float(meta["z_layers"])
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
z_ref_um = z_layers_ref * 1e6
N_GAPS   = num_layers - 1

print(f"✔ Model: {num_layers}L, λ={wl_nm:.1f}nm, design z={z_ref_um:.2f}μm, "
      f"{N_GAPS} gaps")


# ============================================================
# 2) 输出目录
# ============================================================
if OUTPUT_DIR:
    OUT_ROOT = Path(OUTPUT_DIR)
else:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUT_ROOT = Path(f"results/gap_comparison/wl{wl_nm:.0f}nm_{num_layers}L_{ts}")
OUT_ROOT.mkdir(parents=True, exist_ok=True)
plot_dir = OUT_ROOT / "plots"; plot_dir.mkdir(parents=True, exist_ok=True)
print(f"OUT_ROOT = {OUT_ROOT}")


# ============================================================
# 3) 本征模 + ROI
# ============================================================
eigenmodes, _mi = load_complex_modes_from_mat(MAT_FILE, key="modes_field")
mmf = eigenmodes[:, :, :num_modes].transpose(2, 0, 1)
mmf_amp = np.abs(mmf)
mmf = (mmf_amp - mmf_amp.min()) / (mmf_amp.max() - mmf_amp.min() + 1e-12) \
      * np.exp(1j * np.angle(mmf))
MMF_data_ts = torch.from_numpy(mmf.astype(np.complex64))

N_TEST = min(NUM_MODES_TEST, num_modes)
TEST_MODE_INDICES = list(range(N_TEST))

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


# ============================================================
# 4) 指标计算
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
    if wl_index is None:
        wl_index = base_wl_idx
    target_eye = np.eye(num_modes, dtype=np.float32)
    mi_arr, amp_arr, il_arr, eff_arr = [], [], [], []

    for m_idx in TEST_MODE_INDICES:
        fld = MMF_data_ts[m_idx].to(device=device, dtype=torch.complex64)
        padded = pad_field_to_layer(fld, layer_size)
        x = padded[None, None].repeat(1, L, 1, 1).contiguous()
        I = model(x)[0, wl_index]

        E_in = float((torch.abs(padded) ** 2).sum().item()) + 1e-12
        E_out_total = float(I.sum().item()) + 1e-12

        wl_regions = [evaluation_regions[k * L + wl_index] for k in range(num_modes)]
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
            float(np.mean(eff_arr)))


# ============================================================
# 5) 用 per-gap 距离构造模型 (自动探测策略)
# ============================================================
_MODEL_STRATEGY = None
_PROP_ATTR_NAME = None


def _try_list_constructor(gaps_m):
    m = D2NNModelMultiWL(
        num_layers=num_layers, layer_size=layer_size,
        z_layers=list(gaps_m),
        z_prop=z_prop, pixel_size=pixel_size,
        wavelengths=wavelengths, device=device,
        padding_ratio=pad_ratio, z_input_to_first=z_in,
        base_wavelength_idx=base_wl_idx,
        out_size=out_size, padding_ratio_out=pad_ratio_out,
    ).to(device)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m


def _try_monkey_patch(gaps_m):
    global _PROP_ATTR_NAME
    z_avg = float(np.mean(gaps_m))
    m = D2NNModelMultiWL(
        num_layers=num_layers, layer_size=layer_size,
        z_layers=z_avg,
        z_prop=z_prop, pixel_size=pixel_size,
        wavelengths=wavelengths, device=device,
        padding_ratio=pad_ratio, z_input_to_first=z_in,
        base_wavelength_idx=base_wl_idx,
        out_size=out_size, padding_ratio_out=pad_ratio_out,
    ).to(device)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()

    candidates = ["z_layers", "z", "prop_dist", "distance", "z_layer"]
    hit_attr = None
    if len(m.layers) > 0:
        for attr in candidates:
            if hasattr(m.layers[0], attr):
                hit_attr = attr; break
    if hit_attr is None:
        raise RuntimeError(
            "Neither list-form z_layers nor monkey-patch worked.\n"
            "Please expose per-gap distance attribute on each layer."
        )
    _PROP_ATTR_NAME = hit_attr
    for i in range(num_layers - 1):
        setattr(m.layers[i], hit_attr, float(gaps_m[i]))
    for name in ["_kernel", "_prop_kernel", "kernel", "prop_kernel"]:
        for i in range(num_layers):
            if hasattr(m.layers[i], name):
                setattr(m.layers[i], name, None)
    return m


def build_model_with_gaps(gaps_m):
    global _MODEL_STRATEGY
    gaps_m = [float(g) for g in gaps_m]
    if _MODEL_STRATEGY is None:
        try:
            m = _try_list_constructor(gaps_m)
            _MODEL_STRATEGY = "list"
            print(f"✔ Strategy: list z_layers")
            return m
        except Exception as e:
            print(f"  [list] failed: {type(e).__name__}: {e}, falling back...")
        m = _try_monkey_patch(gaps_m)
        _MODEL_STRATEGY = "monkey_patch"
        print(f"✔ Strategy: monkey-patch '{_PROP_ATTR_NAME}'")
        return m
    if _MODEL_STRATEGY == "list":
        return _try_list_constructor(gaps_m)
    return _try_monkey_patch(gaps_m)


# ============================================================
# 6) 单个配置扫描函数
# ============================================================
def run_single_config(scan_gaps, deltas):
    """
    scan_gaps: list of gap indices to vary
    deltas   : array of Δ (μm) from design value
    return   : dict with keys MI_mat, MI_mean, AMP, IL, EFF
    """
    N = len(deltas)
    MI_mat  = np.zeros((N, N_TEST))
    MI_mean = np.zeros(N); AMP = np.zeros(N); IL = np.zeros(N); EFF = np.zeros(N)

    for i, d in enumerate(deltas):
        gaps = [z_layers_ref] * N_GAPS
        z_new = z_layers_ref + d * 1e-6
        for g in scan_gaps:
            gaps[g] = z_new

        m = build_model_with_gaps(gaps)
        mi, amp, il, eff = evaluate_all_metrics(m)
        MI_mat[i] = mi
        MI_mean[i] = mi.mean(); AMP[i] = amp; IL[i] = il; EFF[i] = eff

        del m
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    return dict(MI_mat=MI_mat, MI_mean=MI_mean, AMP=AMP, IL=IL, EFF=EFF)


# ============================================================
# 7) 扫描所有配置
# ============================================================
deltas = np.arange(DELTA_MIN_UM,
                   DELTA_MAX_UM + 0.5 * DELTA_STEP_UM,
                   DELTA_STEP_UM, dtype=np.float64)
z_scan_um = z_ref_um + deltas
N_SCAN = len(deltas)
baseline_idx = int(np.argmin(np.abs(deltas)))

print(f"\nΔ range: [{DELTA_MIN_UM}, {DELTA_MAX_UM}] μm, "
      f"step={DELTA_STEP_UM} μm, N={N_SCAN}")

results = []
for c_idx, cfg in enumerate(CONFIGS):
    print(f"\n=== Config {c_idx+1}/{len(CONFIGS)}: {cfg['label']} "
          f"(gaps={cfg['gaps']}) ===")
    res = run_single_config(cfg["gaps"], deltas)
    results.append(res)

    # baseline (Δ=0) 参考数值
    print(f"  baseline @ Δ=0: MI={res['MI_mean'][baseline_idx]:+.2f}dB, "
          f"AmpErr={res['AMP'][baseline_idx]:.4f}, "
          f"IL={res['IL'][baseline_idx]:.2f}dB, "
          f"η={res['EFF'][baseline_idx]*100:.2f}%")

# 三个配置的 baseline 应该基本一致 (都是 Δ=0), 取平均作为参考线
mi0  = float(np.mean([r["MI_mean"][baseline_idx] for r in results]))
amp0 = float(np.mean([r["AMP"][baseline_idx]     for r in results]))
il0  = float(np.mean([r["IL"][baseline_idx]      for r in results]))
eff0 = float(np.mean([r["EFF"][baseline_idx]     for r in results]))
print(f"\nBaseline (averaged): MI={mi0:+.2f}dB | AmpErr={amp0:.4f} | "
      f"IL={il0:.2f}dB | η={eff0*100:.2f}%")


# ============================================================
# 8) 绘图 —— 三条曲线叠加
# ============================================================
def _add_twin_delta_axis(ax):
    ax2 = ax.twiny()
    ax2.set_xlim(ax.get_xlim())
    ticks = ax.get_xticks()
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([f"{t - z_ref_um:+.1f}" for t in ticks], fontsize=8)
    ax2.set_xlabel(f"Δ from design (μm)", fontsize=9)


# ---- Fig 1: MI 单张 (3 条曲线叠加) ----
fig, ax = plt.subplots(figsize=(10, 6))
for cfg, res in zip(CONFIGS, results):
    ax.plot(z_scan_um, res["MI_mean"], marker=cfg["marker"], color=cfg["color"],
            linewidth=2.5, markersize=7, label=cfg["label"])
ax.axhline(mi0, color="k", linestyle="--", alpha=0.5,
           label=f"baseline = {mi0:.2f} dB")
ax.axhline(mi0 - 3, color="gray", linestyle=":", alpha=0.5, label="−3 dB")
ax.axvline(z_ref_um, color="r", linestyle=":", alpha=0.6,
           label=f"design = {z_ref_um:.1f} μm")
ax.set_xlabel("Distance of scanned gap(s) [μm]", fontsize=12)
ax.set_ylabel("Mean Mode Isolation (dB)", fontsize=12)
ax.set_title(f"MI vs. inter-layer distance — {num_layers}L D2NN, λ={wl_nm:.0f} nm, "
             f"{N_TEST} modes",
             fontsize=13, fontweight="bold")
ax.grid(alpha=0.3, linestyle="--")
ax.legend(fontsize=10, loc="best")
_add_twin_delta_axis(ax)
fig.tight_layout()
fig.savefig(plot_dir / "compare_MI.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"\n✔ Fig1 (MI compare) -> {plot_dir/'compare_MI.png'}")


# ---- Fig 2: 4 指标 (2×2), 每张图三条曲线 ----
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

def _plot_metric(ax, key, base, ylabel, title, scale=1.0):
    for cfg, res in zip(CONFIGS, results):
        ax.plot(z_scan_um, res[key]*scale, marker=cfg["marker"],
                color=cfg["color"], linewidth=2, markersize=6,
                label=cfg["label"])
    ax.axhline(base*scale, color="k", ls="--", alpha=0.5,
               label=f"baseline={base*scale:.3f}")
    ax.axvline(z_ref_um, color="r", ls=":", alpha=0.6,
               label=f"design={z_ref_um:.1f}μm")
    ax.set_xlabel("Distance of scanned gap(s) (μm)")
    ax.set_ylabel(ylabel); ax.set_title(title)
    ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="best")
    _add_twin_delta_axis(ax)

_plot_metric(axes[0,0], "MI_mean", mi0,  "MI (dB)",              "MI comparison")
_plot_metric(axes[0,1], "AMP",     amp0, "Amplitude Error",       "AmpErr comparison")
_plot_metric(axes[1,0], "IL",      il0,  "Insertion Loss (dB)",   "IL comparison")
_plot_metric(axes[1,1], "EFF",     eff0, "Optical Efficiency (%)", "η comparison",
             scale=100.0)

fig.suptitle(f"Inter-layer gap comparison — {num_layers}L D2NN, λ={wl_nm:.0f}nm, "
             f"{N_TEST} modes",
             fontweight="bold", fontsize=13)
fig.tight_layout()
fig.savefig(plot_dir / "compare_all_metrics.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"✔ Fig2 (all metrics compare) -> {plot_dir/'compare_all_metrics.png'}")


# ============================================================
# 9) 容差摘要 (每个配置分别算)
# ============================================================
def find_ndb_tolerance_symmetric(dvals, mi_curve, baseline, n_db):
    threshold = baseline - n_db
    below = mi_curve < threshold
    neg_mask = below & (dvals < 0)
    pos_mask = below & (dvals > 0)
    neg_bound = -float(np.max(dvals[neg_mask])) if neg_mask.any() else float("inf")
    pos_bound =  float(np.min(dvals[pos_mask])) if pos_mask.any() else float("inf")
    return neg_bound, pos_bound


print("\n" + "=" * 82)
print(f"{'Configuration':<32} {'−1dB Δ (μm)':>15} {'−3dB Δ (μm)':>15} {'−6dB Δ (μm)':>15}")
print("=" * 82)

summary = {"design_z_um": z_ref_um, "baseline_MI_dB": mi0, "configs": []}
for cfg, res in zip(CONFIGS, results):
    row = {"label": cfg["label"], "gaps": cfg["gaps"]}
    parts = [cfg["label"]]
    for n_db in [1.0, 3.0, 6.0]:
        neg, pos = find_ndb_tolerance_symmetric(deltas, res["MI_mean"], mi0, n_db)
        n_str = "∞" if neg == float("inf") else f"{neg:.2f}"
        p_str = "∞" if pos == float("inf") else f"{pos:.2f}"
        parts.append(f"{'−'+n_str:>7s}/+{p_str:<6s}")
        row[f"{n_db:.0f}dB_neg_um"] = neg
        row[f"{n_db:.0f}dB_pos_um"] = pos
    summary["configs"].append(row)
    print(f"{parts[0]:<32} {parts[1]:>15} {parts[2]:>15} {parts[3]:>15}")

# JSON 存不下 inf, 转成大数
def _clean(v):
    return 1e9 if v == float("inf") else v
for cfg_dict in summary["configs"]:
    for k in cfg_dict:
        if isinstance(cfg_dict[k], float):
            cfg_dict[k] = _clean(cfg_dict[k])

with open(OUT_ROOT / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)


# ============================================================
# 10) 保存原始数据
# ============================================================
save_dict = {
    "wavelength_nm":     np.array([wl_nm]),
    "num_layers":        np.array([num_layers], dtype=np.int32),
    "design_z_um":       np.array([z_ref_um]),
    "z_scan_um":         z_scan_um,
    "delta_um":          deltas,
    "baseline_MI_dB":    np.array([mi0]),
    "baseline_AmpErr":   np.array([amp0]),
    "baseline_IL_dB":    np.array([il0]),
    "baseline_OptEff":   np.array([eff0]),
}
for i, (cfg, res) in enumerate(zip(CONFIGS, results)):
    tag = "cfg" + str(i)
    save_dict[f"{tag}_label"]     = np.array([cfg["label"]], dtype=object)
    save_dict[f"{tag}_gaps"]      = np.asarray(cfg["gaps"], dtype=np.int32)
    save_dict[f"{tag}_MI_permode"] = res["MI_mat"]
    save_dict[f"{tag}_MI_mean"]   = res["MI_mean"]
    save_dict[f"{tag}_AmpErr"]    = res["AMP"]
    save_dict[f"{tag}_IL_db"]     = res["IL"]
    save_dict[f"{tag}_OptEff"]    = res["EFF"]

savemat(str(OUT_ROOT / "gap_comparison.mat"), save_dict)
np.savez(str(OUT_ROOT / "gap_comparison.npz"), **save_dict)

print(f"\n✔ All results saved to: {OUT_ROOT}")
print("✅ Done.")
