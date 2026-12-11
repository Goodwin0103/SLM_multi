"""对比 3 种 label 排列方式对 Mode Isolation vs 输入位置的影响。

三种布局:
    1) grid_3x2   — 3 列 × 2 行 矩形网格（原本 mainfor6_wl.py 用的）
    2) ring       — 6 点圆环均匀分布
    3) ring_rot30 — 6 点圆环 (旋转 30°, 避免与 LP21_cos 对齐)

用法:
    python sim_input_position_scan_layouts.py
"""

from __future__ import annotations

import copy
import json
import random
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from scipy.io import savemat
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader, TensorDataset

# ============================================================
# Baseline config
# ============================================================
SEED = 424242
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

NUM_MODES        = 6
NUM_LAYERS       = 3
FIELD_SIZE       = 110
LAYER_SIZE       = 110
PIXEL_SIZE       = 1e-6
WAVELENGTH       = 1.55e-6
Z_INPUT_TO_FIRST = 40e-6
Z_LAYERS         = 40e-6
Z_PROP           = 120e-6
PADDING_RATIO    = 0.5
FOCUS_RADIUS     = 5
DETECT_SIZE      = 10

EPOCHS           = 1000
LR               = 1.99
LR_GAMMA         = 0.99
BATCH_SIZE       = 16

SCAN_OFFSETS_UM = np.array([-40, -30, -20, -10, 0, 10, 20, 30, 40, 50, 60, 70, 80],
                           dtype=np.float64)

# 三种布局
LAYOUTS = ["grid_3x2", "ring", "ring_rot30"]

MAT_FILE = "mmf_55modes_GRIN_LP_complex_50_PD1.00_r25.mat"

OUTPUT_DIR = Path(f"results/sim_layout_compare_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Propagation helpers (与原脚本一致)
# ============================================================
def complex_pad(E, pad_h, pad_w):
    Er = torch.view_as_real(E)
    Er_pad = F.pad(Er, (0, 0, pad_w, pad_w, pad_h, pad_h), mode="constant", value=0)
    return torch.view_as_complex(Er_pad.contiguous())


def complex_crop(E_pad, H, W, pad_h, pad_w):
    return E_pad[..., pad_h:pad_h + H, pad_w:pad_w + W].contiguous()


def make_kz(N, dx, lam, device):
    fx = torch.fft.fftshift(torch.fft.fftfreq(N, d=dx)).to(device)
    fxx, fyy = torch.meshgrid(fx, fx, indexing="ij")
    argument = (2 * torch.pi) ** 2 * ((1.0 / lam) ** 2 - fxx ** 2 - fyy ** 2)
    tmp = torch.sqrt(torch.abs(argument))
    kz = torch.where(argument >= 0, tmp, 1j * tmp).to(torch.complex64)
    return kz


class Propagation(nn.Module):
    def __init__(self, units, dx, lam, z, device, pad_px=0):
        super().__init__()
        self.units = units
        self.dx = dx
        self.lam = lam
        self.z = z
        self.pad_px = int(pad_px)
        self.register_buffer("kz_base", make_kz(units, dx, lam, device))
        if self.pad_px > 0:
            units_pad = units + 2 * self.pad_px
            self.register_buffer("kz_pad", make_kz(units_pad, dx, lam, device))
        else:
            self.kz_pad = None

    def _propagate(self, E, kz, z):
        E = E.to(torch.complex64)
        C = torch.fft.fftshift(torch.fft.fft2(E))
        return torch.fft.ifft2(torch.fft.ifftshift(C * torch.exp(1j * kz * z)))

    def forward(self, inputs, z_override=None):
        B, C, H, W = inputs.shape
        z = float(z_override) if z_override is not None else self.z
        if self.pad_px > 0:
            p = self.pad_px
            Ein = complex_pad(inputs.squeeze(1), p, p)
            Eout = self._propagate(Ein, self.kz_pad, z)
            return complex_crop(Eout, H, W, p, p).unsqueeze(1)
        else:
            return self._propagate(inputs, self.kz_base, z)


class DiffractionLayer(nn.Module):
    def __init__(self, units, dx, lam, z, device, pad_px=0):
        super().__init__()
        self.units = units
        self.dx = dx
        self.lam = lam
        self.z = z
        self.pad_px = int(pad_px)
        self.phase = nn.Parameter(torch.randn(units, units, dtype=torch.float32))
        self.register_buffer("kz_base", make_kz(units, dx, lam, device))
        if self.pad_px > 0:
            units_pad = units + 2 * self.pad_px
            self.register_buffer("kz_pad", make_kz(units_pad, dx, lam, device))
        else:
            self.kz_pad = None

    def _propagate(self, E, kz, z):
        E = E.to(torch.complex64)
        C = torch.fft.fftshift(torch.fft.fft2(E))
        return torch.fft.ifft2(torch.fft.ifftshift(C * torch.exp(1j * kz * z)))

    def forward(self, inputs):
        B, C, H, W = inputs.shape
        phase_c = torch.exp(1j * self.phase.to(inputs.device, dtype=torch.float32)).to(torch.complex64)
        if self.pad_px > 0:
            p = self.pad_px
            Ein = complex_pad(inputs.squeeze(1), p, p)
            phase_big = torch.ones(H + 2 * p, W + 2 * p, dtype=torch.complex64, device=inputs.device)
            phase_big[p:p + H, p:p + W] = phase_c
            Ein = Ein * phase_big
            Eout = self._propagate(Ein, self.kz_pad, self.z)
            return complex_crop(Eout, H, W, p, p).unsqueeze(1)
        else:
            Ein = inputs * phase_c.unsqueeze(0).unsqueeze(0)
            return self._propagate(Ein, self.kz_base, self.z)


class D2NNModel(nn.Module):
    def __init__(self, num_layers, layer_size, z_layers, z_prop, pixel_size,
                 wavelength, device, padding_ratio=0.5, z_input_to_first=0.0):
        super().__init__()
        pad_px = int(round(layer_size * padding_ratio))
        self.pre_propagation = Propagation(layer_size, pixel_size, wavelength,
                                           z_input_to_first, device, pad_px=pad_px)
        self.layers = nn.ModuleList([
            DiffractionLayer(layer_size, pixel_size, wavelength, z_layers, device, pad_px=pad_px)
            for _ in range(num_layers)
        ])
        self.propagation = Propagation(layer_size, pixel_size, wavelength, z_prop,
                                       device, pad_px=pad_px)

    def forward(self, x, z_input_to_first_override=None):
        x = self.pre_propagation(x, z_override=z_input_to_first_override)
        for layer in self.layers:
            x = layer(x)
        x = self.propagation(x)
        return torch.abs(x) ** 2


# ============================================================
# ★ Label 排列方式 (三种)
# ============================================================
def compute_centers_grid_3x2(H: int, W: int, N: int,
                              margin_ratio: float = 0.15) -> list[tuple[int, int]]:
    """3×2 矩形网格 (原本 mainfor6_wl.py 用的方式)"""
    assert N == 6, "grid_3x2 只支持 N=6"
    m = int(H * margin_ratio)
    xs = np.linspace(m, W - 1 - m, 3)
    ys = np.linspace(m, H - 1 - m, 2)
    centers = []
    for y in ys:
        for x in xs:
            centers.append((int(round(y)), int(round(x))))
    return centers


def compute_centers_ring(H: int, W: int, N: int,
                          radius_ratio: float = 0.35,
                          angle_offset_deg: float = 0.0) -> list[tuple[int, int]]:
    """6 点圆环均匀分布 (可选旋转)"""
    cx, cy = W // 2, H // 2
    R = int(min(H, W) * radius_ratio)
    centers = []
    ang_off = np.deg2rad(angle_offset_deg)
    for i in range(N):
        theta = 2 * np.pi * i / N + ang_off
        x = int(round(cx + R * np.cos(theta)))
        y = int(round(cy + R * np.sin(theta)))
        centers.append((y, x))
    return centers


def compute_centers(layout: str, H: int, W: int, N: int) -> list[tuple[int, int]]:
    if layout == "grid_3x2":
        return compute_centers_grid_3x2(H, W, N)
    elif layout == "ring":
        return compute_centers_ring(H, W, N, angle_offset_deg=0.0)
    elif layout == "ring_rot30":
        return compute_centers_ring(H, W, N, angle_offset_deg=30.0)
    else:
        raise ValueError(f"unknown layout: {layout}")


def circle_pattern(H: int, W: int, cy: int, cx: int, radius: int) -> np.ndarray:
    yy, xx = np.ogrid[:H, :W]
    return ((yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2).astype(np.float32)


def make_labels(layout: str, H: int, W: int, N: int, radius: int
                ) -> tuple[np.ndarray, list, list]:
    """返回 (labels[H,W,N], evaluation_regions, centers)"""
    centers = compute_centers(layout, H, W, N)
    labels = np.zeros((H, W, N), dtype=np.float32)
    evaluation_regions = []
    for i, (cy, cx) in enumerate(centers):
        labels[..., i] = circle_pattern(H, W, cy, cx, radius)
        rx0 = max(0, cx - radius); rx1 = min(W, cx + radius)
        ry0 = max(0, cy - radius); ry1 = min(H, cy + radius)
        evaluation_regions.append((rx0, rx1, ry0, ry1))
    return labels, evaluation_regions, centers


# ============================================================
# Mode data
# ============================================================
def load_modes_from_mat(mat_path, num_modes):
    from scipy.io import loadmat
    try:
        data = loadmat(mat_path)
    except NotImplementedError:
        import mat73
        data = mat73.loadmat(mat_path)
    for key in ("modes_field", "modes", "eigenmodes"):
        if key in data:
            arr = np.asarray(data[key], dtype=np.complex64)
            break
    else:
        raise KeyError(f"No known key in {mat_path}")
    print(f"  Loaded modes shape: {arr.shape}")
    modes = arr[:, :, :num_modes]
    a = np.abs(modes)
    a_norm = (a - a.min()) / (a.max() - a.min() + 1e-12)
    return (a_norm * np.exp(1j * np.angle(modes))).astype(np.complex64)


def resize_modes_to_field(modes_hwM, field_size):
    H_src, W_src, M = modes_hwM.shape
    if H_src == field_size and W_src == field_size:
        return modes_hwM
    modes_t = torch.from_numpy(modes_hwM).permute(2, 0, 1).unsqueeze(0)
    real = F.interpolate(modes_t.real, size=(field_size, field_size),
                         mode="bilinear", align_corners=False)
    imag = F.interpolate(modes_t.imag, size=(field_size, field_size),
                         mode="bilinear", align_corners=False)
    return (real + 1j * imag).squeeze(0).permute(1, 2, 0).numpy().astype(np.complex64)


def build_dataset(modes_hwM, labels_hwM, field_size, layer_size):
    N = modes_hwM.shape[2]
    inputs, targets = [], []
    pad = (layer_size - field_size) // 2
    for i in range(N):
        input_padded = np.zeros((layer_size, layer_size), dtype=np.complex64)
        input_padded[pad:pad + field_size, pad:pad + field_size] = modes_hwM[:, :, i]
        inputs.append(input_padded)
        targets.append(labels_hwM[:, :, i])
    inputs_tensor = torch.from_numpy(np.stack(inputs)).unsqueeze(1)
    targets_tensor = torch.from_numpy(np.stack(targets)).unsqueeze(1)
    return TensorDataset(inputs_tensor, targets_tensor)


# ============================================================
# Mode isolation
# ============================================================
def circle_mask(h, w, r, device):
    yy, xx = torch.meshgrid(torch.arange(h, device=device),
                             torch.arange(w, device=device),
                             indexing="ij")
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    return (((yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2).to(torch.float32)


@torch.no_grad()
def compute_mode_isolation(model, dataset, evaluation_regions, detect_radius,
                            z_input, device):
    model.eval()
    N = len(dataset)
    per_mode = np.zeros(N, dtype=np.float64)
    for i in range(N):
        inputs, _ = dataset[i]
        x = inputs.unsqueeze(0).to(device=device, dtype=torch.complex64)
        I_out = model(x, z_input_to_first_override=z_input)
        if I_out.ndim == 4:
            I_out = I_out[0, 0]
        else:
            I_out = I_out[0]
        energies = []
        for (x0, x1, y0, y1) in evaluation_regions:
            patch = I_out[y0:y1, x0:x1]
            hh, ww = patch.shape
            cmask = circle_mask(hh, ww, float(detect_radius), device=I_out.device)
            energies.append(float((patch * cmask).sum().item()))
        energies = np.asarray(energies)
        E_t = energies[i]
        E_other = energies.sum() - E_t
        per_mode[i] = 10.0 * np.log10(max(E_t, 1e-12) / max(E_other, 1e-12))
    return float(np.mean(per_mode)), per_mode


# ============================================================
# 训练 & 扫描一个 layout
# ============================================================
def train_and_scan(layout: str, modes: np.ndarray) -> dict:
    layout_dir = OUTPUT_DIR / layout
    layout_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'=' * 70}\nLayout: {layout}\n{'=' * 70}")

    # ---- Labels ----
    labels, eval_regions, centers = make_labels(
        layout, LAYER_SIZE, LAYER_SIZE, NUM_MODES, FOCUS_RADIUS
    )

    # 可视化 ROI 布局
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(labels.sum(axis=2), cmap="viridis")
    for i, (cy, cx) in enumerate(centers):
        ax.add_patch(Circle((cx, cy), FOCUS_RADIUS, edgecolor="cyan",
                             facecolor="none", linewidth=1.5))
        ax.text(cx, cy, f"M{i+1}", ha="center", va="center",
                color="white", fontsize=10, weight="bold")
    ax.set_title(f"ROI Layout: {layout}")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(layout_dir / "label_layout.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    dataset = build_dataset(modes, labels, FIELD_SIZE, LAYER_SIZE)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))

    # ---- 训练 (每个 layout 独立训练) ----
    print(f"  Training model for {layout}...")
    model = D2NNModel(NUM_LAYERS, LAYER_SIZE, Z_LAYERS, Z_PROP,
                     PIXEL_SIZE, WAVELENGTH, device,
                     padding_ratio=PADDING_RATIO,
                     z_input_to_first=Z_INPUT_TO_FIRST).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = ExponentialLR(optimizer, gamma=LR_GAMMA)

    losses = []
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        for images, targets in loader:
            images = images.to(device=device, dtype=torch.complex64, non_blocking=True)
            targets = targets.to(device=device, dtype=torch.float32, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            if outputs.ndim == 3:
                outputs = outputs.unsqueeze(1)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()
        losses.append(epoch_loss / len(loader))
        if epoch == 1 or epoch % 200 == 0 or epoch == EPOCHS:
            print(f"    epoch {epoch}/{EPOCHS} | loss = {losses[-1]:.4e} | "
                  f"elapsed {time.time()-t0:.0f}s")

    # 训练曲线
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(losses)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title(f"Loss ({layout})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(layout_dir / "loss.png", dpi=150)
    plt.close(fig)

    # ---- 扫描输入位置 ----
    print(f"  Scanning input position for {layout}...")
    scan_positions_um = SCAN_OFFSETS_UM + (Z_INPUT_TO_FIRST * 1e6)
    mean_iso_list = []
    per_mode_iso_list = []
    for offset_um, position_um in zip(SCAN_OFFSETS_UM, scan_positions_um):
        z_pos_m = position_um * 1e-6
        mean_iso, per_mode = compute_mode_isolation(
            model, dataset, eval_regions, FOCUS_RADIUS,
            z_input=z_pos_m, device=device
        )
        mean_iso_list.append(mean_iso)
        per_mode_iso_list.append(per_mode)
        star = " ★" if abs(offset_um) < 1e-6 else ""
        print(f"    offset = {offset_um:+6.1f} μm | mean = {mean_iso:5.2f} dB{star}")

    result = {
        "layout": layout,
        "offsets_um": SCAN_OFFSETS_UM.copy(),
        "mean_iso_db": np.array(mean_iso_list),
        "per_mode_iso_db": np.stack(per_mode_iso_list),
        "centers": centers,
    }

    # ---- 保存 ----
    with open(layout_dir / "scan_results.csv", "w") as f:
        header = "offset_um,mean_iso_db," + ",".join(f"mode{m+1}_iso_db" for m in range(NUM_MODES))
        f.write(header + "\n")
        for i in range(len(SCAN_OFFSETS_UM)):
            per_mode_str = ",".join(f"{v:.4f}" for v in result["per_mode_iso_db"][i])
            f.write(f"{result['offsets_um'][i]:.1f},{result['mean_iso_db'][i]:.4f},{per_mode_str}\n")

    # 单 layout per-mode 图
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = plt.cm.tab10.colors
    for m in range(NUM_MODES):
        ax.plot(SCAN_OFFSETS_UM, result["per_mode_iso_db"][:, m],
                marker="o", markersize=6, linewidth=1.5,
                color=colors[m % 10], label=f"Mode {m+1}")
    ax.plot(SCAN_OFFSETS_UM, result["mean_iso_db"],
            marker="D", markersize=8, linewidth=2.5, color="black",
            label="Mean", zorder=5)
    ax.axvline(0, color="red", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xlabel("Input Position Offset from Baseline (μm)")
    ax.set_ylabel("Mode Isolation (dB)")
    ax.set_title(f"Per-Mode Isolation ({layout})")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(fontsize=9, ncol=2)
    ax.set_xticks(SCAN_OFFSETS_UM)
    fig.tight_layout()
    fig.savefig(layout_dir / "per_mode_isolation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    return result


# ============================================================
# 主流程
# ============================================================
def main():
    print(f"Output: {OUTPUT_DIR}")

    # ---- Load modes 一次 ----
    print(f"\nLoading modes from: {MAT_FILE}")
    modes = load_modes_from_mat(MAT_FILE, NUM_MODES)
    modes = resize_modes_to_field(modes, FIELD_SIZE)

    # ---- 训练三种 layout 各一次 ----
    all_results = []
    for layout in LAYOUTS:
        r = train_and_scan(layout, modes)
        all_results.append(r)

    # ============================================================
    # 汇总对比图
    # ============================================================
    print(f"\n{'=' * 70}\nGenerating comparison plots...\n{'=' * 70}")

    # 1) Mean isolation 三种 layout 一张图
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = plt.cm.tab10.colors
    markers = ["o", "s", "^"]
    for i, r in enumerate(all_results):
        ax.plot(r["offsets_um"], r["mean_iso_db"],
                marker=markers[i], markersize=8, linewidth=2.2,
                color=colors[i], label=r["layout"])
    ax.axvline(0, color="red", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xlabel("Input Position Offset from Baseline (μm)")
    ax.set_ylabel("Mean Mode Isolation (dB)")
    ax.set_title("Mean Isolation vs Input Position (3 layouts compared)")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(title="Layout", fontsize=10)
    ax.set_xticks(SCAN_OFFSETS_UM)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "compare_mean_isolation.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2) Mode 4 三种 layout 一张图 (关键对比!)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, r in enumerate(all_results):
        ax.plot(r["offsets_um"], r["per_mode_iso_db"][:, 3],   # Mode 4 (0-indexed = 3)
                marker=markers[i], markersize=8, linewidth=2.2,
                color=colors[i], label=r["layout"])
    ax.axvline(0, color="red", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xlabel("Input Position Offset from Baseline (μm)")
    ax.set_ylabel("Mode 4 Isolation (dB)")
    ax.set_title("Mode 4 Sensitivity: Does layout matter?")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(title="Layout", fontsize=10)
    ax.set_xticks(SCAN_OFFSETS_UM)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "compare_mode4_isolation.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3) 6×3 大图: 每个 mode 一张 subplot, 每张里画 3 条 layout 曲线
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
    for m in range(NUM_MODES):
        ax = axes[m // 3, m % 3]
        for i, r in enumerate(all_results):
            ax.plot(r["offsets_um"], r["per_mode_iso_db"][:, m],
                    marker=markers[i], markersize=5, linewidth=1.6,
                    color=colors[i], label=r["layout"])
        ax.set_title(f"Mode {m+1}", fontsize=11)
        ax.axvline(0, color="red", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.grid(alpha=0.3)
        if m == 0:
            ax.legend(fontsize=7, loc="lower left")
    for ax in axes[-1, :]:
        ax.set_xlabel("Offset (μm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Isolation (dB)")
    fig.suptitle("Per-Mode Isolation Across 3 Layouts", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "compare_all_modes.png",
                dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---- 保存汇总 CSV ----
    with open(OUTPUT_DIR / "summary.csv", "w") as f:
        f.write("layout,offset_um,mean_iso_db," +
                ",".join(f"mode{m+1}" for m in range(NUM_MODES)) + "\n")
        for r in all_results:
            for i in range(len(r["offsets_um"])):
                per_mode = ",".join(f"{v:.4f}" for v in r["per_mode_iso_db"][i])
                f.write(f"{r['layout']},{r['offsets_um'][i]:.1f},"
                        f"{r['mean_iso_db'][i]:.4f},{per_mode}\n")

    # ---- 打印总结 ----
    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    print(f"{'Layout':<15} {'Baseline':<12} {'@+80μm':<10} {'Mode 4 drop':<12}")
    print("-" * 70)
    for r in all_results:
        baseline_iso = r["mean_iso_db"][np.argmin(np.abs(r["offsets_um"]))]
        far_iso = r["mean_iso_db"][-1]
        mode4_drop = r["per_mode_iso_db"][-1, 3] - r["per_mode_iso_db"][np.argmin(np.abs(r["offsets_um"])), 3]
        print(f"{r['layout']:<15} {baseline_iso:>8.2f} dB {far_iso:>8.2f} dB {mode4_drop:>+8.2f} dB")

    print(f"\n✔ All results in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
