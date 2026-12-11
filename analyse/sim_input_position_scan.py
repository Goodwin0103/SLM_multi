"""
输入位置扫描仿真：训练 baseline 后，改变推理时 z_input_to_first 距离，
观察 mode isolation 的变化。

Baseline:
    6 modes, 3 layers
    field_size = 110 × 110 (pixel_size = 1 μm)
    z_input_to_first = 40 μm  (输入到第一层)
    z_layers = 40 μm  (层间)
    z_prop = 120 μm  (末层到相机)
    focus_radius = 5 (10 μm 直径)

扫描: z_input_to_first ∈ {20, 30, 40, 50, ..., 120} μm
        (相对 baseline 40 μm 的偏移: -20 ~ +80 μm)

用法:
    python sim_input_position_scan.py
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from scipy.io import savemat
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader, TensorDataset

# ============================================================
# Config (all baseline params)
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

# ---- Baseline parameters ----
NUM_MODES        = 6
NUM_LAYERS       = 5
FIELD_SIZE       = 110              # 输入 pupil 尺寸 (pixels)
LAYER_SIZE       = 110              # SLM 层尺寸 (pixels), = FIELD_SIZE
PIXEL_SIZE       = 1e-6             # 1 μm/pixel
WAVELENGTH       = 0.532e-6          # 532 nm
Z_INPUT_TO_FIRST = 40e-6            # 40 μm (baseline)
Z_LAYERS         = 40e-6            # 40 μm layer spacing
Z_PROP           = 120e-6           # 120 μm last layer to camera
PADDING_RATIO    = 0.5              # 每边 pad 55 pixels
FOCUS_RADIUS     = 5                # 10 μm diameter -> radius 5 px
DETECT_SIZE      = 10               # ROI square size

# ---- Training hyperparameters ----
EPOCHS           = 1000
LR               = 1.99
LR_GAMMA         = 0.99
BATCH_SIZE       = 16
PHASE_OPTION     = 4                # eigenmode training

# ---- Scan configuration ----
# z_input_to_first offsets (μm) relative to baseline 40 μm
# baseline offset = 0 (position = 40 μm)
# Requested: -20, -10, 0, 10, 20, 30, 40, 50, 60, 70, 80
SCAN_OFFSETS_UM = np.array([-40, -30, -20, -10, 0, 10, 20, 30, 40, 50, 60, 70, 80], dtype=np.float64)
# SCAN_OFFSETS_UM = np.array([ -10, 0, 10, ], dtype=np.float64)

# .mat 文件路径 (6 modes)
MAT_FILE = "mmf_55modes_GRIN_LP_complex_50_PD1.00_r25.mat"

# 输出目录
OUTPUT_DIR = Path(f"results/sim_input_position_scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Output: {OUTPUT_DIR}")


# ============================================================
# Propagation helpers
# ============================================================
def complex_pad(E: torch.Tensor, pad_h: int, pad_w: int) -> torch.Tensor:
    Er = torch.view_as_real(E)
    Er_pad = F.pad(Er, (0, 0, pad_w, pad_w, pad_h, pad_h), mode="constant", value=0)
    return torch.view_as_complex(Er_pad.contiguous())


def complex_crop(E_pad: torch.Tensor, H: int, W: int, pad_h: int, pad_w: int) -> torch.Tensor:
    return E_pad[..., pad_h:pad_h + H, pad_w:pad_w + W].contiguous()


def make_kz(N: int, dx: float, lam: float, device: torch.device) -> torch.Tensor:
    fx = torch.fft.fftshift(torch.fft.fftfreq(N, d=dx)).to(device)
    fxx, fyy = torch.meshgrid(fx, fx, indexing="ij")
    argument = (2 * torch.pi) ** 2 * ((1.0 / lam) ** 2 - fxx ** 2 - fyy ** 2)
    tmp = torch.sqrt(torch.abs(argument))
    kz = torch.where(argument >= 0, tmp, 1j * tmp).to(torch.complex64)
    return kz


# ============================================================
# Model
# ============================================================
class Propagation(nn.Module):
    """自由角谱传播 (无相位掩模)"""

    def __init__(self, units: int, dx: float, lam: float, z: float,
                 device: torch.device, pad_px: int = 0):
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

    def _propagate(self, E: torch.Tensor, kz: torch.Tensor, z: float) -> torch.Tensor:
        E = E.to(torch.complex64)
        C = torch.fft.fftshift(torch.fft.fft2(E))
        return torch.fft.ifft2(torch.fft.ifftshift(C * torch.exp(1j * kz * z)))

    def forward(self, inputs: torch.Tensor, z_override: float | None = None) -> torch.Tensor:
        """
        inputs: (B, 1, H, W) complex64
        z_override: 若给定，则覆盖 self.z（用于扫描传播距离时不重建模型）
        """
        B, C, H, W = inputs.shape
        z = float(z_override) if z_override is not None else self.z

        if self.pad_px > 0:
            p = self.pad_px
            Ein = complex_pad(inputs.squeeze(1), p, p)
            Eout = self._propagate(Ein, self.kz_pad, z)
            Eout = complex_crop(Eout, H, W, p, p).unsqueeze(1)
            return Eout
        else:
            return self._propagate(inputs, self.kz_base, z)


class DiffractionLayer(nn.Module):
    """相位调制层 + 传播"""

    def __init__(self, units: int, dx: float, lam: float, z: float,
                 device: torch.device, pad_px: int = 0):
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

    def _propagate(self, E: torch.Tensor, kz: torch.Tensor, z: float) -> torch.Tensor:
        E = E.to(torch.complex64)
        C = torch.fft.fftshift(torch.fft.fft2(E))
        return torch.fft.ifft2(torch.fft.ifftshift(C * torch.exp(1j * kz * z)))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        B, C, H, W = inputs.shape
        phase_c = torch.exp(1j * self.phase.to(inputs.device, dtype=torch.float32)).to(torch.complex64)

        if self.pad_px > 0:
            p = self.pad_px
            Ein = complex_pad(inputs.squeeze(1), p, p)
            phase_big = torch.ones(H + 2 * p, W + 2 * p, dtype=torch.complex64, device=inputs.device)
            phase_big[p:p + H, p:p + W] = phase_c
            Ein = Ein * phase_big
            Eout = self._propagate(Ein, self.kz_pad, self.z)
            Eout = complex_crop(Eout, H, W, p, p).unsqueeze(1)
            return Eout
        else:
            Ein = inputs * phase_c.unsqueeze(0).unsqueeze(0)
            return self._propagate(Ein, self.kz_base, self.z)


class D2NNModelWithVariableInputProp(nn.Module):
    """
    与你原始的 D2NNModel 结构相同，但允许在 forward 时覆盖 pre_propagation 的距离。
    """

    def __init__(self, num_layers: int, layer_size: int,
                 z_layers: float, z_prop: float, pixel_size: float,
                 wavelength: float, device: torch.device,
                 padding_ratio: float = 0.5, z_input_to_first: float = 0.0):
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

    def forward(self, x: torch.Tensor,
                z_input_to_first_override: float | None = None) -> torch.Tensor:
        # 允许推理时覆盖第一段距离
        x = self.pre_propagation(x, z_override=z_input_to_first_override)
        for layer in self.layers:
            x = layer(x)
        x = self.propagation(x)
        return torch.abs(x) ** 2      # intensity


# ============================================================
# .mat loader (少量 fallback)
# ============================================================
def load_modes_from_mat(mat_path: str, num_modes: int) -> np.ndarray:
    """从 .mat 加载 (H, W, M) complex，只保留前 num_modes 个。"""
    try:
        from scipy.io import loadmat
        data = loadmat(mat_path)
        for key in ("modes_field", "modes", "eigenmodes"):
            if key in data:
                arr = np.asarray(data[key], dtype=np.complex64)
                break
        else:
            raise KeyError(f"No known key in {mat_path}. Keys: {list(data.keys())}")
    except NotImplementedError:
        import mat73
        data = mat73.loadmat(mat_path)
        for key in ("modes_field", "modes", "eigenmodes"):
            if key in data:
                arr = np.asarray(data[key], dtype=np.complex64)
                break
        else:
            raise KeyError(f"No known key in {mat_path}. Keys: {list(data.keys())}")

    print(f"Loaded modes shape: {arr.shape}, dtype: {arr.dtype}")
    if arr.shape[2] < num_modes:
        raise ValueError(f"Requested {num_modes} modes, but file has only {arr.shape[2]}.")

    modes = arr[:, :, :num_modes]
    # 幅度归一化 (保留相位)
    a = np.abs(modes)
    a_norm = (a - a.min()) / (a.max() - a.min() + 1e-12)
    modes = a_norm * np.exp(1j * np.angle(modes))
    return modes.astype(np.complex64)          # (H, W, M)


def resize_modes_to_field(modes_hwM: np.ndarray, field_size: int) -> np.ndarray:
    """把 (H_src, W_src, M) 模场重采样到 (field_size, field_size, M)。"""
    H_src, W_src, M = modes_hwM.shape
    if H_src == field_size and W_src == field_size:
        return modes_hwM

    modes_t = torch.from_numpy(modes_hwM).permute(2, 0, 1).unsqueeze(0)   # (1, M, H, W)
    real = F.interpolate(modes_t.real, size=(field_size, field_size),
                         mode="bilinear", align_corners=False)
    imag = F.interpolate(modes_t.imag, size=(field_size, field_size),
                         mode="bilinear", align_corners=False)
    modes_resized = (real + 1j * imag).squeeze(0).permute(1, 2, 0).numpy()
    return modes_resized.astype(np.complex64)


# ============================================================
# Label & dataset
# ============================================================
def compute_circle_centers(H: int, W: int, N: int, layout_radius: int) -> list[tuple[int, int]]:
    """在 HxW 画布上均匀分布 N 个圆心 (于中心圆环上)"""
    cx = W // 2
    cy = H // 2
    R = min(H, W) // 2 - layout_radius - 5   # 圆环半径
    centers = []
    for i in range(N):
        theta = 2 * np.pi * i / N
        x = int(round(cx + R * np.cos(theta)))
        y = int(round(cy + R * np.sin(theta)))
        centers.append((y, x))
    return centers


def make_circle_pattern(size: int, radius: int) -> np.ndarray:
    y, x = np.ogrid[:size, :size]
    cy = cx = size // 2
    return ((y - cy) ** 2 + (x - cx) ** 2 <= radius ** 2).astype(np.float32)


def make_labels(H: int, W: int, N: int, radius: int) -> tuple[np.ndarray, list]:
    """生成 N 张单圆 label 图 (H, W, N) 和 evaluation_regions"""
    centers = compute_circle_centers(H, W, N, radius)
    labels = np.zeros((H, W, N), dtype=np.float32)
    evaluation_regions = []
    for i, (cy, cx) in enumerate(centers):
        pattern = make_circle_pattern(H, radius)
        # 把 (H,H) 的 pattern 中心对齐到 (cy, cx)
        y0 = cy - H // 2
        y1 = y0 + H
        x0 = cx - W // 2
        x1 = x0 + W
        src_y0 = max(0, -y0); src_y1 = H - max(0, y1 - H)
        src_x0 = max(0, -x0); src_x1 = W - max(0, x1 - W)
        dst_y0 = max(0, y0); dst_y1 = min(H, y1)
        dst_x0 = max(0, x0); dst_x1 = min(W, x1)
        labels[dst_y0:dst_y1, dst_x0:dst_x1, i] = pattern[src_y0:src_y1, src_x0:src_x1]

        # evaluation region (bbox around center)
        rx0 = max(0, cx - radius); rx1 = min(W, cx + radius)
        ry0 = max(0, cy - radius); ry1 = min(H, cy + radius)
        evaluation_regions.append((rx0, rx1, ry0, ry1))
    return labels, evaluation_regions


def build_eigenmode_dataset(modes_hwM: np.ndarray,
                             labels_hwM: np.ndarray,
                             field_size: int, layer_size: int
                             ) -> TensorDataset:
    """
    对每个 mode i, 输入 = mode_i (pad 到 layer_size), 标签 = labels_hwM[..., i]
    """
    N = modes_hwM.shape[2]
    inputs = []
    targets = []
    for i in range(N):
        # 输入模场: (field_size, field_size) complex
        mode_i = modes_hwM[:, :, i]
        # pad 到 layer_size
        pad = (layer_size - field_size) // 2
        pad_h = pad
        pad_w = pad
        input_padded = np.zeros((layer_size, layer_size), dtype=np.complex64)
        input_padded[pad_h:pad_h + field_size, pad_w:pad_w + field_size] = mode_i
        inputs.append(input_padded)

        # 标签: labels_hwM 已经是 layer_size 大小的图
        targets.append(labels_hwM[:, :, i])

    inputs_tensor = torch.from_numpy(np.stack(inputs, axis=0))  # (N, layer_size, layer_size) complex64
    inputs_tensor = inputs_tensor.unsqueeze(1)                   # (N, 1, layer_size, layer_size)
    targets_tensor = torch.from_numpy(np.stack(targets, axis=0)).unsqueeze(1)  # (N, 1, H, W)

    return TensorDataset(inputs_tensor, targets_tensor)


# ============================================================
# Mode isolation metric
# ============================================================
def circle_mask(h: int, w: int, r: float, device: torch.device) -> torch.Tensor:
    yy, xx = torch.meshgrid(torch.arange(h, device=device),
                             torch.arange(w, device=device),
                             indexing="ij")
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    return (((yy - cy) ** 2 + (xx - cx) ** 2) <= r ** 2).to(torch.float32)


@torch.no_grad()
def compute_mode_isolation_db(model: D2NNModelWithVariableInputProp,
                               dataset: TensorDataset,
                               evaluation_regions: list,
                               detect_radius: int,
                               z_input_to_first: float,
                               device: torch.device) -> tuple[float, np.ndarray]:
    """
    对每个 mode i: 输入 mode i，测量各 ROI 的能量，计算
        Mode Isolation_i = 10 log10 (E_target / sum_{j != i} E_j)
    平均 → 返回 mean isolation (dB) 和 per-mode isolation (dB) 数组。
    """
    model.eval()
    N = len(dataset)
    per_mode_db = np.zeros(N, dtype=np.float64)

    for i in range(N):
        inputs, _target = dataset[i]
        x = inputs.unsqueeze(0).to(device=device, dtype=torch.complex64)  # (1, 1, H, W)
        # ★ 关键: 用 override 参数传递不同的 z_input_to_first
        I_out = model(x, z_input_to_first_override=z_input_to_first)     # (1, 1, H, W) or (1, H, W)
        if I_out.ndim == 4:
            I_out = I_out[0, 0]
        else:
            I_out = I_out[0]

        # 测量每个 ROI 的能量
        energies = []
        for (x0, x1, y0, y1) in evaluation_regions:
            patch = I_out[y0:y1, x0:x1]
            hh, ww = patch.shape
            cmask = circle_mask(hh, ww, float(detect_radius), device=I_out.device)
            energies.append(float((patch * cmask).sum().item()))
        energies = np.asarray(energies, dtype=np.float64)

        E_t = energies[i]
        E_other = energies.sum() - E_t
        iso_db = 10.0 * np.log10(max(E_t, 1e-12) / max(E_other, 1e-12))
        per_mode_db[i] = iso_db

    return float(np.mean(per_mode_db)), per_mode_db


# ============================================================
# 主流程
# ============================================================
def main():
    global_start = time.time()

    # ---- Load modes ----
    print(f"\n[1/4] Loading modes from: {MAT_FILE}")
    modes = load_modes_from_mat(MAT_FILE, NUM_MODES)
    modes = resize_modes_to_field(modes, FIELD_SIZE)     # (110, 110, 6)

    # ---- Labels ----
    print(f"\n[2/4] Building labels and dataset...")
    labels, evaluation_regions = make_labels(LAYER_SIZE, LAYER_SIZE,
                                              NUM_MODES, FOCUS_RADIUS)
    print(f"  Labels shape: {labels.shape}")
    print(f"  Evaluation regions: {len(evaluation_regions)}")

    # Save label debug image
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(labels.sum(axis=2), cmap="viridis")
    for i, (x0, x1, y0, y1) in enumerate(evaluation_regions):
        cx = (x0 + x1) / 2
        cy = (y0 + y1) / 2
        ax.add_patch(Circle((cx, cy), FOCUS_RADIUS, edgecolor="cyan",
                            facecolor="none", linewidth=1.5))
        ax.text(cx, cy, f"M{i+1}", ha="center", va="center", color="white",
                fontsize=10, weight="bold")
    ax.set_title("Detector ROIs")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "label_layout.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    dataset = build_eigenmode_dataset(modes, labels, FIELD_SIZE, LAYER_SIZE)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))

    # ---- Build model & train (baseline z_input_to_first = 40 μm) ----
    print(f"\n[3/4] Training baseline model (z_input_to_first = {Z_INPUT_TO_FIRST*1e6:.0f} μm)")
    model = D2NNModelWithVariableInputProp(
        num_layers=NUM_LAYERS,
        layer_size=LAYER_SIZE,
        z_layers=Z_LAYERS,
        z_prop=Z_PROP,
        pixel_size=PIXEL_SIZE,
        wavelength=WAVELENGTH,
        device=device,
        padding_ratio=PADDING_RATIO,
        z_input_to_first=Z_INPUT_TO_FIRST,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = ExponentialLR(optimizer, gamma=LR_GAMMA)

    losses = []
    train_start = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        for images, labels_batch in loader:
            images = images.to(device=device, dtype=torch.complex64, non_blocking=True)
            labels_batch = labels_batch.to(device=device, dtype=torch.float32, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)                # (B, 1, H, W) intensity
            if outputs.ndim == 3:
                outputs = outputs.unsqueeze(1)
            loss = criterion(outputs, labels_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()
        avg_loss = epoch_loss / len(loader)
        losses.append(avg_loss)

        if epoch == 1 or epoch % 100 == 0 or epoch == EPOCHS:
            elapsed = time.time() - train_start
            eta = (elapsed / epoch) * (EPOCHS - epoch)
            print(f"  epoch {epoch:>4}/{EPOCHS} | loss = {avg_loss:.6e} | "
                  f"elapsed {elapsed:.0f}s | ETA {eta:.0f}s")

    train_time = time.time() - train_start
    print(f"  ✔ Training done in {train_time:.1f}s ({train_time/60:.1f} min)")

    # Save training curve
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, EPOCHS + 1), losses)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(f"Training Loss (baseline z_input_to_first = {Z_INPUT_TO_FIRST*1e6:.0f} μm)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "training_loss.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Save checkpoint
    ckpt_path = OUTPUT_DIR / "model_baseline.pth"
    torch.save({
        "state_dict": model.state_dict(),
        "meta": {
            "num_modes": NUM_MODES,
            "num_layers": NUM_LAYERS,
            "layer_size": LAYER_SIZE,
            "field_size": FIELD_SIZE,
            "pixel_size": PIXEL_SIZE,
            "wavelength": WAVELENGTH,
            "z_input_to_first": Z_INPUT_TO_FIRST,
            "z_layers": Z_LAYERS,
            "z_prop": Z_PROP,
            "padding_ratio": PADDING_RATIO,
            "focus_radius": FOCUS_RADIUS,
        },
    }, ckpt_path)
    print(f"  ✔ Checkpoint saved -> {ckpt_path}")

    # ---- Scan z_input_to_first ----
    print(f"\n[4/4] Scanning z_input_to_first over {len(SCAN_OFFSETS_UM)} positions")
    print(f"  Baseline: {Z_INPUT_TO_FIRST*1e6:.0f} μm")
    print(f"  Offsets:  {SCAN_OFFSETS_UM.tolist()} μm")

    detect_radius = FOCUS_RADIUS
    scan_positions_um = SCAN_OFFSETS_UM + (Z_INPUT_TO_FIRST * 1e6)
    scan_results = []      # list of (offset_um, position_um, mean_iso_db, per_mode_db)

    for offset_um, position_um in zip(SCAN_OFFSETS_UM, scan_positions_um):
        z_pos_m = position_um * 1e-6
        mean_iso_db, per_mode_db = compute_mode_isolation_db(
            model,
            dataset,
            evaluation_regions,
            detect_radius,
            z_input_to_first=z_pos_m,
            device=device,
        )
        scan_results.append((float(offset_um), float(position_um), mean_iso_db, per_mode_db))
        star = " ★" if abs(offset_um) < 1e-6 else ""
        print(f"  offset = {offset_um:+6.1f} μm  (z_pos = {position_um:5.1f} μm) | "
              f"mean iso = {mean_iso_db:6.2f} dB{star}")

    # ---- Save & plot ----
    offsets_arr = np.asarray([r[0] for r in scan_results], dtype=np.float64)
    positions_arr = np.asarray([r[1] for r in scan_results], dtype=np.float64)
    mean_iso_arr = np.asarray([r[2] for r in scan_results], dtype=np.float64)
    per_mode_iso_arr = np.stack([r[3] for r in scan_results], axis=0)  # (N_scan, N_modes)

    # 1) Mean isolation curve
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(offsets_arr, mean_iso_arr, marker="o", linewidth=2, markersize=8, color="tab:blue")
    ax.axvline(0, color="red", linestyle="--", linewidth=1, alpha=0.7,
               label=f"Baseline ({Z_INPUT_TO_FIRST*1e6:.0f} μm)")
    baseline_iso = mean_iso_arr[np.argmin(np.abs(offsets_arr))]
    ax.axhline(baseline_iso, color="gray", linestyle=":", linewidth=1, alpha=0.5)
    for x, y in zip(offsets_arr, mean_iso_arr):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9)
    ax.set_xlabel("Input Position Offset from Baseline (μm)", fontsize=12)
    ax.set_ylabel("Mean Mode Isolation (dB)", fontsize=12)
    ax.set_title(f"Mode Isolation vs. Input Position Shift\n"
                 f"({NUM_MODES} modes, {NUM_LAYERS} layers, baseline z_input = {Z_INPUT_TO_FIRST*1e6:.0f} μm)",
                 fontsize=12)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(fontsize=10)
    ax.set_xticks(offsets_arr)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mode_isolation_vs_input_shift.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\n✔ Mean isolation plot -> {OUTPUT_DIR / 'mode_isolation_vs_input_shift.png'}")

    # 2) Per-mode curves
    fig, ax = plt.subplots(figsize=(9, 5.5))
    colors = plt.cm.tab10.colors
    for m in range(NUM_MODES):
        ax.plot(offsets_arr, per_mode_iso_arr[:, m],
                marker="o", markersize=6, linewidth=1.5,
                color=colors[m % 10], label=f"Mode {m+1}")
    ax.plot(offsets_arr, mean_iso_arr, marker="D", markersize=8,
            linewidth=2.5, color="black", label="Mean", zorder=5)
    ax.axvline(0, color="red", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xlabel("Input Position Offset from Baseline (μm)", fontsize=12)
    ax.set_ylabel("Mode Isolation (dB)", fontsize=12)
    ax.set_title(f"Per-Mode Isolation vs. Input Position Shift", fontsize=12)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.legend(fontsize=9, ncol=2, loc="best")
    ax.set_xticks(offsets_arr)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "mode_isolation_vs_input_shift_per_mode.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3) Save as .mat and .csv
    savemat(
        str(OUTPUT_DIR / "scan_results.mat"),
        {
            "offset_um": offsets_arr,
            "position_um": positions_arr,
            "mean_isolation_db": mean_iso_arr,
            "per_mode_isolation_db": per_mode_iso_arr,
            "baseline_z_input_um": np.array([Z_INPUT_TO_FIRST * 1e6]),
            "num_modes": np.array([NUM_MODES], dtype=np.int32),
            "num_layers": np.array([NUM_LAYERS], dtype=np.int32),
        },
    )

    # CSV
    with open(OUTPUT_DIR / "scan_results.csv", "w") as f:
        f.write("offset_um,position_um,mean_isolation_db," +
                ",".join(f"mode{m+1}_iso_db" for m in range(NUM_MODES)) + "\n")
        for offset_um, position_um, mean_iso, per_mode in scan_results:
            per_mode_str = ",".join(f"{v:.4f}" for v in per_mode)
            f.write(f"{offset_um:.1f},{position_um:.1f},{mean_iso:.4f},{per_mode_str}\n")
    print(f"✔ Results saved -> {OUTPUT_DIR / 'scan_results.csv'}")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Baseline (offset = 0):     {mean_iso_arr[np.argmin(np.abs(offsets_arr))]:.2f} dB")
    print(f"Best position: offset = {offsets_arr[np.argmax(mean_iso_arr)]:+.1f} μm "
          f"→ {mean_iso_arr.max():.2f} dB")
    print(f"Worst position: offset = {offsets_arr[np.argmin(mean_iso_arr)]:+.1f} μm "
          f"→ {mean_iso_arr.min():.2f} dB")
    print(f"Drop from baseline (min): {mean_iso_arr.min() - baseline_iso:+.2f} dB")
    print(f"Total time: {(time.time() - global_start) / 60:.1f} min")
    print("=" * 70)


if __name__ == "__main__":
    main()
