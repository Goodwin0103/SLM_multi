import os
import numpy as np
import matplotlib.pyplot as plt


def draw_full_grid(
    H=256, W=256,
    num_modes=6,
    num_wavelengths=2,
    radius=18,                 # ★ 所有 label 统一大小
    margin_ratio=0.18,
    save_path="Figures/method_full_grid_roi_layout.png",
):
    # ----- 列中心 = 波长（水平），左右翻转以与实现一致 -----
    margin_x = max(int(W * margin_ratio), radius + 5)
    margin_y = max(int(H * margin_ratio), radius + 5)
    xs = (np.linspace(margin_x, W - 1 - margin_x, num_wavelengths)
          if num_wavelengths > 1 else np.array([W / 2.0]))
    xs = xs[::-1]
    # ----- 行中心 = mode（垂直） -----
    ys = (np.linspace(margin_y, H - 1 - margin_y, num_modes)
          if num_modes > 1 else np.array([H / 2.0]))

    # ----- 合成所有圆斑到探测器平面 -----
    yy, xx = np.ogrid[:H, :W]
    composite = np.zeros((H, W), dtype=np.float32)
    for m in range(num_modes):
        for wl in range(num_wavelengths):
            cy, cx = int(round(ys[m])), int(round(xs[wl]))
            mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2
            composite = np.maximum(composite, mask.astype(np.float32))

    # ----- 绘制 -----
    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    ax.imshow(composite, cmap='gray', origin='upper')
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # ★ 自动创建父目录，避免 FileNotFoundError
    out_dir = os.path.dirname(save_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fig.savefig(save_path, dpi=200, bbox_inches='tight', pad_inches=0.02)
    plt.show()
    print(f"✔ saved -> {save_path}")


draw_full_grid()
