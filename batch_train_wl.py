import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# ---------- 全局样式（严格匹配 Loss / SNR 图） ----------
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 12,
    "axes.labelsize": 14,
    "axes.labelweight": "bold",
    "axes.linewidth": 1.0,
    "axes.edgecolor": "black",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,
    "mathtext.fontset": "dejavusans",   # 数学下标与正文字体一致
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

BLUE = "#1f77b4"
GRID = "#d9d9d9"

# ---------- 数据（顺序与原 Z1..Z19 对应，改名为 w0..w18） ----------
# 原 Z_k  ->  新 w_{k-1}
coeffs_rad = np.array([
    +0.50104,  # w0   (原 Z1  tip)
    +0.00814,  # w1   (原 Z2  tilt)
    -0.64076,  # w2   (原 Z3  defocus)
    +0.06609,  # w3   (原 Z4  astig 0°)
    -0.15187,  # w4   (原 Z5  astig 45°)
    -0.84374,  # w5   (原 Z6  coma x)
    +0.16972,  # w6   (原 Z7  coma y)
    +0.66087,  # w7   (原 Z8  spherical)
    -0.35844,  # w8   (原 Z9  trefoil x)
    +0.33299,  # w9   (原 Z10 trefoil y)
    +0.20739,  # w10  (原 Z11 2nd astig 0°)
    +0.20424,  # w11  (原 Z12 2nd astig 45°)
    -0.31440,  # w12  (原 Z13 quatrefoil x)
    +0.03860,  # w13  (原 Z14 quatrefoil y)
    -0.08389,  # w14  (原 Z15 2nd coma x)
    -0.23488,  # w15  (原 Z16 2nd coma y)
    +1.13126,  # w16  (原 Z17 3rd coma x)
    +0.15619,  # w17  (原 Z18 3rd coma y)
    -0.62990,  # w18  (原 Z19 2nd spherical)
])

# x 轴标签：w_0, w_1, ..., w_18  （使用 LaTeX 数学模式渲染下标）
labels = [rf"$w_{{{i}}}$" for i in range(len(coeffs_rad))]

# ---------- 画图 ----------
fig, ax = plt.subplots(figsize=(4.6, 3.0))   # 与 Loss / SNR 尺寸一致

x = np.arange(len(labels))

# 水平网格（先画）
ax.yaxis.grid(True, linestyle="-", linewidth=0.6, color=GRID, zorder=0)
ax.set_axisbelow(True)

# 柱状图（与曲线同色的实心蓝）
ax.bar(x, coeffs_rad,
       color=BLUE, edgecolor=BLUE, linewidth=0.8,
       width=0.72, zorder=3)

# 零线
ax.axhline(0, color="black", linewidth=0.9, zorder=2)

# 轴标签
ax.set_ylabel("Coefficient (rad)")
ax.set_xlabel("Zernike mode")

# x 轴刻度
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=0)
ax.set_xlim(-0.7, len(x) - 0.3)

# y 轴对称留白
ymax = np.max(np.abs(coeffs_rad)) * 1.15
ax.set_ylim(-ymax, ymax)

plt.tight_layout()

# ---------- 保存矢量图 ----------
plt.savefig("zernike_bar.pdf", bbox_inches="tight")
plt.savefig("zernike_bar.svg", bbox_inches="tight")
plt.show()
