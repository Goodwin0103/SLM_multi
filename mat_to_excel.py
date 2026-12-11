"""
将 D2NN phase_masks_*.mat 转为 Excel — 每层一个 .xlsx,纯 N×N 数据
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat


# ============================================================
# ★ 只需改这里
# ============================================================
CONFIG = {
    "SRC": "results/6modes/2wl_1530.0nm_sp38.0nm_base0_ls100_out_100_zp120um_z40um_zfirst40umpr0.5_c5_mr0.2020260908_101501_mg",
    "OUT_DIR": None,             # None = 与 .mat 同目录,建 <matname>_layers/ 子文件夹
    "RECURSIVE": True,
    "PATTERN": "phase_masks*.mat",
    "UNIT": "rad",               # "rad" | "deg" | "turn"
    "WRAP": False,               # 是否包裹到 [-π, π]
    "MAX_LAYERS": None,
    "VERBOSE": True,
}


def _find_mask_var(data):
    for key in ["phase_masks", "phase_mask", "phases", "phase",
                "amplitude_masks", "masks", "mask"]:
        if key in data:
            return key, np.asarray(data[key])
    for key, val in data.items():
        if key.startswith("__"):
            continue
        arr = np.asarray(val)
        if arr.ndim >= 2 and arr.size > 100:
            print(f"  ⚠ 未找到标准 mask 变量名,使用 '{key}'")
            return key, arr
    raise ValueError("找不到 mask 变量")


def convert_mask_to_excel_per_layer(
    mat_path: Path,
    out_dir: Path = None,
    unit: str = "rad",
    wrap: bool = False,
    max_layers: int = None,
    verbose: bool = True,
):
    mat_path = Path(mat_path)
    if not mat_path.exists():
        raise FileNotFoundError(f"文件不存在: {mat_path}")

    if out_dir is None:
        out_dir = mat_path.parent / f"{mat_path.stem}_layers"
    else:
        out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"\n{'='*70}")
        print(f"读取: {mat_path}")

    data = loadmat(str(mat_path), squeeze_me=False)
    var_name, mask = _find_mask_var(data)

    mask = np.squeeze(mask)
    if mask.ndim == 2:
        mask = mask[None, ...]
    elif mask.ndim == 4:
        if mask.shape[0] == 1:
            mask = mask[0]
        elif mask.shape[1] == 1:
            mask = mask[:, 0]
    if mask.ndim != 3:
        raise ValueError(f"预期 3D 数组 (K, H, W), 得到 shape={mask.shape}")

    K, H, W = mask.shape

    if verbose:
        print(f"  变量  : {var_name}")
        print(f"  形状  : {K} layers × {H} × {W}")
        print(f"  数值  : min={mask.min():.4f}, max={mask.max():.4f}, mean={mask.mean():.4f}")

    # 单位转换
    if wrap:
        mask = np.angle(np.exp(1j * mask))
    if unit == "deg":
        mask_out = np.rad2deg(mask)
    elif unit == "turn":
        mask_out = mask / (2 * np.pi)
    else:
        mask_out = mask

    if verbose:
        print(f"  单位  : {unit}")
        if wrap:
            print(f"  包裹  : [-π, π]")

    if max_layers is not None and K > max_layers:
        print(f"  ⚠ 层数 {K} > max_layers={max_layers}, 只导出前 {max_layers} 层")
        K = max_layers

    outputs = []
    for k in range(K):
        out_path = out_dir / f"{mat_path.stem}_L{k}.xlsx"
        df = pd.DataFrame(mask_out[k])
        # ★ 关键: index=False, header=False → 纯 H×W 数据,无额外行列
        df.to_excel(out_path, sheet_name=f"L{k}",
                    index=False, header=False)
        outputs.append(out_path)
        if verbose:
            print(f"  ✔ L{k}: {H}×{W} → {out_path.name}")

    if verbose:
        print(f"✅ 完成 {K} 个文件 → {out_dir}")
    return outputs


def batch_convert(src, out_dir=None, recursive=False,
                  pattern="phase_masks*.mat", **kwargs):
    src = Path(src)
    if src.is_file():
        return convert_mask_to_excel_per_layer(src, out_dir, **kwargs)
    if not src.is_dir():
        raise FileNotFoundError(f"路径不存在: {src}")

    glob_pat = f"**/{pattern}" if recursive else pattern
    mat_files = sorted(src.glob(glob_pat))
    if not mat_files:
        print(f"⚠ 没找到匹配 '{pattern}' 的文件: {src}")
        return []

    print(f"找到 {len(mat_files)} 个 mask 文件")
    all_outputs, failed = [], []
    for i, mp in enumerate(mat_files, 1):
        try:
            if out_dir is None:
                target = None
            else:
                rel = mp.relative_to(src)
                target = Path(out_dir) / rel.with_suffix("") / f"{mp.stem}_layers"
            print(f"\n[{i}/{len(mat_files)}]")
            outs = convert_mask_to_excel_per_layer(mp, target, **kwargs)
            all_outputs += outs
        except Exception as e:
            print(f"  ❌ 失败: {mp} — {e}")
            failed.append(mp)

    print(f"\n{'='*70}")
    print(f"完成: 成功 {len(all_outputs)} 个 xlsx / 失败 {len(failed)} 个 mat")
    return all_outputs


if __name__ == "__main__":
    src = Path(CONFIG["SRC"])
    out_dir = Path(CONFIG["OUT_DIR"]) if CONFIG["OUT_DIR"] else None

    kwargs = dict(
        unit=CONFIG["UNIT"],
        wrap=CONFIG["WRAP"],
        max_layers=CONFIG["MAX_LAYERS"],
        verbose=CONFIG["VERBOSE"],
    )

    print(f"{'='*70}")
    print(f"D2NN Mask → Excel Converter (每层一个文件,纯 N×N 数据)")
    print(f"{'='*70}")
    print(f"输入 : {src}")
    print(f"输出 : {out_dir if out_dir else '(与 .mat 同目录)'}")
    print(f"递归 : {CONFIG['RECURSIVE']}")
    print(f"单位 : {CONFIG['UNIT']}")
    print(f"{'='*70}")

    if src.is_file():
        convert_mask_to_excel_per_layer(src, out_dir, **kwargs)
    else:
        batch_convert(src, out_dir,
                      recursive=CONFIG["RECURSIVE"],
                      pattern=CONFIG["PATTERN"],
                      **kwargs)
    print("\n✅ Done.")
