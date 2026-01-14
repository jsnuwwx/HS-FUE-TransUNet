import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. 颜色配置 (ACDC 心脏标准)
# ==========================================
# 0: 背景 (黑), 1: 右心室 (红), 2: 心肌 (绿), 3: 左心室 (蓝)
ACDC_COLORS = [
    [0, 0, 0],       # Background
    [255, 0, 0],     # RV (Right Ventricle)
    [0, 255, 0],     # MYO (Myocardium)
    [0, 0, 255]      # LV (Left Ventricle)
]

def colorize_acdc(mask):
    h, w = mask.shape
    img_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for i, color in enumerate(ACDC_COLORS):
        img_rgb[mask == i] = color
    return img_rgb

def load_slice(path, slice_idx):
    data = nib.load(path).get_fdata()
    # ACDC 通常取中间切片效果最好
    s = data[:, :, slice_idx]
    return np.rot90(s) # 旋转以适配解剖视角

# ==========================================
# 2. 路径设置 (请确保文件夹内有对应文件)
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
base_path = os.path.join(current_dir, "predict")
improved_path = os.path.join(current_dir, "predict改进")
save_path = os.path.join(current_dir, "acdc_results")
os.makedirs(save_path, exist_ok=True)

# 挑选推荐的病例 (根据日志数据)
# Patient009 的改进最为惊人 (HD95: 21.02 -> 1.14)
test_cases = [
    {"id": "patient009_frame01", "slice": 5},
    {"id": "patient006_frame01", "slice": 4},
    {"id": "patient001_frame01", "slice": 6}
]

for case in test_cases:
    cid, s_idx = case["id"], case["slice"]
    print(f"正在处理 ACDC 病例: {cid}...")
    try:
        # 读取数据
        img_s = load_slice(os.path.join(base_path, f"{cid}_img.nii.gz"), s_idx)
        gt_s = load_slice(os.path.join(base_path, f"{cid}_gt.nii.gz"), s_idx).astype(int)
        pred_b = load_slice(os.path.join(base_path, f"{cid}_pred.nii.gz"), s_idx).astype(int)
        pred_i = load_slice(os.path.join(improved_path, f"{cid}_pred.nii.gz"), s_idx).astype(int)

        # 绘图拼接
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        axes[0].imshow(img_s, cmap='gray'); axes[0].set_title("MRI Image")
        axes[1].imshow(colorize_acdc(pred_b)); axes[1].set_title("TransUNet (Baseline)")
        axes[2].imshow(colorize_acdc(pred_i)); axes[2].set_title("HS-FUE (Ours)")
        axes[3].imshow(colorize_acdc(gt_s)); axes[3].set_title("Ground Truth")

        for ax in axes: ax.axis('off')
        plt.savefig(os.path.join(save_path, f"{cid}_comp.png"), dpi=300, bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"处理 {cid} 失败: {e}")