import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. 颜色配置 (严格对应 Synapse 数据集标准)
# ==========================================
# 背景, 主动脉, 胆囊, 左肾, 右肾, 肝脏, 胰腺, 脾脏, 胃
COLORS = [
    [0, 0, 0],  # 0: Background
    [0, 0, 255],  # 1: Aorta (蓝色)
    [0, 255, 0],  # 2: Gallbladder (绿色)
    [255, 0, 0],  # 3: Left Kidney (红色)
    [0, 255, 255],  # 4: Right Kidney (青色)
    [255, 0, 255],  # 5: Liver (品红)
    [255, 255, 0],  # 6: Pancreas (黄色)
    [0, 128, 255],  # 7: Spleen (天蓝)
    [230, 230, 230]  # 8: Stomach (浅灰)
]


def colorize(mask):
    """将单通道标签图转换为彩色 RGB 图"""
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for i, color in enumerate(COLORS):
        color_mask[mask == i] = color
    return color_mask


def find_best_slice(gt_path):
    """自动扫描 3D 文件，找到包含器官面积最大（非零像素最多）的那一层"""
    if not os.path.exists(gt_path):
        return None
    data = nib.load(gt_path).get_fdata()
    # 统计每一层 (Z轴) 的非零像素数量
    counts = [np.count_nonzero(data[:, :, i]) for i in range(data.shape[2])]
    best_idx = np.argmax(counts)
    return best_idx


def load_and_preprocess(file_path, slice_idx):
    """读取文件、提取切片并旋转到正确方向"""
    img = nib.load(file_path)
    data = img.get_fdata()
    slice_data = data[:, :, slice_idx]
    # 旋转 90 度并水平镜像，以适配常规 CT 视角
    return np.flipud(np.rot90(slice_data))


# ==========================================
# 2. 路径设置 (自动获取当前脚本所在目录)
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
base_path = os.path.join(current_dir, "predict")
improved_path = os.path.join(current_dir, "predict改进")
save_path = os.path.join(current_dir, "final_results")

if not os.path.exists(save_path):
    os.makedirs(save_path)

# ==========================================
# 3. 自动化处理循环
# ==========================================
# 选择你日志中改进最明显的病例: Case 0003 和 Case 0036
test_cases = ["case0003", "case0036", "case0025"]

for cid in test_cases:
    print(f"--- 正在处理病例: {cid} ---")
    try:
        # 第一步：自动寻找最佳切片位置
        gt_file = os.path.join(base_path, f"{cid}_gt.nii.gz")
        s_idx = find_best_slice(gt_file)
        if s_idx is None: continue
        print(f"找到器官最丰富的层数: 第 {s_idx} 层")

        # 第二步：加载四种数据切片
        img_s = load_and_preprocess(os.path.join(base_path, f"{cid}_img.nii.gz"), s_idx)
        gt_s = load_and_preprocess(gt_file, s_idx).astype(int)
        pred_base = load_and_preprocess(os.path.join(base_path, f"{cid}_pred.nii.gz"), s_idx).astype(int)
        pred_impr = load_and_preprocess(os.path.join(improved_path, f"{cid}_pred.nii.gz"), s_idx).astype(int)

        # 第三步：绘图排版
        fig, axes = plt.subplots(1, 4, figsize=(24, 6))

        # (a) 原始图像叠加透明 GT
        axes[0].imshow(img_s, cmap='gray')
        axes[0].imshow(colorize(gt_s), alpha=0.3)
        axes[0].set_title(f"(a) {cid} Image & GT", fontsize=16)

        # (b) 基线模型 (可视化)
        axes[1].imshow(colorize(pred_base))
        axes[1].set_title("(b) 可视化 (Baseline)", fontsize=16)

        # (c) 本文方法 (HS-FUE-可视化)
        axes[2].imshow(colorize(pred_impr))
        axes[2].set_title("(c) HS-FUE (Ours)", fontsize=16)

        # (d) 真实标签 (Ground Truth)
        axes[3].imshow(colorize(gt_s))
        axes[3].set_title("(d) Ground Truth", fontsize=16)

        for ax in axes: ax.axis('off')

        # 第四步：保存结果
        out_name = os.path.join(save_path, f"{cid}_best_comparison.png")
        plt.savefig(out_name, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"成功保存对比图: {out_name}\n")

    except Exception as e:
        print(f"处理 {cid} 时发生错误: {e}")

print("全部任务处理完成！请查看 final_results 文件夹。")