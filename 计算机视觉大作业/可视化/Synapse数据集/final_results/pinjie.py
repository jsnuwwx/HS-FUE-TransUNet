from PIL import Image
import os


def merge_images_vertically(image_paths, output_path):
    # 1. 过滤掉不存在的路径
    valid_images = [x for x in image_paths if os.path.exists(x)]
    if not valid_images:
        print("未找到图片文件，请检查路径！")
        print("当前搜索的路径列表为：", image_paths)
        return

    images = [Image.open(x) for x in valid_images]
    target_width = images[0].width
    resized_images = []

    for img in images:
        aspect_ratio = img.height / img.width
        new_height = int(target_width * aspect_ratio)
        resized_images.append(img.resize((target_width, new_height), Image.Resampling.LANCZOS))

    total_height = sum(img.height for img in resized_images)
    combined_img = Image.new('RGB', (target_width, total_height), (255, 255, 255))

    current_y = 0
    for img in resized_images:
        combined_img.paste(img, (0, current_y))
        current_y += img.height

    combined_img.save(output_path, dpi=(300, 300))
    print(f"--- 成功合并！---")
    print(f"最终对比图保存在: {output_path}")


# --- 自动识别路径 ---
current_dir = os.path.dirname(os.path.abspath(__file__))

# 检查当前目录是否就是 final_results
if os.path.basename(current_dir) == "final_results":
    image_folder = current_dir
else:
    image_folder = os.path.join(current_dir, "final_results")

# 定义要拼接的文件名 (确保文件名与文件夹中的完全一致)
files_to_merge = [
    os.path.join(image_folder, "case0003_best_comparison.png"),
    os.path.join(image_folder, "case0036_best_comparison.png"),
    os.path.join(image_folder, "case0025_best_comparison.png")
]

merge_images_vertically(files_to_merge, os.path.join(image_folder, "Figure_Results_Combined.png"))