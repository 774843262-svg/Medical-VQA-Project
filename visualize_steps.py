import torch
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
from transformers import CLIPProcessor

# === 配置 ===
# 【重要】请修改这里为你准备好的图片文件名
IMAGE_PATH = "test.jpg"
MODEL_NAME = "flaviagiammarino/pubmed-clip-vit-base-patch32"

# === 1. 加载资源 ===
print(f"正在处理图片: {IMAGE_PATH}...")
try:
    original_image = Image.open(IMAGE_PATH).convert('RGB')
except FileNotFoundError:
    print(f"❌ 错误：找不到 {IMAGE_PATH}！请确认图片文件在当前目录下。")
    exit()

processor = CLIPProcessor.from_pretrained(MODEL_NAME)

# === 2. 生成各阶段图像 ===

# --- 阶段 A: 原始图像 (Original) ---
# (已有 original_image)

# --- 阶段 B: 归一化后的图像 (Normalized) ---
# 这一步模拟模型真正“看到”的数学数据
inputs = processor(images=original_image, return_tensors="pt")
# 取出像素张量 [1, 3, 224, 224] -> [3, 224, 224]
pixel_values = inputs['pixel_values'].squeeze(0)
# 转换维度以供绘图 [224, 224, 3]
normalized_np = pixel_values.permute(1, 2, 0).detach().numpy()
# 【关键】因为归一化后数值在 -2 到 2 之间，为了人眼能看清，我们把它重新缩放到 0-1 之间显示
normalized_vis = (normalized_np - normalized_np.min()) / (normalized_np.max() - normalized_np.min())

# --- 阶段 C: Patch 切片示意图 (Patches) ---
# ViT 将 224x224 的图切成 32x32 的块，也就是 7x7 的网格
# 我们手动在图上画出这个网格来示意
resized_image = original_image.resize((224, 224))
patched_np = np.array(resized_image)
patch_size = 32
grid_color = [255, 255, 0] # 使用黄色画线，比较显眼

# 画横线和竖线
for i in range(patch_size, 224, patch_size):
    # 画一条 2个像素宽的线
    patched_np[i-1:i+1, :, :] = grid_color # 横线
    patched_np[:, i-1:i+1, :] = grid_color # 竖线

patched_vis = Image.fromarray(patched_np)

# === 3. 绘制组合图 ===
print("正在生成流程图...")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('PubMedCLIP Visual Processing Pipeline', fontsize=20, fontweight='bold')

# 子图 1：原始输入
axes[0].imshow(original_image)
axes[0].set_title("Step 1: Original Input (Raw Data)", fontsize=14)
axes[0].axis('off')

# 子图 2：归一化输入
axes[1].imshow(normalized_vis)
axes[1].set_title("Step 2: Normalization (Model View)\n*Resized to 224x224 & Normalized*", fontsize=14)
axes[1].axis('off')

# 子图 3：Patch 切片
axes[2].imshow(patched_vis)
axes[2].set_title("Step 3: Patch Embedding (Grid)\n*Split into 32x32 patches*", fontsize=14)
axes[2].axis('off')

plt.tight_layout()
# 保存高清大图
save_path = "model_processing_steps.png"
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"✅ 流程图已保存为: {save_path}")
plt.show()