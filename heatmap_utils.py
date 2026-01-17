import torch
import numpy as np
import cv2


def visualize_attention(model, processor, image, text_query, device):
    """
    带阈值过滤的高级热力图生成函数
    """
    try:
        # 1. 预处理
        inputs = processor(
            text=[text_query],
            images=image,
            return_tensors="pt",
            padding="max_length",
            max_length=77,
            truncation=True
        )
        pixel_values = inputs['pixel_values'].to(device)
        input_ids = inputs['input_ids'].to(device)
        attention_mask = inputs['attention_mask'].to(device)

        # 2. 获取注意力 (依赖 model_advanced.py 的 Eager 模式)
        model.eval()
        with torch.no_grad():
            outputs = model.clip(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
                return_dict=True
            )

            # 3. 提取 Vision Attention
            if hasattr(outputs, "vision_model_output"):
                attentions = outputs.vision_model_output.attentions
            else:
                attentions = outputs.attentions

            if attentions is None:
                print("❌ 警告：Attentions 为空")
                return None, None

            last_layer_att = attentions[-1]

            # 4. 绘图逻辑
        # [0] batch, [:, 0, 1:] mean heads, CLS -> Patches
        att_map = last_layer_att[0, :, 0, 1:].mean(dim=0)

        # 自适应形状
        patch_num = att_map.shape[0]
        grid_size = int(np.sqrt(patch_num))
        att_map = att_map.reshape(grid_size, grid_size)

        # 转 numpy
        att_map = att_map.cpu().numpy()

        # --- 归一化到 0-1 ---
        att_map = (att_map - att_map.min()) / (att_map.max() - att_map.min())

        # ============================================================
        # 【关键功能】阈值过滤：去掉定位用的背景噪音
        # ============================================================
        threshold = 0.60  # 💡 调节这里！(0.5保留更多细节, 0.7只留最核心病灶)

        # 低于阈值的全部变黑 (0)
        att_map[att_map < threshold] = 0

        # (可选) 让剩下的部分对比度更强
        mask = att_map > 0
        if mask.any():
            att_map[mask] = (att_map[mask] - att_map[mask].min()) / (att_map[mask].max() - att_map[mask].min())
        # ============================================================

        # 5. 生成最终图像
        att_map = cv2.resize(att_map, (224, 224))

        # 应用热力图颜色 (JET)
        heatmap = cv2.applyColorMap(np.uint8(255 * att_map), cv2.COLORMAP_JET)

        # 把背景(黑色部分)变成透明/黑色，不遮挡原图
        # 如果是纯黑(0,0,0)，保持原样；否则就是彩色
        heatmap[np.where(att_map <= 0.05)] = 0

        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

        original_img = np.array(image.resize((224, 224)))

        # 叠加：原图权重 0.7，热力图权重 0.6
        overlay = cv2.addWeighted(original_img, 0.7, heatmap, 0.6, 0)

        return overlay, heatmap

    except Exception as e:
        print(f"❌ 热力图生成出错: {e}")
        import traceback
        traceback.print_exc()
        return None, None