import torch
import torch.nn as nn
from transformers import CLIPModel


class VQAPubMedCLIP(nn.Module):
    def __init__(self, num_classes, hidden_size=1024, dropout_rate=0.5):
        super(VQAPubMedCLIP, self).__init__()

        print(">>> [Model] Loading PubMedCLIP pre-trained weights (Eager Mode)...")
        model_name = "flaviagiammarino/pubmed-clip-vit-base-patch32"

        # 1. 强制使用 Eager 模式，确保热力图功能正常
        # 这一步至关重要，千万不要删
        self.clip = CLIPModel.from_pretrained(model_name, attn_implementation="eager")

        # 冻结参数
        for param in self.clip.parameters():
            param.requires_grad = False

        # 2. 根据之前的报错信息修正的分类器结构
        # Input: 512 (CLIP投影后的维度) -> Hidden: 1024 -> Output: num_classes
        self.classifier = nn.Sequential(
            nn.Linear(512, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, num_classes)
        )

    def forward(self, pixel_values, input_ids, attention_mask):
        # 1. 获取投影后的特征 (Projected Features)
        # CLIP 会自动把 ViT 的 768 维和 Text 的 512 维都投影成 512 维
        image_features = self.clip.get_image_features(pixel_values=pixel_values)
        text_features = self.clip.get_text_features(input_ids=input_ids, attention_mask=attention_mask)

        # 2. 融合策略：元素级乘法
        # 结果维度依然是 512
        combined_features = image_features * text_features

        # 3. 分类
        logits = self.classifier(combined_features)

        return logits