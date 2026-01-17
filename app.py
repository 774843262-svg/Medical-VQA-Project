import streamlit as st
import torch
from PIL import Image
from transformers import CLIPProcessor
from datasets import load_dataset
import pandas as pd
import os

# 引入你的模型结构
from model_advanced import VQAPubMedCLIP
# 引入热力图工具 (确保你已经更新了 heatmap_utils.py)
from heatmap_utils import visualize_attention

# --- Page Config ---
st.set_page_config(page_title="Med-VQA XAI System", page_icon="🏥", layout="wide")

# --- Configuration ---
# 1. 尝试在根目录找模型
MODEL_PATH = "saved_models/best_model_pubmedclip.pth"
# 2. 如果找不到，去 .venv 里找 (备用方案)
if not os.path.exists(MODEL_PATH):
    ALTERNATIVE_PATH = ".venv/saved_models/best_model_pubmedclip.pth"
    if os.path.exists(ALTERNATIVE_PATH):
        MODEL_PATH = ALTERNATIVE_PATH

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOP_K_ANSWERS = 432


# --- Helper: Load Resources ---
@st.cache_resource
def load_resources():
    # 1. Reconstruct Answer Dictionary
    try:
        dataset = load_dataset("flaviagiammarino/vqa-rad", split="train")
        all_answers = [str(ans).lower() for ans in dataset['answer']]
        answer_counts = pd.Series(all_answers).value_counts()
        top_answers = answer_counts.head(TOP_K_ANSWERS).index.tolist()

        idx_to_answer = {i: ans for i, ans in enumerate(top_answers)}
        idx_to_answer[len(idx_to_answer)] = "UNKNOWN"
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return None, None, None

    # 2. Load Processor
    try:
        processor = CLIPProcessor.from_pretrained("flaviagiammarino/pubmed-clip-vit-base-patch32")
    except Exception as e:
        st.error(f"Error loading CLIP processor: {e}")
        return None, None, None

    # 3. Load Model
    num_classes = len(idx_to_answer)
    model = VQAPubMedCLIP(num_classes=num_classes)

    if os.path.exists(MODEL_PATH):
        try:
            model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
            model.to(DEVICE)
            model.eval()
        except Exception as e:
            st.error(f"Error loading weights: {e}")
            return None, None, None
    else:
        return None, None, None  # Signal missing model

    return model, processor, idx_to_answer


# --- Main Interface ---
st.title("🏥 Medical VQA System (XAI)")
st.markdown("### PubMedCLIP-based Diagnosis with Attention Visualization")
st.markdown("---")

# Load resources
with st.spinner("Initializing system resources..."):
    model, processor, idx_to_answer = load_resources()

# --- Debug Mode (If model is missing) ---
if model is None:
    st.error("❌ Critical Error: Model file not found!")
    st.warning(f"I tried looking at: `{MODEL_PATH}` but it's not there.")
    st.info("💡 Tip: Please check if 'saved_models' folder exists.")
    st.stop()

# --- Success Interface ---
st.success(f"✅ System Ready | Model Loaded from: `{MODEL_PATH}` | Device: {DEVICE}")

col1, col2 = st.columns([1, 1])

with col1:
    st.header("1. Upload Image")
    uploaded_file = st.file_uploader("Upload an X-ray/MRI (JPG, PNG)...", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption='Uploaded Medical Image', use_container_width=True)

with col2:
    st.header("2. Clinical Question")
    question = st.text_input("Enter question in English:", "Is there any abnormality?")

    st.markdown("**Sample Questions:**")
    st.code("Is the lung normal?")
    st.code("What organ is shown?")

    # 热力图开关
    show_heatmap = st.checkbox("Show AI Attention Map (Heatmap)", value=True)

    if st.button("Analyze Image"):
        if uploaded_file is None:
            st.warning("⚠️ Please upload an image first.")
        else:
            with st.spinner('AI is diagnosing...'):
                # Prediction Logic
                inputs = processor(
                    text=[question],
                    images=image,
                    return_tensors="pt",
                    padding="max_length",
                    max_length=77,
                    truncation=True
                )

                pixel_values = inputs['pixel_values'].to(DEVICE)
                input_ids = inputs['input_ids'].to(DEVICE)
                attention_mask = inputs['attention_mask'].to(DEVICE)

                with torch.no_grad():
                    outputs = model(pixel_values, input_ids, attention_mask)
                    _, predicted_id = torch.max(outputs, 1)
                    predicted_idx = predicted_id.item()

                final_answer = idx_to_answer.get(predicted_idx, "Unknown")

                # Result Display
                st.markdown("---")
                st.success("Analysis Complete")
                st.metric(label="Predicted Answer", value=final_answer.upper())

                # --- Heatmap Visualization Section ---
                if show_heatmap:
                    st.markdown("---")
                    st.subheader("🧐 Explainability: Where did the AI look?")
                    with st.spinner("Generating Attention Map..."):
                        # 调用防崩溃版函数
                        overlay, raw_heatmap = visualize_attention(model, processor, image, question, DEVICE)

                        # 只有当成功生成了图片才显示
                        if overlay is not None and raw_heatmap is not None:
                            h_col1, h_col2 = st.columns(2)
                            with h_col1:
                                st.image(raw_heatmap, caption="Attention Heatmap", use_container_width=True)
                            with h_col2:
                                st.image(overlay, caption="Overlay on X-ray", use_container_width=True)
                            st.info("🟥 Red areas indicate high attention from the Transformer model.")
                        else:
                            st.warning(
                                "⚠️ Heatmap generation skipped (Model didn't return attention weights). Diagnosis is still valid.")