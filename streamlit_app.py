import os
import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

st.set_page_config(
    page_title="AgriAI - Nhận diện bệnh cây",
    page_icon="🌱",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR, "models", "plant_disease_model.keras"
)
CLASS_PATH = os.path.join(
    BASE_DIR, "models", "class_names.json"
)

@st.cache_resource
def load_ai():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    with open(CLASS_PATH, "r", encoding="utf-8") as f:
        classes = json.load(f)
    return model, classes

st.title("🌱 AgriAI - HỆ THỐNG NHẬN DIỆN BỆNH CÂY TRỒNG")
st.caption("© 2026 AgriAI | Tác giả: NGUYEN MANH TUNG")
st.divider()

try:
    model, classes = load_ai()

    st.subheader("🔧 Kiểm tra mô hình AI")

    st.write("Input shape:", model.input_shape)
    st.write("Output shape:", model.output_shape)

    st.write("Số lớp trong JSON:", len(classes))
    st.write("Số lớp đầu ra:", model.output_shape[-1])

    if model.output_shape[-1] == len(classes) == 38:
        st.success("Cấu trúc 38 lớp hợp lệ.")
    else:
        st.error("Số lớp đầu ra không khớp!")
        st.stop()

except Exception as e:
    st.error(f"Không tải được mô hình: {e}")
    st.stop()

st.success(f"Đã tải mô hình | {len(classes)} lớp nhận diện")

col1, col2 = st.columns(2)


with col1:
    st.subheader("📷 Tải ảnh cây trồng")
    uploaded = st.file_uploader(
        "Chọn ảnh lá cây", type=["jpg", "jpeg", "png"]
    )
    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Ảnh đã tải lên", use_container_width=True)

with col2:
    st.subheader("🔍 Kết quả phân tích")
    if uploaded is None:
        st.info("Vui lòng tải ảnh lá cây lên.")
    else:
        try:
            with st.spinner("AI đang phân tích..."):
                height, width = model.input_shape[1:3]
                arr = np.array(image.resize((width, height)), dtype=np.float32)
                arr = preprocess_input(arr)
                scores = model.predict(arr[None, ...], verbose=0)[0]
                st.write("Kích thước ảnh:", arr.shape)

                st.write("Giá trị ảnh nhỏ nhất:", float(arr.min()))

                st.write("Giá trị ảnh lớn nhất:", float(arr.max()))

                
                st.write("Số lớp dự đoán:", len(scores))
            if len(scores) != len(classes):
                raise ValueError("Số lớp không khớp với mô hình.")

            top = np.argsort(scores)[::-1][:3]
            for rank, idx in enumerate(top, 1):
                name = classes[int(idx)].replace("___", " - ").replace("_", " ")
                percent = float(scores[idx]) * 100
                if rank == 1:
                    st.markdown(f"**{name}**")
                    st.metric("Điểm tin cậy", f"{percent:.2f}%")
                    if percent < 60:
                        st.warning("Điểm thấp, hãy thử ảnh rõ hơn.")
                    st.markdown("### 3 dự đoán cao nhất")
                st.write(f"{rank}. {name} — {percent:.2f}%")
                st.progress(min(max(percent / 100, 0.0), 1.0))

            st.caption("Kết quả chỉ hỗ trợ, không thay thế kiểm tra thực tế.")
        except Exception as e:
            st.error(f"Lỗi phân tích: {e}")

st.divider()
st.caption("AgriAI © 2026")
