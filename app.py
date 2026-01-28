import streamlit as st
import numpy as np
from PIL import Image
from kmeans import kmeans

st.set_page_config(
    page_title="K-Means Image Compression",
    layout="centered"
)

st.title("K-Means Image Compression")
st.write(
    "ML-based color quantization tool using K-Means clustering algorithm."
)

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    img_np = np.array(img)

    st.image(
        img,
        caption="Original Image",
        use_column_width=True
    )

    st.write("Image shape:", img_np.shape)
    X = img_np.reshape(-1, 3) / 255.0
    st.write("Data shape for K-Means:", X.shape)

    K = st.slider(
    "Number of colors (K)",
    min_value=2,
    max_value=64,
    value=16,
    step=2
    )

    if st.button("Compress Image"):
        with st.spinner("Running K-Means clustering..."):
            centroids, labels = kmeans(X, K)
            X_compressed = centroids[labels]
            img_compressed = (
                X_compressed.reshape(img_np.shape) * 255
            ).astype("uint8")
            st.image(
                img_compressed,
                caption=f"Compressed Image with {K} colors",
                use_column_width=True
            )
            compressed_pil = Image.fromarray(img_compressed)
            st.download_button(
            label="Download compressed image",
            data=compressed_pil.tobytes(),
            file_name=f"compressed_K{K}.png",
            mime="image/png"
            )
        

  



