
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import io

st.set_page_config(
    page_title="AI Image Colorization",
    page_icon="🎨",
    layout="wide"
)

st.title("🎨 AI-Based Image Colorization")
st.write(
    "Convert grayscale images into colour images "
    "using Deep Learning and U-Net."
)

st.markdown("---")


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "colorization_model.keras",
        compile=False
    )


def enhance_colors(image, strength=1.5):
    lab = cv2.cvtColor(
        image, cv2.COLOR_RGB2LAB
    ).astype(np.float32)

    lab[:, :, 1] = 128 + (
        lab[:, :, 1] - 128
    ) * strength

    lab[:, :, 2] = 128 + (
        lab[:, :, 2] - 128
    ) * strength

    lab = np.clip(lab, 0, 255).astype(np.uint8)

    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


uploaded_file = st.file_uploader(
    "Upload a Grayscale Image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")
    original = np.array(image)

    height, width = original.shape[:2]

    gray = cv2.cvtColor(
        original, cv2.COLOR_RGB2GRAY
    )

    st.success("Image uploaded successfully!")

    if st.button("✨ Colorize Image"):

        with st.spinner("Colorizing your image..."):

            resized = cv2.resize(
                gray, (400, 400),
                interpolation=cv2.INTER_AREA
            )

            model_input = (
                resized.astype(np.float32) / 255.0
            )

            model_input = model_input[
                np.newaxis, :, :, np.newaxis
            ]

            predicted_ab = model.predict(
                model_input, verbose=0
            )[0]

            predicted_ab = cv2.resize(
                predicted_ab,
                (width, height),
                interpolation=cv2.INTER_CUBIC
            )

            predicted_ab = (
                predicted_ab * 128.0 + 128.0
            )

            lab = cv2.cvtColor(
                cv2.cvtColor(
                    gray, cv2.COLOR_GRAY2RGB
                ),
                cv2.COLOR_RGB2LAB
            )

            lab[:, :, 1:] = np.clip(
                predicted_ab, 0, 255
            ).astype(np.uint8)

            colorized = cv2.cvtColor(
                lab, cv2.COLOR_LAB2RGB
            )

            final_result = enhance_colors(
                colorized, strength=1.5
            )

            st.markdown("### Colorization Results")

            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Original Image")
                st.image(
                    original,
                    use_container_width=True
                )

            with col2:
                st.subheader("Colorized Image")
                st.image(
                    final_result,
                    use_container_width=True
                )

            result_image = Image.fromarray(final_result)

            buffer = io.BytesIO()
            result_image.save(buffer, format="PNG")

            st.download_button(
                label="⬇️ Download Colorized Image",
                data=buffer.getvalue(),
                file_name="colorized_image.png",
                mime="image/png"
            )


st.markdown("---")

st.caption(
    "AI-Based Image Colorization Using Deep Learning | U-Net Model"
)
