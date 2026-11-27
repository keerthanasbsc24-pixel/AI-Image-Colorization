
import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import io

# Page configuration
st.set_page_config(
    page_title="AI Image Colorization",
    page_icon="🎨",
    layout="wide"
)

# Application heading
st.title("🎨 AI-Based Image Colorization")
st.write(
    "Convert grayscale images into colour images "
    "using Deep Learning and U-Net."
)

st.markdown("---")


# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "colorization_model.keras"
    )


try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()


# Upload image
uploaded_file = st.file_uploader(
    "Upload a Grayscale Image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    # Read uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    original = np.array(image)

    height, width = original.shape[:2]

    st.success("Image uploaded successfully!")

    # Convert RGB to grayscale
    gray = cv2.cvtColor(
        original,
        cv2.COLOR_RGB2GRAY
    )

    # Resize for model input
    gray_resized = cv2.resize(
        gray,
        (400, 400),
        interpolation=cv2.INTER_AREA
    )

    # Normalize input
    input_image = gray_resized.astype(
        np.float32
    ) / 255.0

    input_image = np.expand_dims(
        input_image,
        axis=(0, -1)
    )

    # Colorization button
    if st.button("✨ Colorize Image"):

        with st.spinner("Colorizing your image..."):

            # Predict colour channels
            predicted_ab = model.predict(
                input_image,
                verbose=0
            )[0]

            # Resize predicted channels to original dimensions
            predicted_ab = cv2.resize(
                predicted_ab,
                (width, height),
                interpolation=cv2.INTER_CUBIC
            )

            # Convert normalized AB values
            predicted_ab = (
                predicted_ab * 128.0
            ) + 128.0

            # Create LAB image
            lab_image = np.zeros(
                (height, width, 3),
                dtype=np.uint8
            )

            # Preserve original grayscale brightness
            lab_image[:, :, 0] = gray

            # Add predicted colour channels
            lab_image[:, :, 1:] = np.clip(
                predicted_ab,
                0,
                255
            ).astype(np.uint8)

            # Convert LAB to RGB
            colorized = cv2.cvtColor(
                lab_image,
                cv2.COLOR_LAB2RGB
            )

            # Display results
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
                    colorized,
                    use_container_width=True
                )

            # Download colorized image
            result_image = Image.fromarray(colorized)

            buffer = io.BytesIO()
            result_image.save(buffer, format="PNG")

            st.download_button(
                label="⬇️ Download Colorized Image",
                data=buffer.getvalue(),
                file_name="colorized_image.png",
                mime="image/png"
            )


# Footer
st.markdown("---")
st.caption(
    "AI-Based Image Colorization Using Deep Learning | U-Net Model"
)
