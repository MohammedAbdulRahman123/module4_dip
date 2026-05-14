import streamlit as st
import cv2
import numpy as np
from PIL import Image

st.set_page_config(page_title="Object Detection System")

st.title("🎯 Object Detection using Thresholding and Segmentation")

uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    image_np = np.array(image)

    st.subheader("Original Image")
    st.image(image_np, use_column_width=True)

    # Convert to grayscale

    gray = cv2.cvtColor(
        image_np,
        cv2.COLOR_RGB2GRAY
    )

    st.subheader("Grayscale Image")
    st.image(gray, use_column_width=True)

    # Thresholding

    threshold_type = st.selectbox(
        "Choose Thresholding Method",
        [
            "Binary Threshold",
            "Adaptive Threshold",
            "Otsu Threshold"
        ]
    )

    if threshold_type == "Binary Threshold":

        thresh_value = st.slider(
            "Threshold Value",
            0,
            255,
            127
        )

        _, thresh = cv2.threshold(
            gray,
            thresh_value,
            255,
            cv2.THRESH_BINARY
        )

    elif threshold_type == "Adaptive Threshold":

        thresh = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2
        )

    elif threshold_type == "Otsu Threshold":

        _, thresh = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

    st.subheader("Thresholded Image")
    st.image(thresh, use_column_width=True)

    # Contour Detection

    contours, _ = cv2.findContours(
        thresh,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    detected_image = image_np.copy()

    cv2.drawContours(
        detected_image,
        contours,
        -1,
        (0, 255, 0),
        2
    )

    object_count = len(contours)

    st.subheader("Detected Objects")
    st.image(detected_image, use_column_width=True)

    st.success(f"Total Objects Detected: {object_count}")

    # Download Option

    detected_pil = Image.fromarray(detected_image)

    st.download_button(
        label="Download Processed Image",
        data=detected_pil.tobytes(),
        file_name="detected_objects.png",
        mime="image/png"
    )