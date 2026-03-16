"""
Main Streamlit entry for the Smart Plant Care & Disease Detection System.

Upload a plant leaf image → preprocessing → load model → predict → parse
plant/disease from class name → fetch treatment suggestions → display
results (plant, disease, confidence, treatment bullets).
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import streamlit as st
import numpy as np

from src.preprocessing.image_processing import (
    preprocess_pipeline,
    canny_edge_detection,
    hsv_conversion,
)
from src.prediction.model_loader import load_saved_model, get_class_names, DEFAULT_MODEL_PATH
from src.prediction.predictor import predict_single
from src.prediction.gradcam import make_gradcam_heatmap, overlay_heatmap
from src.web_mining.treatment_search import search_treatments


def parse_plant_disease_from_class(class_name: str):
    """
    Parse PlantVillage-style class name 'Plant___Disease' into (plant_name, disease_name).
    Falls back to (class_name, '') if no '___' separator.
    """
    if "___" in class_name:
        plant, disease = class_name.split("___", 1)
        plant_name = plant.strip().replace("_", " ").strip() or plant
        disease_name = disease.strip().replace("_", " ").strip() or disease
        return plant_name, disease_name
    plant_name = class_name.replace("_", " ").strip() or class_name
    return plant_name, ""


@st.cache_resource
def load_model_cached(path: str):
    """Load the trained model once and cache it."""
    return load_saved_model(path)


def main():
    st.set_page_config(
        page_title="Smart Plant Care & Disease Detection",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.title("🌿 Smart Plant Care & Disease Detection System")
    st.markdown("Upload a plant leaf image to detect disease and get treatment suggestions.")

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        model_path = st.text_input(
            "Model path",
            value=DEFAULT_MODEL_PATH,
            help="Path to the saved .h5 model and class names JSON.",
        )
        top_k = st.number_input("Top-k predictions to show", min_value=1, max_value=10, value=5)

    # ------------------------------------------------------------------
    # Upload Leaf Image
    # ------------------------------------------------------------------
    st.header("📤 Upload Leaf Image")
    uploaded_file = st.file_uploader(
        "Upload a plant leaf image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        help="Upload a clear image of a plant leaf for disease detection.",
    )

    if uploaded_file is None:
        st.info("Upload an image to get started.")
        return

    # Raw bytes from uploaded image
    bytes_data = uploaded_file.read()

    # Decode uploaded image bytes into OpenCV BGR for visualization and preprocessing.
    try:
        np_bytes = np.frombuffer(bytes_data, dtype=np.uint8)
        bgr_image = cv2.imdecode(np_bytes, cv2.IMREAD_COLOR)
        if bgr_image is None:
            raise ValueError("Could not decode image bytes.")
    except Exception as e:
        st.warning(f"Computer vision analysis failed: {e}")
        return

    st.divider()

    # Run AI pipeline: preprocess → load model → predict → treatments
    try:
        # 1. Preprocessing
        with st.spinner("Preprocessing image for AI diagnosis..."):
            preprocessed = preprocess_pipeline(bytes_data)
        # Ensure float32 and shape (224, 224, 3) for model
        preprocessed = np.asarray(preprocessed, dtype=np.float32)
        if preprocessed.ndim == 3:
            preprocessed = preprocessed[np.newaxis, ...]

        # 2. Load model and class names
        with st.spinner("Loading model..."):
            model = load_model_cached(model_path)
            class_names = get_class_names(model_path)

        if not class_names:
            st.warning(
                "No class names file found next to the model. "
                "Predictions will show indices only and treatment search may be limited."
            )
            class_names = [str(i) for i in range(model.output_shape[-1])]

        # 3. Prediction
        with st.spinner("Running prediction..."):
            predictions = predict_single(model, preprocessed, class_names, k=top_k)

        if not predictions:
            st.error("Prediction returned no results.")
            return

        # Top prediction for display and treatment search
        class_id, class_name, confidence = predictions[0]
        plant_name, disease_name = parse_plant_disease_from_class(class_name)

        # 4. Computer vision views including Grad-CAM explainability
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        edge_image = canny_edge_detection(bgr_image)
        hsv_rgb = hsv_conversion(bgr_image)

        heatmap_overlay = None
        try:
            heatmap = make_gradcam_heatmap(preprocessed, model)
            heatmap_overlay = overlay_heatmap(heatmap, rgb_image)
        except Exception:
            heatmap_overlay = None

        # 5. Treatment suggestions
        suggestions = []
        if plant_name or disease_name:
            with st.spinner("Fetching treatment suggestions..."):
                suggestions = search_treatments(
                    plant_name or "Plant",
                    disease_name or "disease",
                    max_results=8,
                )

        # 6. Display results
        st.subheader("🔬 Computer Vision Analysis")
        col_orig, col_edge, col_hsv, col_heatmap = st.columns(4)

        with col_orig:
            st.markdown("**Original Leaf**")
            st.image(rgb_image, use_container_width=True)

        with col_edge:
            st.markdown("**Edge Detection**")
            st.image(edge_image, use_container_width=True)

        with col_hsv:
            st.markdown("**HSV Disease View**")
            st.image(hsv_rgb, use_container_width=True)

        with col_heatmap:
            st.markdown("**AI Attention Heatmap**")
            if heatmap_overlay is not None:
                st.image(heatmap_overlay, use_container_width=True)
            else:
                st.info("Heatmap unavailable for this model/layer setup.")

        st.divider()

        st.subheader("🤖 AI Diagnosis")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Plant detected", plant_name or class_name)
        with col2:
            st.metric("Disease detected", disease_name or "—")
        with col3:
            st.metric("Confidence score", f"{confidence:.1%}")

        st.divider()

        st.subheader("📋 Top Predictions")
        for i, (cid, cname, conf) in enumerate(predictions, 1):
            st.caption(f"{i}. {cname} — {conf:.1%}")

        st.divider()

        st.subheader("💊 Treatment Suggestions")
        if suggestions:
            for line in suggestions:
                st.markdown(f"- {line}")
        else:
            st.info(
                "No treatment suggestions could be fetched for this plant/disease. "
                "You can search manually using the plant and disease names above."
            )

    except FileNotFoundError as e:
        st.error(f"Model or file not found: {e}. Train and save the model first.")
    except Exception as e:
        st.error(f"An error occurred: {e}")
        raise


if __name__ == "__main__":
    main()
