
from pathlib import Path
import hashlib

import streamlit as st
import tensorflow as tf
import numpy as np
import shap
import matplotlib.pyplot as plt

from PIL import Image

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE = Path(__file__).resolve().parent
IMG_SIZE = (128, 128)

VARIETY_CLASSES = [
    "Arborio", "Basmati", "Ipsala", "Jasmine", "Karacadag"
]

QUALITY_CLASSES = [
    "Whole", "Stained", "Broken", "Chalky"
]

st.set_page_config(
    page_title="RiceAI | Grain Intelligence",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# DARK THEME AND CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080D1A, #10172B);
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background: #0D1425;
    border-right: 1px solid #26334D;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

h1, h2, h3 {
    color: #F8FAFC !important;
}

p, label, span {
    color: #CBD5E1;
}

div[data-testid="stMetric"] {
    background: #17233B;
    border: 1px solid #2B3C5C;
    padding: 20px;
    border-radius: 14px;
}

div[data-testid="stMetricValue"] {
    color: #60A5FA;
}

div[data-testid="stMetricLabel"] {
    color: #94A3B8;
}

div.stButton > button {
    background: linear-gradient(90deg, #2563EB, #7C3AED);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.2rem;
    font-weight: 600;
    transition: 0.2s;
}

div.stButton > button:hover {
    border: 1px solid #93C5FD;
    color: white;
    transform: translateY(-2px);
}

div[data-testid="stFileUploader"] {
    background: #17233B;
    border: 1px dashed #52658A;
    border-radius: 14px;
    padding: 15px;
}

div[data-testid="stTabs"] button {
    color: #94A3B8;
}

div[data-testid="stTabs"] button[aria-selected="true"] {
    color: #60A5FA;
}

hr {
    border-color: #26334D;
}

section[data-testid="stFileUploaderDropzone"] {
    background: #17233B;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_models():

    variety_model = tf.keras.models.load_model(
        BASE / "models" / "rice_variety_best.keras"
    )

    quality_model = tf.keras.models.load_model(
        BASE / "models" / "rice_quality_best.keras"
    )

    return variety_model, quality_model


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image):

    resized = image.resize(IMG_SIZE)

    image_array = np.array(
        resized,
        dtype=np.float32
    ) / 255.0

    return np.expand_dims(image_array, axis=0)


# --------------------------------------------------
# SHAP EXPLANATION
# --------------------------------------------------

def generate_shap_explanation(model, image_batch, class_names):

    masker = shap.maskers.Image(
        "blur(16,16)",
        image_batch[0].shape
    )

    explainer = shap.Explainer(
        model.predict,
        masker,
        output_names=class_names
    )

    shap_values = explainer(
        image_batch,
        max_evals=100,
        batch_size=4,
        outputs=shap.Explanation.argsort.flip[:1]
    )

    shap.image_plot(
        shap_values,
        show=False
    )

    fig = plt.gcf()
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("🌾 RiceAI")

    st.caption("GRAIN INTELLIGENCE SYSTEM")

    st.divider()

    st.subheader("Project Overview")

    st.write(
        "An AI-powered rice grain analysis system "
        "using Convolutional Neural Networks and "
        "Explainable AI."
    )

    st.divider()

    st.subheader("ML Architecture")

    st.write("**Model 1: Rice Variety CNN**")
    st.caption("5 classification categories")

    st.write("**Model 2: Rice Quality CNN**")
    st.caption("4 classification categories")

    st.write("**Explainability: SHAP**")
    st.caption("Image-region contribution analysis")

    st.divider()

    st.subheader("Image Specifications")

    st.write("• Input: JPG, JPEG, PNG")
    st.write("• Image size: 128 × 128")
    st.write("• Channels: RGB")
    st.write("• Normalization: 0–1")

    st.divider()

    st.caption("RiceAI | CNN + Explainable AI")


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.title("🌾 Rice Grain Intelligence Dashboard")

st.markdown(
    "### AI-powered Rice Variety & Quality Analysis"
)

st.caption(
    "Upload a rice grain image to identify its variety, "
    "classify its quality category and understand "
    "the model's predictions using SHAP."
)

st.divider()


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.subheader("📤 Upload Rice Grain Image")

uploaded_file = st.file_uploader(
    "Choose a rice grain image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file:

    image_bytes = uploaded_file.getvalue()

    image_key = hashlib.sha256(
        image_bytes
    ).hexdigest()

    image = Image.open(uploaded_file).convert("RGB")

    if st.session_state.get("image_key") != image_key:

        st.session_state["image_key"] = image_key
        st.session_state.pop("analysis", None)

    upload_col, details_col = st.columns([1.2, 1])

    with upload_col:

        st.image(
            image,
            caption="Uploaded Rice Grain",
            use_container_width=True
        )

    with details_col:

        st.markdown("### Image Information")

        st.write(f"**File name:** {uploaded_file.name}")
        st.write(f"**Image dimensions:** {image.width} × {image.height}")
        st.write(f"**Image format:** {image.format or 'Image'}")
        st.write(f"**Color mode:** RGB")

        st.info(
            "The uploaded image will be resized and normalized "
            "before being passed to the CNN models."
        )

    st.divider()

    # --------------------------------------------------
    # PREDICTION
    # --------------------------------------------------

    if st.button("🔍 Analyze Rice Grain", type="primary"):

        with st.spinner("CNN models are analyzing the image..."):

            variety_model, quality_model = load_models()

            image_batch = preprocess_image(image)

            variety_probs = variety_model.predict(
                image_batch, verbose=0
            )[0]

            quality_probs = quality_model.predict(
                image_batch, verbose=0
            )[0]

            st.session_state["analysis"] = {
                "image_batch": image_batch,
                "variety_probs": variety_probs,
                "quality_probs": quality_probs
            }

        st.success("Rice grain analysis completed!")

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    if "analysis" in st.session_state:

        result = st.session_state["analysis"]

        variety_probs = result["variety_probs"]
        quality_probs = result["quality_probs"]

        variety_index = int(np.argmax(variety_probs))
        quality_index = int(np.argmax(quality_probs))

        variety_name = VARIETY_CLASSES[variety_index]
        quality_name = QUALITY_CLASSES[quality_index]

        variety_confidence = float(variety_probs[variety_index])
        quality_confidence = float(quality_probs[quality_index])

        st.divider()

        st.subheader("📊 Rice Analysis Results")

        metric1, metric2, metric3 = st.columns(3)

        with metric1:
            st.metric(
                "Predicted Variety",
                variety_name
            )

        with metric2:
            st.metric(
                "Quality Category",
                quality_name
            )

        with metric3:
            st.metric(
                "Models Used",
                "2 CNNs"
            )

        # --------------------------------------------------
        # CONFIDENCE DETAILS
        # --------------------------------------------------

        st.subheader("🎯 Prediction Confidence")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("**Rice Variety Confidence**")

            st.progress(variety_confidence)

            st.write(
                f"{variety_confidence * 100:.2f}%"
            )

        with col2:

            st.markdown("**Rice Quality Confidence**")

            st.progress(quality_confidence)

            st.write(
                f"{quality_confidence * 100:.2f}%"
            )

        st.divider()

        # --------------------------------------------------
        # DETAILED TABS
        # --------------------------------------------------

        tab1, tab2, tab3 = st.tabs([
            "📈 Probability Analysis",
            "🧠 Explainable AI (SHAP)",
            "ℹ️ Model Information"
        ])

        # --------------------------------------------------
        # TAB 1: PROBABILITY ANALYSIS
        # --------------------------------------------------

        with tab1:

            st.subheader("Rice Variety Probability")

            for name, probability in zip(
                VARIETY_CLASSES, variety_probs
            ):

                st.write(
                    f"**{name}** — {probability * 100:.2f}%"
                )

                st.progress(float(probability))

            st.divider()

            st.subheader("Rice Quality Probability")

            for name, probability in zip(
                QUALITY_CLASSES, quality_probs
            ):

                st.write(
                    f"**{name}** — {probability * 100:.2f}%"
                )

                st.progress(float(probability))

            st.caption(
                "Probabilities are model outputs. "
                "They are not independently certified quality measurements."
            )

        # --------------------------------------------------
        # TAB 2: SHAP EXPLANATIONS
        # --------------------------------------------------

        with tab2:

            st.subheader("Explainable Artificial Intelligence")

            st.write(
                "SHAP helps interpret the CNN predictions by "
                "showing which image regions contribute "
                "positively or negatively to the selected class."
            )

            st.info(
                "Blue regions indicate negative SHAP contributions; "
                "pink/red regions indicate positive contributions."
            )

            if st.button("🧠 Generate SHAP Explanations"):

                variety_model, quality_model = load_models()

                with st.spinner(
                    "Generating image explanations. Please wait..."
                ):

                    st.markdown(
                        f"### Variety Explanation: {variety_name}"
                    )

                    generate_shap_explanation(
                        variety_model,
                        result["image_batch"],
                        VARIETY_CLASSES
                    )

                    st.divider()

                    st.markdown(
                        f"### Quality Explanation: {quality_name}"
                    )

                    generate_shap_explanation(
                        quality_model,
                        result["image_batch"],
                        QUALITY_CLASSES
                    )

                st.success(
                    "Both SHAP explanations were generated!"
                )

        # --------------------------------------------------
        # TAB 3: MODEL INFORMATION
        # --------------------------------------------------

        with tab3:

            st.subheader("CNN Model Architecture")

            st.write(
                "Both classification models use the same "
                "CNN architecture but have different output classes."
            )

            architecture = [
                "Input Layer: 128 × 128 × 3",
                "Convolution Layer: 32 filters",
                "Max Pooling Layer",
                "Convolution Layer: 64 filters",
                "Max Pooling Layer",
                "Convolution Layer: 128 filters",
                "Max Pooling Layer",
                "Flatten Layer",
                "Dense Layer: 128 neurons",
                "Dropout Layer: 0.3",
                "Softmax Output Layer"
            ]

            for layer in architecture:
                st.write(f"• {layer}")

            st.divider()

            st.subheader("Classification Categories")

            info1, info2 = st.columns(2)

            with info1:

                st.markdown("**Variety Model**")

                for name in VARIETY_CLASSES:
                    st.write(f"• {name}")

            with info2:

                st.markdown("**Quality Model**")

                for name in QUALITY_CLASSES:
                    st.write(f"• {name}")

            st.divider()

            st.subheader("Technology Stack")

            st.write("• Python")
            st.write("• TensorFlow / Keras")
            st.write("• Convolutional Neural Networks")
            st.write("• SHAP Explainable AI")
            st.write("• Streamlit")
            st.write("• NumPy and Pillow")

        st.divider()

        st.caption(
            "RiceAI | Rice Grain Classification and Explainable AI"
        )

else:

    st.info(
        "Upload a rice grain image to begin the analysis."
    )

    st.markdown("### System Capabilities")

    feature1, feature2, feature3 = st.columns(3)

    with feature1:
        st.markdown("#### 🌾 Variety Detection")
        st.write("Identifies five rice varieties.")

    with feature2:
        st.markdown("#### 🔬 Quality Classification")
        st.write("Classifies four rice quality categories.")

    with feature3:
        st.markdown("#### 🧠 SHAP Explainability")
        st.write("Explains image-region contributions.")
