from pathlib import Path
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from tensorflow import keras


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
MODEL_PATH = Path(__file__).parent / "intel_cnn.keras"
IMG_SIZE = (150, 150)

# Keep this order identical to the sorted training-folder order in the notebook.
CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

SCENE_DETAILS = {
    "buildings": ("Architecture and urban structures", "🏙️"),
    "forest": ("Trees and woodland landscapes", "🌲"),
    "glacier": ("Ice fields and frozen landscapes", "🧊"),
    "mountain": ("Mountain ranges and peaks", "⛰️"),
    "sea": ("Oceans, beaches and open water", "🌊"),
    "street": ("Roads and city streets", "🛣️"),
}

st.set_page_config(
    page_title="SceneSense | Image Classifier",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
            radial-gradient(circle at 85% 3%, rgba(40, 132, 115, .13), transparent 25rem),
            #0b1220;
        color: #eef3f8;
    }
    [data-testid="stSidebar"] {
        background: #101a2b;
        border-right: 1px solid rgba(255,255,255,.07);
    }
    [data-testid="stHeader"] {
        background: rgba(11,18,32,.75);
    }
    .hero {
        padding: 2.1rem 2.2rem;
        border: 1px solid rgba(255,255,255,.09);
        border-radius: 24px;
        background: linear-gradient(120deg, #14283a 0%, #153b3c 58%, #1d4a43 100%);
        margin: .5rem 0 1.5rem 0;
        box-shadow: 0 18px 50px rgba(0,0,0,.18);
    }
    .eyebrow {
        color: #8fe0c3;
        text-transform: uppercase;
        letter-spacing: .16em;
        font-size: .72rem;
        font-weight: 800;
        margin-bottom: .55rem;
    }
    .hero h1 {
        color: #f7fbff;
        font-size: clamp(2rem, 4vw, 3.15rem);
        line-height: 1.08;
        margin: 0 0 .7rem 0;
        font-weight: 800;
    }
    .hero p {
        color: #c4d8d9;
        font-size: 1.02rem;
        margin: 0;
        max-width: 720px;
    }
    .section-heading {
        font-size: 1.15rem;
        font-weight: 700;
        color: #edf4fa;
        margin: 1.4rem 0 .25rem 0;
    }
    .muted {
        color: #9aaabd;
        font-size: .9rem;
    }
    .metric-card {
        background: #121e30;
        border: 1px solid rgba(255,255,255,.08);
        padding: 1rem 1.15rem;
        border-radius: 16px;
        min-height: 112px;
    }
    .metric-label {
        color: #9aabc0;
        font-size: .82rem;
        font-weight: 600;
    }
    .metric-value {
        color: #f4f8fc;
        font-size: 1.9rem;
        font-weight: 800;
        margin-top: .25rem;
    }
    .photo-card {
        background: #121e30;
        border: 1px solid rgba(255,255,255,.08);
        border-radius: 18px;
        padding: 1rem;
        margin: .25rem 0 1rem 0;
    }
    .prediction {
        color: #f5f8fc;
        font-size: 1.25rem;
        font-weight: 800;
        margin: .2rem 0;
    }
    .pill {
        display: inline-block;
        padding: .28rem .65rem;
        border-radius: 999px;
        font-size: .75rem;
        font-weight: 700;
        margin: .35rem 0 .55rem 0;
    }
    .pill-good {
        color: #9df0ca;
        background: rgba(37, 166, 113, .15);
        border: 1px solid rgba(87, 220, 161, .25);
    }
    .pill-review {
        color: #ffd58a;
        background: rgba(211, 145, 43, .13);
        border: 1px solid rgba(255, 194, 93, .24);
    }
    div[data-testid="stFileUploader"] {
        background: rgba(18,30,48,.72);
        border: 1px dashed rgba(143,224,195,.42);
        border-radius: 16px;
        padding: .65rem;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #16866f, #1b9a7d);
        border: 0;
        color: white;
        border-radius: 12px;
        font-weight: 700;
        min-height: 2.8rem;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #20a487;
        border: 0;
    }
    hr {
        border-color: rgba(255,255,255,.08);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Model and image utilities
# ---------------------------------------------------------------------
@st.cache_resource
def load_model():
    return keras.models.load_model(MODEL_PATH)


def preprocess(image: Image.Image) -> np.ndarray:
    """Match the notebook input pipeline: RGB, 150x150, uint8, range 0-255."""
    resized = image.resize(IMG_SIZE, Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=np.uint8)


def read_uploaded_images(uploaded_files):
    valid_images = []
    for uploaded_file in uploaded_files:
        try:
            image = Image.open(uploaded_file)
            image = ImageOps.exif_transpose(image).convert("RGB")
            valid_images.append(
                {
                    "name": uploaded_file.name,
                    "image": image.copy(),
                }
            )
        except (UnidentifiedImageError, OSError, ValueError):
            st.warning(f"Could not open **{uploaded_file.name}**. Please try another image.")
    return valid_images


def make_results(images, probabilities, threshold):
    predicted_indices = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)

    rows = []
    for item, class_index, confidence in zip(images, predicted_indices, confidences):
        scene = CLASS_NAMES[int(class_index)]
        rows.append(
            {
                "file": item["name"],
                "predicted_scene": scene,
                "confidence": float(confidence),
                "decision": "Automatic tag" if confidence >= threshold else "Needs review",
            }
        )
    return pd.DataFrame(rows), predicted_indices, confidences


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🌍 SceneSense")
    st.caption("CNN-powered image classification")
    st.divider()

    st.markdown("### Classification settings")
    threshold = st.slider(
        "Auto-tag confidence",
        min_value=0.50,
        max_value=1.00,
        value=0.90,
        step=0.01,
        help="Images below this confidence level will be marked for manual review.",
    )

    st.markdown("### Recognized scenes")
    for scene in CLASS_NAMES:
        description, emoji = SCENE_DETAILS[scene]
        st.markdown(f"**{emoji} {scene.title()}**")
        st.caption(description)

    st.divider()
    st.caption("Model input: 150 × 150 RGB image")
    st.caption("Predictions are produced by your trained CNN.")


# ---------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">AI · Computer Vision · CNN</div>
        <h1>Understand every scene.</h1>
        <p>
            Upload your photos and let SceneSense identify the environment.
            Review predictions, explore confidence scores, and export your results.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.error(
        "The trained model was not found. Place **intel_cnn.keras** in the same "
        "folder as **app.py**, then refresh this page."
    )
    st.stop()

st.markdown('<div class="section-heading">Upload your images</div>', unsafe_allow_html=True)
st.markdown(
    '<p class="muted">Choose one or more JPG, JPEG, PNG, or WEBP files.</p>',
    unsafe_allow_html=True,
)

uploaded_files = st.file_uploader(
    "Drop images here or browse your device",
    type=["jpg", "jpeg", "png", "webp"],
    accept_multiple_files=True,
    label_visibility="collapsed",
)

if not uploaded_files:
    st.markdown(
        """
        <div class="photo-card" style="text-align:center; padding:2rem;">
            <div style="font-size:2.2rem;">📷</div>
            <div style="font-weight:700; color:#edf4fa; margin:.4rem 0;">Your workspace is ready</div>
            <div class="muted">Upload photos to see their predicted scene and confidence.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()

st.caption(f"{len(uploaded_files)} file(s) selected")

if st.button("✨  Classify images", type="primary", use_container_width=True):
    valid_images = read_uploaded_images(uploaded_files)

    if not valid_images:
        st.error("No valid images were found. Please upload JPG, PNG, or WEBP images.")
        st.stop()

    with st.spinner("Analyzing your images..."):
        batch = np.stack([preprocess(item["image"]) for item in valid_images])
        probabilities = load_model().predict(batch, verbose=0)

    results, predicted_indices, confidences = make_results(
        valid_images, probabilities, threshold
    )

    # Store the completed analysis so changing the page controls doesn't lose it.
    st.session_state["scene_results"] = {
        "images": valid_images,
        "probabilities": probabilities,
        "results": results,
        "predicted_indices": predicted_indices,
        "confidences": confidences,
        "threshold": threshold,
    }

analysis = st.session_state.get("scene_results")

if analysis is None:
    st.info("Click **Classify images** when you are ready to analyze the selected photos.")
    st.stop()

images = analysis["images"]
probabilities = analysis["probabilities"]
results = analysis["results"]
confidences = analysis["confidences"]

# If the selected files change after analysis, ask for a fresh run.
current_names = [file.name for file in uploaded_files]
analyzed_names = [item["name"] for item in images]
if current_names != analyzed_names or analysis["threshold"] != threshold:
    st.info("Your upload or confidence setting has changed. Click **Classify images** to update the results.")
    st.stop()

automatic_count = int((confidences >= threshold).sum())
review_count = len(images) - automatic_count

st.markdown('<div class="section-heading">Analysis overview</div>', unsafe_allow_html=True)
m1, m2, m3 = st.columns(3)
with m1:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">TOTAL IMAGES</div>'
        f'<div class="metric-value">{len(images)}</div></div>',
        unsafe_allow_html=True,
    )
with m2:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">AUTO-TAGGED</div>'
        f'<div class="metric-value">{automatic_count}</div></div>',
        unsafe_allow_html=True,
    )
with m3:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">NEEDS REVIEW</div>'
        f'<div class="metric-value">{review_count}</div></div>',
        unsafe_allow_html=True,
    )

st.markdown('<div class="section-heading">Your results</div>', unsafe_allow_html=True)
st.markdown(
    '<p class="muted">Each image includes its predicted scene and the model confidence.</p>',
    unsafe_allow_html=True,
)

# Downloadable summary
csv_data = results.to_csv(index=False).encode("utf-8")
download_col, _ = st.columns([1, 3])
with download_col:
    st.download_button(
        "⬇️  Download CSV report",
        data=csv_data,
        file_name="scenesense_results.csv",
        mime="text/csv",
        use_container_width=True,
    )

# Image result cards
for index, item in enumerate(images):
    scene_index = int(analysis["predicted_indices"][index])
    scene = CLASS_NAMES[scene_index]
    confidence = float(confidences[index])
    is_automatic = confidence >= threshold
    description, emoji = SCENE_DETAILS[scene]

    with st.container():
        st.markdown('<div class="photo-card">', unsafe_allow_html=True)
        image_col, info_col = st.columns([1.05, 1.45], gap="large")

        with image_col:
            st.image(item["image"], use_container_width=True)
            st.caption(item["name"])

        with info_col:
            st.markdown(
                f'<div class="muted">PREDICTED SCENE</div>'
                f'<div class="prediction">{emoji} {scene.title()}</div>'
                f'<div class="muted">{description}</div>',
                unsafe_allow_html=True,
            )

            if is_automatic:
                st.markdown(
                    '<span class="pill pill-good">✓ High confidence · Auto-tagged</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<span class="pill pill-review">! Manual review recommended</span>',
                    unsafe_allow_html=True,
                )

            st.progress(min(max(confidence, 0.0), 1.0), text=f"Confidence · {confidence:.1%}")

            with st.expander("View all class probabilities"):
                probability_frame = pd.DataFrame(
                    {
                        "Scene": [name.title() for name in CLASS_NAMES],
                        "Probability": probabilities[index],
                    }
                ).sort_values("Probability", ascending=False)
                st.dataframe(
                    probability_frame,
                    hide_index=True,
                    use_container_width=True,
                    column_config={
                        "Probability": st.column_config.ProgressColumn(
                            "Probability",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.1%%",
                        )
                    },
                )
        st.markdown("</div>", unsafe_allow_html=True)

st.divider()
st.caption(
    "SceneSense · Intel Image Classification · Predictions are model estimates "
    "and should be reviewed when confidence is low."
)
