"""Streamlit app for the Intel Image Classification CNN."""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from tensorflow import keras

MODEL_PATH = Path(__file__).parent / "intel_cnn.keras"
IMG_SIZE = (150, 150)
# Same alphabetical order as the training folders in the notebook
CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]

st.set_page_config(page_title="Travel photo sorter", page_icon="🏔️", layout="wide")


@st.cache_resource
def load_model():
    return keras.models.load_model(MODEL_PATH)


def preprocess(image):
    # Matches the notebook: RGB, 150x150, nearest resize, values 0-255.
    # The model's Rescaling layer divides by 255, so don't do it here.
    return np.asarray(image.resize(IMG_SIZE, Image.NEAREST), dtype="uint8")


st.title("Travel photo sorter")
st.write("Upload photos to tag them by scene. Unsure ones are flagged for a person to check.")

if not MODEL_PATH.exists():
    st.error("Model not found. Run section 12 of the notebook, then put "
             "intel_cnn.keras in the same folder as app.py.")
    st.stop()

threshold = st.sidebar.slider(
    "Confidence needed to tag automatically", 0.0, 1.0, 0.90, 0.01,
    help="Higher means fewer mistakes but more photos to check by hand.",
)
st.sidebar.write("Scenes: " + ", ".join(CLASS_NAMES))

files = st.file_uploader("Photos", type=["jpg", "jpeg", "png", "webp"],
                         accept_multiple_files=True)
if not files:
    st.info("Add one or more photos to start.")
    st.stop()

names, images = [], []
for f in files:
    try:
        images.append(ImageOps.exif_transpose(Image.open(f)).convert("RGB"))
        names.append(f.name)
    except OSError:
        st.warning(f"Couldn't read {f.name}. Try saving it again as JPG or PNG.")
if not images:
    st.stop()

batch = np.stack([preprocess(im) for im in images])
probabilities = load_model().predict(batch, verbose=0)
best = probabilities.argmax(axis=1)
confidence = probabilities.max(axis=1)
automatic = confidence >= threshold

results = pd.DataFrame({
    "file": names,
    "scene": [CLASS_NAMES[i] for i in best],
    "confidence": confidence.round(3),
    "decision": np.where(automatic, "Tagged automatically", "Needs review"),
})

col1, col2, col3 = st.columns(3)
col1.metric("Photos", len(images))
col2.metric("Tagged automatically", int(automatic.sum()))
col3.metric("Needs review", int((~automatic).sum()))

st.dataframe(results, hide_index=True)
st.download_button("Download results (CSV)", results.to_csv(index=False),
                   "photo_tags.csv", "text/csv")

for i, (image, row) in enumerate(zip(images, results.itertuples())):
    st.divider()
    left, right = st.columns(2)
    left.image(image, caption=row.file)
    message = f"{row.scene.title()}, {confidence[i]:.1%} confident. {row.decision}."
    (right.success if automatic[i] else right.warning)(message)
    chart = pd.DataFrame({"probability": probabilities[i]}, index=CLASS_NAMES)
    right.bar_chart(chart, horizontal=True)
