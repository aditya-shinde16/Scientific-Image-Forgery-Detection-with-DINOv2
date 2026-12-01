"""Streamlit app: upload a scientific image, get a tampered/authentic verdict and the forged region."""
from pathlib import Path

import gdown
import streamlit as st
from PIL import Image

from model import MIN_AREA, THRESHOLD, load_model, make_overlay, predict

STAGE2_FILE_ID = "1b4Ee4-bvJtz1xhtrK9MgdDsEXGJFp6wn"      # stage2_best_model.pth on Google Drive
CHECKPOINT_PATH = Path("stage2_best_model.pth")

st.set_page_config(page_title="Scientific Image Forgery Detection", layout="wide")


@st.cache_resource(show_spinner="Loading the model (only on first start, may take a minute)...")
def get_model():
    if not CHECKPOINT_PATH.exists():
        gdown.download(id=STAGE2_FILE_ID, output=str(CHECKPOINT_PATH), quiet=True)
    return load_model(CHECKPOINT_PATH)


st.title("Scientific Image Forgery Detection")
st.markdown(
    "Upload a scientific image (microscopy, western blot, gel, photo of a specimen). "
    "The model checks it for **copy-move forgery**, where part of the image is copied and pasted "
    "elsewhere in the same image, and marks the regions it believes were manipulated."
)

with st.expander("About the model"):
    st.markdown(
        f"""
- **Model:** pretrained DINOv2-Base encoder with a small convolutional decoder, fine-tuned in two stages
  on the Recod.ai/LUC Kaggle data (2,377 authentic and 2,751 forged biomedical images).
- **Decision rule:** a pixel is marked as forged if its probability is at least {THRESHOLD:.2f}; the image is
  called tampered if at least {MIN_AREA} pixels are forged (measured after resizing to 518 × 518).
- **Held-out test results:** pixel Dice 0.524 on forged images, balanced accuracy 0.821, F1 0.824.
- **Known limitations:** small forgeries (under 1 % of the image) are detected only about half of the time;
  images with many naturally similar objects (cells, bands, particles) can cause false alarms;
  very wide or tall images are squeezed into a square, which blurs details.
"""
    )

model = get_model()

uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"])

if uploaded is not None:
    image = Image.open(uploaded)

    with st.spinner("Analysing the image..."):
        result = predict(image, model)

    if result["is_tampered"]:
        st.error(f"**Tampered** – about {result['forged_area_pct']:.1f} % of the image is marked as forged.")
    else:
        st.success("**Authentic** – no forged region was found.")

    left, right = st.columns(2)
    with left:
        st.image(result["image"], caption="Uploaded image")
    with right:
        st.image(make_overlay(result["image"], result["mask"]), caption="Predicted forged region (yellow)")

    st.caption(
        f"Forged pixels at 518 × 518: {result['predicted_pixels_518']:,} "
        f"(an image is flagged as tampered from {MIN_AREA} pixels)."
    )
