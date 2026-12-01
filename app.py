"""Streamlit app: upload a scientific image, get a tampered/authentic verdict and the forged region."""
import io
import time
from pathlib import Path

import gdown
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

from model import MIN_AREA, THRESHOLD, load_model, make_heatmap, make_overlay, predict

STAGE2_FILE_ID = "1b4Ee4-bvJtz1xhtrK9MgdDsEXGJFp6wn"      # stage2_best_model.pth on Google Drive
CHECKPOINT_PATH = Path("stage2_best_model.pth")
EXAMPLES_DIR = Path(__file__).parent / "examples"

EXAMPLES = {
    "Example: forged cells": EXAMPLES_DIR / "forged_example.png",
    "Example: authentic cells": EXAMPLES_DIR / "authentic_example.png",
}
UPLOAD_OPTION = "Upload my own image"

st.set_page_config(
    page_title="Scientific Image Forgery Detection",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------------ model (loaded once per server start)
@st.cache_resource(show_spinner=False)
def get_model():
    if not CHECKPOINT_PATH.exists():
        gdown.download(id=STAGE2_FILE_ID, output=str(CHECKPOINT_PATH), quiet=True)
    return load_model(CHECKPOINT_PATH)


def to_png_bytes(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


# ------------------------------------------------------------------ sidebar: how it works, results, limits
with st.sidebar:
    st.header("How it works")
    st.markdown(
        f"""
1. The image is converted to RGB and resized to **518 × 518** pixels.
2. A **DINOv2-Base** vision transformer describes every 14 × 14 patch of the image.
3. A small **convolutional decoder** turns these descriptions into a forgery probability for every pixel.
4. Pixels with probability **≥ {THRESHOLD:.2f}** are marked as forged.
5. The image is called **tampered** if at least **{MIN_AREA} pixels** are marked (at 518 × 518); smaller spots are treated as noise.
6. The marked region is resized back to the original image size and shown in yellow.
"""
    )

    st.header("Performance")
    st.markdown("Held-out test set of 512 images (236 authentic, 276 forged):")
    col_a, col_b = st.columns(2)
    col_a.metric("Balanced accuracy", "0.821")
    col_b.metric("F1 (tampered)", "0.824")
    col_a.metric("Precision", "0.862")
    col_b.metric("Recall", "0.790")
    st.metric("Pixel Dice on forged images", "0.524")

    st.header("Limitations")
    st.markdown(
        """
- Trained only on biomedical research images (Recod.ai/LUC Kaggle data); other kinds of images are outside what it has seen.
- Small forgeries (under 1 % of the image) are detected only about half of the time.
- Images with many naturally similar objects (cells, blot bands, particles) can cause false alarms.
- Very wide or tall images are squeezed into a square, which blurs details.
- A tampered verdict is a signal for closer inspection, not proof of misconduct.
"""
    )

    st.header("Waiting times")
    st.markdown(
        """
- **First visit after a quiet period:** the app may be asleep. Click the wake-up button and allow **1–3 minutes**
  while it restarts and downloads the model (~350 MB).
- **After that:** each image takes **a few seconds** (the app runs on a CPU).
"""
    )


# ------------------------------------------------------------------ header
st.title("🔬 Scientific Image Forgery Detection")
st.markdown(
    "Detects **copy-move forgery** in scientific images (microscopy, western blots, gels, photos of specimens): "
    "a part of the image that was copied and pasted elsewhere in the same image. "
    "The model gives a verdict for the whole image and marks the regions it believes were manipulated."
)

with st.spinner("Loading the model… On the first start this takes 1–3 minutes (downloading ~350 MB). "
                "Later images are analysed in a few seconds."):
    model = get_model()

# ------------------------------------------------------------------ step 1: choose an image
st.subheader("1 · Choose an image")
choice = st.radio(
    "Image source",
    [UPLOAD_OPTION, *EXAMPLES.keys()],
    horizontal=True,
    label_visibility="collapsed",
)

image, image_name = None, None

if choice == UPLOAD_OPTION:
    uploaded = st.file_uploader(
        "PNG, JPG, TIFF or BMP. One image at a time.",
        type=["png", "jpg", "jpeg", "tif", "tiff", "bmp"],
    )
    if uploaded is not None:
        try:
            image = ImageOps.exif_transpose(Image.open(uploaded))   # respect phone photo orientation
            image_name = uploaded.name
        except UnidentifiedImageError:
            st.error("This file could not be read as an image. Please upload a PNG, JPG, TIFF or BMP file.")
    else:
        st.info("Upload an image above, or pick one of the examples to see how the app works.")
else:
    image = Image.open(EXAMPLES[choice])
    image_name = EXAMPLES[choice].name
    st.caption(
        "Synthetic fluorescence-style image made for this demo (not from the training data). "
        + ("In the forged version, the bright cluster of cells in the lower centre was copied and pasted near the top left."
           if "forged" in choice else "Nothing was copied in this one.")
    )

# ------------------------------------------------------------------ step 2: result
if image is not None:
    st.subheader("2 · Result")

    with st.spinner("Analysing the image…"):
        start = time.perf_counter()
        result = predict(image, model)
        seconds = time.perf_counter() - start

    if result["is_tampered"]:
        st.error(f"**Tampered.** About {result['forged_area_pct']:.1f} % of the image is marked as forged (shown in yellow).")
    else:
        st.success("**Authentic.** No forged region was found.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Verdict", "Tampered" if result["is_tampered"] else "Authentic")
    m2.metric("Forged area", f"{result['forged_area_pct']:.1f} %")
    m3.metric("Forged pixels (518 × 518)", f"{result['predicted_pixels_518']:,}",
              help=f"An image is called tampered from {MIN_AREA} pixels.")
    m4.metric("Highest pixel probability", f"{result['max_probability']:.2f}",
              help=f"Pixels are marked as forged from {THRESHOLD:.2f}.")

    overlay = make_overlay(result["image"], result["mask"])
    tab_overlay, tab_mask, tab_heatmap = st.tabs(["Overlay", "Mask", "Probability map"])

    with tab_overlay:
        left, right = st.columns(2)
        left.image(result["image"], caption=f"Original: {image_name}")
        right.image(overlay, caption="Predicted forged region (yellow)")
    with tab_mask:
        st.image(result["mask"] * 255, caption="White = pixels marked as forged (after the area rule)")
    with tab_heatmap:
        st.image(make_heatmap(result["probability"]),
                 caption="Raw model confidence before the area rule: dark = authentic, bright = likely forged")

    st.download_button(
        "Download the overlay image",
        data=to_png_bytes(overlay),
        file_name=f"{Path(image_name).stem}_prediction.png",
        mime="image/png",
    )
    st.caption(f"Analysed in {seconds:.1f} s.")

    with st.expander("How to read the result"):
        st.markdown(
            f"""
- **Verdict:** *Tampered* if at least {MIN_AREA} pixels (at 518 × 518) have a forgery probability of {THRESHOLD:.2f} or more.
- **Yellow region:** where the model believes the image was manipulated. In a copy-move forgery both the original
  region and its copy are involved; the model may mark one or both of them.
- **Probability map:** the model's raw confidence for every pixel. Bright spots that are too small to pass the
  area rule are ignored in the verdict.
- **Authentic with bright spots on the map:** the model saw something weakly suspicious, but not enough to flag it.
"""
        )
