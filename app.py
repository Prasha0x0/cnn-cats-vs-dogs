"""Streamlit upload-and-classify UI for the trained ResNet18."""
import io
import json
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError
from torch import nn
from torchvision import models
from torchvision.transforms import v2

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "outputs" / "resnet18.pt"
METRICS = ROOT / "outputs" / "metrics.json"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CLASSES = ["Cat", "Dog"]
MAX_BYTES = 10 * 1024 * 1024

st.set_page_config(page_title="Cat or Dog? · CNN Classifier", page_icon="🐾", layout="centered")

st.markdown("""
<style>
    .block-container { max-width: 780px; padding-top: 3rem; }
    .stApp { background: radial-gradient(circle at top right, #17233d 0%, #0c1425 48%, #080e1a 100%); }
    .hero {text-align: center; padding: 0.5rem 0 1rem;}
    .eyebrow { color: #a5b4fc; letter-spacing: .22em; font-size: .73rem; font-weight: 800; }
    .hero h1 {font-size: clamp(2.7rem, 7vw, 4.5rem); color: #f8fafc; margin: .5rem 0;}
    .hero p {color: #a9b7ca; font-size: 1.02rem; }
    .result {background: #17233b; border: 1px solid #344766; border-radius: 18px;
             padding: 1.35rem; text-align: center; margin: 1.2rem 0;}
    .result-label {font-size: .8rem; letter-spacing: .16em; color: #a5b4fc; text-transform: uppercase;}
    .result-name {font-size: 2.7rem; font-weight: 800; color: #f8fafc; margin: .3rem 0;}
    .result-confidence {font-size: 1.15rem; color: #a7f3d0; }
    [data-testid="stFileUploader"] {border: 1px dashed #607396; border-radius: 18px; padding: .5rem;}
    [data-testid="stImage"] img {border-radius: 16px;}
</style>
""", unsafe_allow_html=True)


def input_size():
    if METRICS.exists():
        try:
            size = int(json.loads(METRICS.read_text())["img_size"])
            if 32 <= size <= 1024:
                return size
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            pass
    return 96


@st.cache_resource(show_spinner="Loading ResNet18 model…")
def get_model(weights_path, modified_time):
    # modified_time invalidates Streamlit's cache if the weight file changes.
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    try:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    except Exception as exc:
        raise RuntimeError("Could not load the ResNet18 weights. Confirm outputs/resnet18.pt is valid.") from exc
    model.eval()
    return model


def classify(image, model, size):
    # Match training's validation/test transform: resize to SIDE, center crop, normalize.
    side = int(size * 1.15)
    transform = v2.Compose([
        v2.Resize((side, side)),
        v2.CenterCrop(size),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(MEAN, STD),
    ])
    tensor = transform(image).unsqueeze(0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    index = int(torch.argmax(probabilities))
    return CLASSES[index], float(probabilities[index]), probabilities.tolist()


st.markdown("""
<div class="hero">
  <div class="eyebrow">🐾 &nbsp; COMPUTER VISION PROJECT</div>
  <h1>Cat or Dog?</h1>
  <p>Upload a pet photo and let the CNN figure out who's in the picture.</p>
</div>
""", unsafe_allow_html=True)

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"], help="JPG, PNG or WEBP · Max 10 MB")

if uploaded is None:
    st.info("👆 Upload a cat or dog photo to get started.")
else:
    if uploaded.size > MAX_BYTES:
        st.error("Image is too large. Please use a file smaller than 10 MB.")
        st.stop()

    try:
        # Read once, preserve original for preview, and convert to RGB for the CNN.
        image = Image.open(io.BytesIO(uploaded.getvalue()))
        image.load()
        image = image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        st.error("That file isn't a readable image. Please try another JPG, PNG, or WEBP.")
        st.stop()

    st.image(image, caption=uploaded.name, use_container_width=True)

    if not WEIGHTS.is_file():
        st.warning("Your trained model is missing: `outputs/resnet18.pt`. Copy the saved weights from your training run into that path to enable predictions.")
        st.stop()

    try:
        model = get_model(str(WEIGHTS), WEIGHTS.stat().st_mtime_ns)
    except RuntimeError as error:
        st.error(str(error))
        st.stop()

    if st.button("✨ Classify Image", type="primary", use_container_width=True):
        label, confidence, probabilities = classify(image, model, input_size())
        emoji = "🐱" if label == "Cat" else "🐶"
        st.markdown(
            f'<div class="result"><div class="result-label">Model Prediction</div>'
            f'<div class="result-name">{emoji} {label}</div>'
            f'<div class="result-confidence">{confidence:.1%} confidence</div></div>',
            unsafe_allow_html=True,
        )
        st.write("**Prediction probabilities**")
        st.write(f"🐱 Cat — {probabilities[0]:.1%}")
        st.progress(float(probabilities[0]))
        st.write(f"🐶 Dog — {probabilities[1]:.1%}")
        st.progress(float(probabilities[1]))
        st.caption("These are model probabilities, not a guarantee that the prediction is correct.")

st.markdown("---")
st.caption("Powered by PyTorch · ResNet18 transfer learning · Images are processed locally")
