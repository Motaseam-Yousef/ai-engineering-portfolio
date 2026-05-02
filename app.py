import os
import io
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

import streamlit as st

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="FashionMNIST Classifier",
    page_icon="👗",
    layout="wide",
)

# ─────────────────────────────────────────────
# CUSTOM CSS — light, airy, suite aesthetic
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,600;0,9..40,700&family=DM+Mono:wght@300;400&display=swap');

:root {
    --bg:        #faf9f7;
    --surface:   #ffffff;
    --surface2:  #f5f3ef;
    --border:    #e5e2db;
    --accent:    #7c5cbf;
    --accent2:   #e891b5;
    --text:      #1a1a1a;
    --muted:     #9e9a94;
    --subtle:    #6b6760;
    --success:   #3a8c5c;
}

html, body, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', system-ui, sans-serif !important;
}

[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] * {
    color: var(--text) !important;
}

h1, h2, h3 {
    font-family: 'DM Sans', system-ui, sans-serif !important;
    font-weight: 700 !important;
    color: var(--text) !important;
}

/* ── Hero ── */
.hero {
    text-align: center;
    padding: 2.5rem 0 1.75rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.hero h1 {
    font-size: 2.8rem;
    font-weight: 700;
    letter-spacing: -0.5px;
    color: var(--text);
    margin: 0;
}
.hero-accent {
    background: linear-gradient(135deg, var(--accent) 0%, var(--accent2) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero p {
    color: var(--muted);
    font-size: 0.72rem;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-top: 0.6rem;
}

/* ── Cards ── */
.card {
    background: var(--surface);
    border: 0.5px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem 1.4rem;
    margin-bottom: 1rem;
}

.card-gradient {
    background: linear-gradient(135deg, #f0ecff 0%, #ffe8f0 100%);
    border: 0.5px solid #e2d8f5;
    border-radius: 12px;
    padding: 1.25rem 1.4rem;
    margin-bottom: 1rem;
}

/* ── Prediction display ── */
.pred-label {
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 2.5px;
    color: #9b87c4;
    margin-bottom: 0.25rem;
}
.pred-top {
    font-size: 1.85rem;
    font-weight: 700;
    color: #3d2d7a;
    line-height: 1.2;
}
.pred-conf {
    font-size: 0.72rem;
    color: #9b87c4;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-top: 0.35rem;
}
.pred-conf strong {
    color: var(--accent);
    font-weight: 600;
}

/* ── Probability bars ── */
.bars-title {
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--subtle);
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 0.75rem;
}
.bar-wrap { margin: 0.4rem 0; }
.bar-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.73rem;
    color: var(--muted);
    margin-bottom: 4px;
}
.bar-label.is-top {
    color: var(--subtle);
    font-weight: 600;
}
.bar-label.is-top .bar-pct { color: var(--accent); }
.bar-outer {
    background: var(--surface2);
    border-radius: 3px;
    height: 6px;
    overflow: hidden;
}
.bar-inner {
    height: 100%;
    border-radius: 3px;
    background: linear-gradient(90deg, var(--accent), var(--accent2));
    transition: width 0.6s ease;
}
.bar-inner.dim {
    background: #d4cfe8;
}

/* ── Tags / pills ── */
.tag {
    display: inline-block;
    background: #f5f3ff;
    border: 0.5px solid #d8cff5;
    border-radius: 20px;
    padding: 0.2rem 0.7rem;
    font-size: 0.7rem;
    color: var(--accent);
    letter-spacing: 0.3px;
    margin: 0.15rem 0.1rem;
}
.tag-neutral {
    display: inline-block;
    background: var(--surface2);
    border: 0.5px solid var(--border);
    border-radius: 20px;
    padding: 0.2rem 0.7rem;
    font-size: 0.7rem;
    color: var(--subtle);
    letter-spacing: 0.3px;
    margin: 0.15rem 0.1rem;
}
.tag-success {
    display: inline-block;
    background: #f0fff6;
    border: 0.5px solid #b6e8cc;
    border-radius: 20px;
    padding: 0.2rem 0.7rem;
    font-size: 0.7rem;
    color: var(--success);
    letter-spacing: 0.3px;
    margin: 0.15rem 0.1rem;
}

/* ── Section labels ── */
.section-label {
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--subtle);
    text-transform: uppercase;
    letter-spacing: 1.5px;
    margin-bottom: 0.75rem;
}

/* ── Streamlit overrides ── */
hr { border-color: var(--border) !important; }

[data-testid="stFileUploader"] {
    background: var(--surface) !important;
    border: 1.5px dashed var(--border) !important;
    border-radius: 10px !important;
}

/* Tabs */
[data-testid="stTabs"] [role="tab"] {
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    color: var(--muted) !important;
    letter-spacing: 0.5px !important;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom-color: var(--accent) !important;
}

/* Buttons */
[data-testid="stButton"] button {
    background: var(--accent) !important;
    color: #ffffff !important;
    border: none !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.75rem !important;
    border-radius: 20px !important;
    padding: 0.4rem 1.2rem !important;
    transition: opacity 0.2s !important;
    letter-spacing: 0.3px !important;
}
[data-testid="stButton"] button:hover {
    opacity: 0.85 !important;
}

/* Selectbox */
[data-testid="stSelectbox"] > div > div {
    background: var(--surface) !important;
    border: 0.5px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
}

/* Text input */
[data-testid="stTextInput"] input {
    background: var(--surface) !important;
    border: 0.5px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-size: 0.82rem !important;
}

/* Success / error / info boxes */
[data-testid="stAlert"] {
    border-radius: 10px !important;
    border: 0.5px solid var(--border) !important;
    font-size: 0.82rem !important;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MODEL DEFINITION  (must match training script)
# ─────────────────────────────────────────────

class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(x + self.block(x))


class FashionCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.stem   = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.stage1 = nn.Sequential(ResBlock(64),  nn.MaxPool2d(2), nn.Dropout2d(0.2))
        self.stage2 = nn.Sequential(nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True), ResBlock(128), nn.MaxPool2d(2), nn.Dropout2d(0.3))
        self.stage3 = nn.Sequential(nn.Conv2d(128, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True), ResBlock(256), nn.MaxPool2d(2), nn.Dropout2d(0.4))
        self.pool   = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.pool(self.stage3(self.stage2(self.stage1(self.stem(x))))))


# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────

CLASSES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
           'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

EMOJIS  = ['👕', '👖', '🧥', '👗', '🧥', '👡', '👔', '👟', '👜', '👢']

TRANSFORM = transforms.Compose([
    transforms.Resize(32),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
])

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────

@st.cache_resource
def load_model(path):
    m = FashionCNN(num_classes=10)
    m.load_state_dict(torch.load(path, map_location=DEVICE))
    m.to(DEVICE)
    m.eval()
    return m


# ─────────────────────────────────────────────
# LOAD TEST SAMPLES FROM FASHIONMNIST
# ─────────────────────────────────────────────

@st.cache_resource
def load_test_samples(n_per_class=5):
    ds = datasets.FashionMNIST(root="./data", train=False, download=True, transform=None)
    samples = {i: [] for i in range(10)}
    for img, label in ds:
        if len(samples[label]) < n_per_class:
            samples[label].append(img)  # PIL image
        if all(len(v) == n_per_class for v in samples.values()):
            break
    return samples


# ─────────────────────────────────────────────
# PREDICT
# ─────────────────────────────────────────────

def predict(model, pil_img):
    tensor = TRANSFORM(pil_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1).squeeze().cpu().numpy()
    top_idx = int(np.argmax(probs))
    return top_idx, probs


# ─────────────────────────────────────────────
# UI — HERO
# ─────────────────────────────────────────────

st.markdown("""
<div class="hero">
    <h1><span class="hero-accent">Fashion</span> Classifier</h1>
    <p>FashionMNIST &nbsp;·&nbsp; Deep Residual CNN &nbsp;·&nbsp; PyTorch</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SIDEBAR — Model loader & class list
# ─────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Model")
    model_path = st.text_input("Model path", value="./model/best_fashion_cnn.pth")

    model = None
    if os.path.exists(model_path):
        model = load_model(model_path)
        st.markdown(f"<div class='tag-success'>✓ Model loaded</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='tag-neutral'>device: {DEVICE}</div>", unsafe_allow_html=True)
        total_params = sum(p.numel() for p in model.parameters())
        st.markdown(f"<div class='tag-neutral'>params: {total_params:,}</div>", unsafe_allow_html=True)
    else:
        st.error("Model file not found.")
        st.info("Train the model first using `fashionmnist_cnn.py`, then set the path above.")

    st.markdown("---")
    st.markdown("### 🗂 Classes")
    for i, (cls, em) in enumerate(zip(CLASSES, EMOJIS)):
        st.markdown(f"<div class='tag'>{em} {cls}</div>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# MAIN — Two columns
# ─────────────────────────────────────────────

col_left, col_right = st.columns([1, 1], gap="large")

# ── LEFT: Image input ──────────────────────────
with col_left:
    st.markdown("<div class='section-label'>🖼 Input Image</div>", unsafe_allow_html=True)

    tab_upload, tab_sample = st.tabs(["Upload", "Test Samples"])

    selected_img = None

    with tab_upload:
        uploaded = st.file_uploader("Drop an image (PNG / JPG)", type=["png", "jpg", "jpeg"])
        if uploaded:
            selected_img = Image.open(uploaded).convert("L")
            st.image(selected_img, caption="Uploaded image", use_container_width=True)

    with tab_sample:
        st.markdown(
            "<div style='font-size:0.8rem; color:#9e9a94; margin-bottom:0.6rem;'>"
            "Pick a class to browse real FashionMNIST test images:</div>",
            unsafe_allow_html=True
        )
        samples = load_test_samples(n_per_class=5)

        class_choice = st.selectbox(
            "Class",
            options=list(range(10)),
            format_func=lambda i: f"{EMOJIS[i]}  {CLASSES[i]}"
        )

        imgs_for_class = samples[class_choice]
        cols = st.columns(5)

        for i, col in enumerate(cols):
            with col:
                col.image(imgs_for_class[i], use_container_width=True)
                if col.button(f"#{i+1}", key=f"s_{i}"):
                    st.session_state["chosen_sample"] = i
                    st.session_state["chosen_class"]  = class_choice

        if "chosen_class" in st.session_state:
            c  = st.session_state["chosen_class"]
            ci = st.session_state.get("chosen_sample", 0)
            selected_img = samples[c][ci]
            st.markdown(
                f"<div class='tag'>{EMOJIS[c]} {CLASSES[c]} &nbsp;#{ci+1}</div>",
                unsafe_allow_html=True
            )


# ── RIGHT: Prediction ─────────────────────────
with col_right:
    st.markdown("<div class='section-label'>🔮 Prediction</div>", unsafe_allow_html=True)

    if model is None:
        st.warning("Load a model from the sidebar first.")
    elif selected_img is None:
        st.info("Select or upload an image from the left panel.")
    else:
        top_idx, probs = predict(model, selected_img)
        confidence     = probs[top_idx] * 100

        # ── Top prediction card ──
        st.markdown(f"""
        <div class="card-gradient">
            <div class="pred-label">Predicted class</div>
            <div class="pred-top">{EMOJIS[top_idx]} {CLASSES[top_idx]}</div>
            <div class="pred-conf">Confidence &nbsp;<strong>{confidence:.1f}%</strong></div>
        </div>
        """, unsafe_allow_html=True)

        # ── All class probabilities ──
        sorted_indices = np.argsort(probs)[::-1]
        bars_html = f"<div class='bars-title'>All class probabilities</div>"

        for idx in sorted_indices:
            p         = probs[idx] * 100
            is_top    = idx == top_idx
            lbl_class = "bar-label is-top" if is_top else "bar-label"
            bar_class = "bar-inner" if is_top else "bar-inner dim"
            pct_span  = f"<span class='bar-pct'>{p:.1f}%</span>"

            bars_html += f"""
            <div class="bar-wrap">
                <div class="{lbl_class}">
                    <span>{EMOJIS[idx]} {CLASSES[idx]}</span>
                    {pct_span}
                </div>
                <div class="bar-outer">
                    <div class="{bar_class}" style="width:{p:.1f}%"></div>
                </div>
            </div>"""

        st.markdown(f"<div class='card'>{bars_html}</div>", unsafe_allow_html=True)

        # ── Normalised input preview ──
        st.markdown(
            "<div style='font-size:0.75rem; font-weight:600; color:#6b6760; "
            "text-transform:uppercase; letter-spacing:1.5px; margin-bottom:0.5rem;'>"
            "Input fed to model</div>",
            unsafe_allow_html=True
        )
        tensor_vis = TRANSFORM(selected_img).permute(1, 2, 0).numpy()
        tensor_vis = (tensor_vis * 0.5 + 0.5).clip(0, 1)
        st.image(tensor_vis, width=120, caption="32×32 normalised")