import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageFilter
from pathlib import Path
from datetime import datetime
import json
import uuid
import html


# ============================================================
# 1. GRUNDEINSTELLUNGEN
# ============================================================

st.set_page_config(
    page_title="FOR OUR FUTURE",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "model"
ASSET_DIR = BASE_DIR / "assets"
IMAGE_DIR = BASE_DIR / "history_images"

MODEL_DIR.mkdir(exist_ok=True)
ASSET_DIR.mkdir(exist_ok=True)
IMAGE_DIR.mkdir(exist_ok=True)

# Die App erkennt beide möglichen Modell-Dateinamen.
MODEL_CANDIDATES = [
    MODEL_DIR / "keras_model.h5",
    MODEL_DIR / "keras_model(3).h5",
    BASE_DIR / "keras_model.h5",
    BASE_DIR / "keras_model(3).h5"
]

MODEL_PATH = next(
    (path for path in MODEL_CANDIDATES if path.exists()),
    MODEL_DIR / "keras_model.h5"
)

LABELS_PATHS = [
    BASE_DIR / "labels.txt",
    MODEL_DIR / "labels.txt",
    ASSET_DIR / "labels.txt"
]

LOGO_PATH = ASSET_DIR / "tu_es_logo.jpeg"
BIN_IMAGE_PATH = ASSET_DIR / "muelltonne.jpeg"
HISTORY_FILE = BASE_DIR / "history.json"

IMAGE_SIZE = (224, 224)
EXPECTED_CLASSES = 5


# ============================================================
# 2. DESIGN
# ============================================================

BACKGROUND = "#FFFBF1"
RED = "#9B2421"
LIGHT_RED = "#F5E9E3"
GREEN = "#6F8F68"

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Patrick+Hand&display=swap');

    html, body, [class*="css"] {
        background-color: #FFFBF1;
        color: #9B2421;
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background-color: #FFFBF1;
    }

    #MainMenu, footer, header {
        visibility: hidden;
    }

    .block-container {
        max-width: 1050px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    h1, h2, h3, h4 {
        font-family: 'Patrick Hand', cursive !important;
        color: #9B2421 !important;
        font-weight: 400 !important;
    }

    p, label, span, div {
        color: #9B2421;
    }

    .main-title {
        font-family: 'Patrick Hand', cursive;
        color: #9B2421;
        font-size: clamp(2.5rem, 6vw, 4.5rem);
        text-align: center;
        letter-spacing: 2px;
        margin-top: 0;
        margin-bottom: 1.5rem;
    }

    .section-title {
        font-family: 'Patrick Hand', cursive;
        color: #9B2421;
        font-size: 2rem;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }

    .stButton > button {
        background-color: transparent !important;
        color: #9B2421 !important;
        border: 2px solid #9B2421 !important;
        border-radius: 0;
        padding: 0.65rem 1.5rem;
        font-family: 'Patrick Hand', cursive;
        font-size: 1.35rem;
        width: 100%;
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        background-color: #F5E9E3 !important;
        color: #9B2421 !important;
        border: 2px solid #9B2421 !important;
    }

    .stTextInput input,
    .stTextArea textarea {
        background-color: #FFFFFF;
        border: 1.5px solid #9B2421;
        border-radius: 0;
        color: #9B2421;
    }

    [data-testid="stFileUploader"] {
        background-color: #FFFFFF;
        border: 1.5px dashed #9B2421;
        border-radius: 0;
        padding: 1rem;
    }

    [data-testid="stCameraInput"] {
        border: 1.5px solid #9B2421;
        border-radius: 0;
    }

    [data-testid="stImage"] img {
        border: none !important;
        box-shadow: none !important;
    }

    .info-box {
        background-color: #F5E9E3;
        padding: 1rem;
        border-left: 4px solid #9B2421;
        margin: 0.5rem 0 1rem 0;
    }

    .detail-row {
        background-color: #F5E9E3;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #9B2421;
    }

    .detail-label {
        font-family: 'Patrick Hand', cursive;
        font-size: 1.25rem;
        font-weight: 400;
        color: #9B2421;
    }

    .detail-value {
        font-family: 'DM Sans', sans-serif;
        font-size: 1rem;
        color: #9B2421;
        margin-top: 0.25rem;
    }

    .success-row {
        background-color: #E7EFE3;
        padding: 1rem;
        margin-top: 0.75rem;
        border-left: 4px solid #6F8F68;
    }

    .delete-warning {
        background-color: #F5E9E3;
        padding: 0.8rem;
        border-left: 4px solid #9B2421;
        margin: 0.5rem 0;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 3. SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "page": "home",
    "selected_id": None,
    "history": None,
    "pending_delete_id": None,
    "upload_results": None
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# 4. MODELL-KOMPATIBILITÄT
# ============================================================

class CompatibleDepthwiseConv2D(tf.keras.layers.DepthwiseConv2D):
    """
    Kompatibilitätsklasse für DepthwiseConv2D-Layer,
    deren gespeicherte Konfiguration zusätzlich 'groups'
    enthält.

    Das hochgeladene Modell verwendet groups=1.
    """

    def __init__(self, *args, groups=1, **kwargs):
        if groups != 1:
            raise ValueError(
                "Dieses Modell benötigt groups=1 bei "
                "DepthwiseConv2D."
            )

        super().__init__(*args, **kwargs)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        searched = "\n".join(
            str(path) for path in MODEL_CANDIDATES
        )

        raise FileNotFoundError(
            "Die Modelldatei wurde nicht gefunden.\n"
            "Gesuchte Speicherorte:\n" + searched
        )

    custom_objects = {
        "DepthwiseConv2D": CompatibleDepthwiseConv2D,
        "CompatibleDepthwiseConv2D": CompatibleDepthwiseConv2D
    }

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False,
        custom_objects=custom_objects
    )

    return model


# ============================================================
# 5. LABELS LADEN
# ============================================================

def load_labels():
    labels_path = next(
        (
            path for path in LABELS_PATHS
            if path.exists() and path.is_file()
        ),
        None
    )

    if labels_path is None:
        searched = "\n".join(
            str(path) for path in LABELS_PATHS
        )

        raise FileNotFoundError(
            "Die Datei labels.txt wurde nicht gefunden.\n"
            "Gesuchte Speicherorte:\n" + searched
        )

    labels = []

    with open(
        labels_path,
        "r",
        encoding="utf-8-sig"
    ) as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            parts = line.split(maxsplit=1)

            # Teachable-Machine-Format:
            # 0 Plastik
            # 1 Papier
            if len(parts) == 2 and parts[0].isdigit():
                labels.append(parts[1].strip())
            else:
                labels.append(line)

    if not labels:
        raise ValueError(
            "Die Datei labels.txt enthält keine gültigen Labels."
        )

    if len(labels) != EXPECTED_CLASSES:
        raise ValueError(
            f"Das Modell erwartet {EXPECTED_CLASSES} Klassen. "
            f"In labels.txt wurden aber {len(labels)} Labels gefunden."
        )

    return labels

if __name__ == "__main__":
    main()
