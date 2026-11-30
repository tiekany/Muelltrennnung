
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path
from datetime import datetime
import json
import uuid
import textwrap


# ============================================================
# 1. GRUNDEINSTELLUNGEN
# ============================================================

st.set_page_config(
    page_title="FOR OUR FUTURE",
    page_icon="♻️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "keras_model.h5"
LABELS_PATH = MODEL_DIR / "labels.txt"

HISTORY_FILE = BASE_DIR / "history.json"
IMAGE_DIR = BASE_DIR / "history_images"

IMAGE_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (224, 224)


# ============================================================
# 2. DESIGN – ORIENTIERT AN DEINER PDF-VORLAGE
# ============================================================

st.markdown("""
<style>

/* Gesamte Seite */

.stApp {
    background-color: #f7f6f1;
    color: #171717;
    font-family: "Comic Sans MS", "Segoe Print", cursive;
}

/* Streamlit-Bereich */

.block-container {
    max-width: 760px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

/* Überschriften */

h1, h2, h3 {
    font-family: "Comic Sans MS", "Segoe Print", cursive !important;
    color: #111111 !important;
    font-weight: 900 !important;
}

/* Handy-ähnlicher Rahmen */

.phone {
    max-width: 560px;
    margin: 0 auto;
    padding: 28px 25px 22px 25px;
    border: 4px solid #111111;
    border-radius: 35px;
    background: #fffefa;
    box-shadow: 5px 6px 0px #222222;
}

/* Kopfbereich */

.header {
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
    margin-bottom: 25px;
    min-height: 55px;
}

.logo-title {
    font-size: 32px;
    font-weight: 1000;
    letter-spacing: 2px;
    text-align: center;
    color: #111111;
}

.profile-icon {
    position: absolute;
    right: 0;
    top: 0;
    width: 42px;
    height: 42px;
    border: 2px solid #111111;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 23px;
}

/* Überschriften im Inhalt */

.section-heading {
    font-size: 22px;
    font-weight: bold;
    text-align: center;
    margin: 25px 0 15px 0;
    letter-spacing: 1px;
}

/* Buttons */

.stButton > button {
    width: 100%;
    min-height: 64px;
    border: 2.5px solid #111111;
    border-radius: 0px;
    background-color: #fffefa;
    color: #111111;
    font-family: "Comic Sans MS", "Segoe Print", cursive;
    font-size: 18px;
    font-weight: bold;
    letter-spacing: 1px;
    box-shadow: 3px 3px 0px #111111;
    transition: 0.15s;
}

.stButton > button:hover {
    background-color: #eeeeea;
    color: #111111;
    border-color: #111111;
    transform: translateY(-2px);
}

/* Suchfeld */

.stTextInput input {
    border: 2px solid #111111;
    border-radius: 0px;
    background-color: white;
    color: black;
    font-family: "Comic Sans MS", cursive;
}

/* Bilder */

.stImage img {
    border: 2px solid #111111;
    border-radius: 0px;
    object-fit: cover;
}

/* Info-Tabelle */

.info-row {
    border: 2px solid #111111;
    padding: 12px;
    margin-top: -2px;
    font-size: 15px;
    background: white;
    font-family: "Comic Sans MS", cursive;
}

.info-label {
    font-weight: bold;
    display: block;
    margin-bottom: 4px;
}

.status-row {
    border: 2px solid #111111;
    padding: 13px;
    margin-top: -2px;
    text-align: center;
    background-color: #a9d6a5;
    color: #102b12;
    font-weight: bold;
    font-size: 16px;
}

/* Fußbereich */

.footer {
    border-top: 2px solid #111111;
    margin-top: 30px;
    padding-top: 15px;
    display: flex;
    justify-content: space-between;
    align-items: center;
}

.tu-es {
    color: #d72e2e;
    font-weight: 1000;
    font-size: 26px;
    line-height: 0.85;
    text-align: center;
    letter-spacing: 1px;
}

.school-name {
    font-size: 10px;
    font-weight: bold;
    text-align: center;
    letter-spacing: 1px;
}

.compass {
    font-size: 35px;
}

/* Zurück-Button */

.back-label {
    font-size: 18px;
    font-weight: bold;
    margin-bottom: 12px;
}

/* Hinweis */

.hint {
    font-size: 13px;
    color: #555555;
    text-align: center;
}

/* Sidebar und Standard-Menü ausblenden */

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. SESSION STATE
# ============================================================

if "page" not in st.session_state:
    st.session_state.page = "start"

if "selected_item" not in st.session_state:
    st.session_state.selected_item = None

if "search_query" not in st.session_state:
    st.session_state.search_query = ""


def navigate(page):
    st.session_state.page = page
    st.rerun()


# ============================================================
# 4. HEADER UND FOOTER
# ============================================================

def show_header():
    st.markdown("""
    <div class="header">
        <div class="logo-title">FOR OUR FUTURE</div>
        <div class="profile-icon">♙</div>
    </div>
    """, unsafe_allow_html=True)


def show_footer():
    st.markdown("""
    <div class="footer">
        <div class="tu-es">TU<br>ES</div>
        <div class="school-name">
            KATHARINEUM<br>
            ZU LÜBECK
        </div>
        <div class="compass">✥</div>
    </div>
    """, unsafe_allow_html=True)


def open_phone():
    st.markdown('<div class="phone">', unsafe_allow_html=True)
    show_header()


def close_phone():
    show_footer()
    st.markdown('</div>', unsafe_allow_html=True)


# ============================================================
# 5. MODELL UND LABELS LADEN
# ============================================================

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None

    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


def load_labels():
    if not LABELS_PATH.exists():
        return []

    with open(LABELS_PATH, "r", encoding="utf-8") as file:
        raw_labels = file.readlines()

    labels = []

    for line in raw_labels:
        line = line.strip()

        if not line:
            continue

        # Teachable Machine schreibt Labels häufig als:
        # 0 Plastikmüll
        # 1 Papiermüll
        parts = line.split(" ", 1)

        if len(parts) == 2 and parts[0].isdigit():
            labels.append(parts[1].strip())
        else:
            labels.append(line)

    return labels


# ============================================================
# 6. BILDER VORBEREITEN UND ERKENNEN
# ============================================================

def prepare_image(image):
    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)

    image_array = np.asarray(image, dtype=np.float32)

    # Teachable Machine erwartet Werte zwischen -1 und +1
    image_array = (image_array / 127.5) - 1

    image_array = np.expand_dims(image_array, axis=0)

    return image_array


def predict_image(image):
    model = load_model()
    labels = load_labels()

    if model is None:
        raise FileNotFoundError(
            "Das Modell wurde nicht gefunden. "
            "Bitte lege keras_model.h5 im Ordner model ab."
        )

    if not labels:
        raise FileNotFoundError(
            "Die Datei labels.txt wurde nicht gefunden "
            "oder enthält keine Klassen."
        )

    processed_image = prepare_image(image)

    prediction = model.predict(
        processed_image,
        verbose=0
    )

    prediction = prediction[0]

    predicted_index = int(np.argmax(prediction))
    confidence = float(prediction[predicted_index])

    if predicted_index >= len(labels):
        raise ValueError(
            "Die Anzahl der Modell-Ausgaben stimmt nicht "
            "mit den Labels überein."
        )

    predicted_label = labels[predicted_index]

    return predicted_label, confidence


# ============================================================
# 7. ENTSORGUNGSHINWEISE
# ============================================================

DISPOSAL_INFO = {
    "Plastikmüll": {
        "ort": "Gelbe Tonne / Gelber Sack",
        "hinweis": "Verpackungen möglichst restentleert entsorgen."
    },
    "Papiermüll": {
        "ort": "Blaue Papiertonne",
        "hinweis": "Papier und Karton möglichst trocken entsorgen."
    },
    "Restmüll": {
        "ort": "Graue Restmülltonne",
        "hinweis": "Nicht recycelbare Abfälle gehören in den Restmüll."
    },
    "Biomüll": {
        "ort": "Biotonne",
        "hinweis": "Organische Abfälle möglichst ohne Plastik entsorgen."
    },
    "Dosen+Glas": {
        "ort": "Glascontainer / Wertstoffsammlung",
        "hinweis": "Glas und Dosen bitte nach den örtlichen Vorgaben trennen."
    }
}


def get_disposal_info(label):
    for key, value in DISPOSAL_INFO.items():
        if key.lower() in label.lower():
            return value

    return {
        "ort": "Bitte örtliche Entsorgungshinweise prüfen",
        "hinweis": "Die Kategorie wurde durch das Modell erkannt."
    }


# ============================================================
# 8. LOKALEN VERLAUF SPEICHERN
# ============================================================

def load_history():
    if not HISTORY_FILE.exists():
        return []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, list):
            return data

        return []

    except (json.JSONDecodeError, OSError):
        return []


def save_history(history):
    temporary_file = HISTORY_FILE.with_suffix(".tmp")

    with open(temporary_file, "w", encoding="utf-8") as file:
        json.dump(
            history,
            file,
            ensure_ascii=False,
            indent=4
        )

    temporary_file.replace(HISTORY_FILE)


def save_detection(image, label, confidence, filename):
    item_id = str(uuid.uuid4())

    timestamp = datetime.now().strftime("%d.%m.%Y %H:%M")

    image_filename = f"{item_id}.jpg"
    image_path = IMAGE_DIR / image_filename

    image.convert("RGB").save(
        image_path,
        format="JPEG",
        quality=90
    )

    info = get_disposal_info(label)

    item = {
        "id": item_id,
        "date": timestamp,
        "label": label,
        "confidence": confidence,
        "image": image_filename,
        "original_name": filename,
        "ort": info["ort"],
        "hinweis": info["hinweis"],
        "notiz": ""
    }

    history = load_history()
    history.insert(0, item)

    save_history(history)

    return item


def get_image_path(item):
    return IMAGE_DIR / item["image"]


# ============================================================
# 9. BILDRASTER
# ============================================================

def show_image_grid(items, empty_message):
    if not items:
        st.info(empty_message)
        return

    # Drei Spalten wie in deiner PDF
    columns = st.columns(3)

    for index, item in enumerate(items):
        with columns[index % 3]:

            image_path = get_image_path(item)

            if image_path.exists():
                st.image(
                    str(image_path),
                    use_container_width=True
                )
            else:
                st.write("Bild nicht gefunden")

            st.caption(item["label"])

            if st.button(
                "ANSCHAUEN",
                key=f"open_{item['id']}",
                use_container_width=True
            ):
                st.session_state.selected_item = item["id"]
                navigate("detail")


# ============================================================
# 10. STARTSEITE
# ============================================================

def show_start_page():
    open_phone()

    st.markdown(
        '<div class="section-heading">WILLKOMMEN!</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<p class="hint">Gemeinsam für eine nachhaltigere Zukunft.</p>',
        unsafe_allow_html=True
    )

    st.write("")

    if st.button("📷  FOTO HOCHLADEN", key="start_upload"):
        navigate("recognize")

    st.write("")

    if st.button("⌕  MÜLLART SUCHEN", key="start_search"):
        navigate("search")

    st.markdown(
        '<div class="section-heading">LETZTE ERKENNUNGEN</div>',
        unsafe_allow_html=True
    )

    history = load_history()

    show_image_grid(
        history[:6],
        "Hier erscheinen deine zuletzt erkannten Abfälle."
    )

    if len(history) > 6:
        if st.button("GESAMTEN VERLAUF ANZEIGEN"):
            navigate("search")

    close_phone()


# ============================================================
# 11. ERKENNUNGSSEITE – KAMERA UND UPLOAD
# ============================================================

def show_recognition_page():
    open_phone()

    if st.button("← ZURÜCK", key="recognize_back"):
        navigate("start")

    st.markdown(
        '<div class="section-heading">FOTO HOCHLADEN</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Fotografiere einen Gegenstand oder lade ein Bild hoch, "
        "um seine Müllkategorie zu erkennen."
    )

    st.markdown("**Foto mit der Kamera aufnehmen**")

    camera_image = st.camera_input(
        "Kamera öffnen",
        key="camera"
    )

    st.markdown("**Oder Bilder auswählen**")

    uploaded_files = st.file_uploader(
        "Bilder hochladen",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        key="upload"
    )

    images_to_process = []

    if camera_image is not None:
        images_to_process.append(
            ("Kamerafoto", camera_image)
        )

    if uploaded_files:
        for uploaded_file in uploaded_files:
            images_to_process.append(
                (uploaded_file.name, uploaded_file)
            )

    if images_to_process:
        st.divider()

        st.markdown(
            '<div class="section-heading">ERKENNUNG</div>',
            unsafe_allow_html=True
        )

        if st.button(
            "MÜLLART ERKENNEN",
            key="recognize_button"
        ):

            try:
                with st.spinner("Das Bild wird analysiert ..."):

                    for filename, uploaded_file in images_to_process:
                        uploaded_file.seek(0)

                        image = Image.open(uploaded_file).convert("RGB")

                        label, confidence = predict_image(image)

                        item = save_detection(
                            image,
                            label,
                            confidence,
                            filename
                        )

                        st.session_state.selected_item = item["id"]

                navigate("detail")

            except Exception as error:
                st.error(f"Die Erkennung ist fehlgeschlagen: {error}")

    st.markdown(
        '<p class="hint">Hinweis: Jedes Bild wird einzeln klassifiziert. '
        'Mehrere Gegenstände auf einem Bild können nicht zuverlässig '
        'als einzelne Materialien erkannt werden.</p>',
        unsafe_allow_html=True
    )

    close_phone()


# ============================================================
# 12. SUCHSEITE
# ============================================================

def show_search_page():
    open_phone()

    if st.button("← ZURÜCK", key="search_back"):
        navigate("start")

    search_value = st.text_input(
        "Suchbegriff",
        placeholder="(z.B.:) Plastik",
        key="search_field"
    )

    history = load_history()

    if search_value.strip():
        filtered_items = [
            item for item in history
            if search_value.lower() in item["label"].lower()
            or search_value.lower() in item.get("original_name", "").lower()
        ]

        heading = f'ERGEBNISSE FÜR „{search_value.upper()}“'

    else:
        filtered_items = history
        heading = "ALLE ERKENNUNGEN"

    st.markdown(
        f'<div class="section-heading">{heading}</div>',
        unsafe_allow_html=True
    )

    show_image_grid(
        filtered_items,
        "Keine passenden Erkennungen gefunden. "
        "Lade zuerst ein Bild hoch oder probiere einen anderen Suchbegriff."
    )

    close_phone()


# ============================================================
# 13. DETAILSEITE
# ============================================================

def show_detail_page():
    open_phone()

    if st.button("← ZURÜCK", key="detail_back"):
        navigate("search")

    history = load_history()

    selected_id = st.session_state.selected_item

    item = next(
        (
            entry for entry in history
            if entry["id"] == selected_id
        ),
        None
    )

    if item is None:
        st.warning("Diese Erkennung konnte nicht gefunden werden.")

        if st.button("ZUR STARTSEITE"):
            navigate("start")

        close_phone()
        return

    st.markdown(
        '<div class="section-heading">DETAILANSICHT</div>',
        unsafe_allow_html=True
    )

    image_path = get_image_path(item)

    if image_path.exists():
        image = Image.open(image_path)

        st.image(
            image,
            use_container_width=True
        )

    st.write("")

    st.markdown(
        f"""
        <div class="info-row">
            <span class="info-label">ERKANNT AM:</span>
            {item["date"]}
        </div>

        <div class="info-row">
            <span class="info-label">MÜLLKATEGORIE:</span>
            {item["label"]}
        </div>

        <div class="info-row">
            <span class="info-label">ERKENNUNGSSICHERHEIT:</span>
            {item["confidence"] * 100:.1f} %
        </div>

        <div class="info-row">
            <span class="info-label">ENTSORGUNGSORT:</span>
            {item["ort"]}
        </div>

        <div class="info-row">
            <span class="info-label">HINWEIS:</span>
            {item["hinweis"]}
        </div>

        <div class="info-row">
            <span class="info-label">DATEINAME:</span>
            {item.get("original_name", "Unbekannt")}
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    st.markdown(
        """
        <div class="status-row">
            MÜLLKATEGORIE ZUGEORDNET ✓
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    if st.button("ZUR STARTSEITE", key="detail_home"):
        navigate("start")

    close_phone()


# ============================================================
# 14. SEITENNAVIGATION
# ============================================================

if st.session_state.page == "start":
    show_start_page()

elif st.session_state.page == "recognize":
    show_recognition_page()

elif st.session_state.page == "search":
    show_search_page()

elif st.session_state.page == "detail":
    show_detail_page()
