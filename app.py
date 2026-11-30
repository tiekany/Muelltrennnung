
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path
from datetime import datetime
import json
import uuid
import html


# =========================================================
# EINSTELLUNGEN
# =========================================================

st.set_page_config(
    page_title="FOR OUR FUTURE",
    page_icon="🌱",
    layout="centered",
    initial_sidebar_state="collapsed"
)

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model" / "keras_model.h5"
LABEL_PATH = BASE / "model" / "labels.txt"
HISTORY_PATH = BASE / "history.json"
IMAGE_DIR = BASE / "history_images"

IMAGE_DIR.mkdir(exist_ok=True)
(BASE / "model").mkdir(exist_ok=True)

IMAGE_SIZE = 224


# =========================================================
# DESIGN: FESTE SMARTPHONE-ANSICHT
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Patrick+Hand&display=swap');

:root {
    --paper: #fffefa;
    --background: #f3f1e9;
    --ink: #171717;
    --green: #b7d9ad;
    --red: #d72d32;
}

.stApp {
    background: var(--background);
    color: var(--ink);
    font-family: 'Patrick Hand', cursive;
}

#MainMenu, footer, header {
    visibility: hidden;
}

.block-container {
    max-width: 720px !important;
    padding: 18px 8px 40px !important;
}

.phone {
    width: min(100%, 430px);
    min-height: 790px;
    margin: 0 auto;
    background: var(--paper);
    border: 4px solid var(--ink);
    border-radius: 38px;
    padding: 27px 24px 20px;
    box-shadow: 5px 6px 0 var(--ink);
    box-sizing: border-box;
}

.topbar {
    display: grid;
    grid-template-columns: 1fr 44px;
    align-items: center;
    min-height: 48px;
    margin-bottom: 30px;
}

.brand {
    font-family: 'Patrick Hand', cursive;
    font-size: 34px;
    line-height: 1;
    font-weight: bold;
    letter-spacing: 1.5px;
    text-align: center;
    white-space: nowrap;
}

.profile {
    width: 40px;
    height: 40px;
    border: 2px solid var(--ink);
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 25px;
}

.heading {
    font-family: 'Patrick Hand', cursive;
    font-size: 23px;
    font-weight: bold;
    text-align: center;
    margin: 25px 0 17px;
    letter-spacing: .8px;
}

.action {
    width: 100%;
    min-height: 70px;
    border: 2px solid var(--ink);
    background: white;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 18px;
    font-size: 21px;
    font-weight: bold;
    margin: 0 0 18px;
}

.action-icon {
    font-size: 29px;
}

.gallery {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 11px;
}

.tile {
    aspect-ratio: 1 / 1;
    border: 2px solid var(--ink);
    background: #f3f1e9;
    overflow: hidden;
}

.tile img {
    width: 100%;
    height: 100%;
    object-fit: cover;
}

.searchbox {
    width: 100%;
    height: 48px;
    border: 2px solid var(--ink);
    background: white;
    padding: 9px 12px;
    font-size: 19px;
    box-sizing: border-box;
}

.detail-image {
    width: 100%;
    aspect-ratio: 1 / 1;
    object-fit: cover;
    border: 3px solid var(--ink);
}

.info {
    border: 2px solid var(--ink);
    margin-top: -2px;
    padding: 11px 12px;
    background: white;
    font-size: 17px;
    line-height: 1.25;
}

.info b {
    display: block;
    font-size: 15px;
    margin-bottom: 4px;
}

.status {
    border: 2px solid var(--ink);
    margin-top: -2px;
    padding: 13px 8px;
    text-align: center;
    background: var(--green);
    font-size: 18px;
    font-weight: bold;
}

.footer-brand {
    display: grid;
    grid-template-columns: 60px 1fr 50px;
    align-items: center;
    border-top: 2px solid var(--ink);
    margin-top: 30px;
    padding-top: 14px;
}

.tues {
    color: var(--red);
    font-size: 27px;
    font-weight: bold;
    line-height: .8;
    text-align: center;
}

.school {
    font-size: 12px;
    font-weight: bold;
    letter-spacing: .7px;
    text-align: center;
}

.compass {
    font-size: 38px;
    text-align: center;
}

.small-note {
    text-align: center;
    color: #555;
    font-size: 14px;
    margin-top: 12px;
}

/* Streamlit-Buttons */
.stButton > button {
    border: 2px solid var(--ink);
    border-radius: 0;
    background: white;
    color: var(--ink);
    font-family: 'Patrick Hand', cursive;
    font-size: 18px;
    font-weight: bold;
    min-height: 48px;
    box-shadow: 2px 2px 0 var(--ink);
}

.stButton > button:hover {
    background: #eeeee7;
    color: var(--ink);
    border-color: var(--ink);
}

.stTextInput input {
    border: 2px solid var(--ink);
    border-radius: 0;
    background: white;
    font-family: 'Patrick Hand', cursive;
    font-size: 18px;
}

div[data-testid="stFileUploader"] {
    border: 2px solid var(--ink);
    background: white;
    padding: 10px;
}

div[data-testid="stCameraInput"] {
    border: 2px solid var(--ink);
    padding: 8px;
    background: white;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# NAVIGATION
# =========================================================

if "page" not in st.session_state:
    st.session_state.page = "home"

if "selected" not in st.session_state:
    st.session_state.selected = None


def go(page):
    st.session_state.page = page
    st.rerun()


def safe(value):
    return html.escape(str(value))


# =========================================================
# HEADER UND FOOTER
# =========================================================

def header():
    st.markdown("""
    <div class="topbar">
        <div class="brand">FOR OUR FUTURE</div>
        <div class="profile">♙</div>
    </div>
    """, unsafe_allow_html=True)


def footer():
    st.markdown("""
    <div class="footer-brand">
        <div class="tues">TU<br>ES</div>
        <div class="school">KATHARINEUM<br>ZU LÜBECK</div>
        <div class="compass">✥</div>
    </div>
    """, unsafe_allow_html=True)


def start_phone():
    st.markdown('<div class="phone">', unsafe_allow_html=True)
    header()


def end_phone():
    footer()
    st.markdown('</div>', unsafe_allow_html=True)


def heading(text):
    st.markdown(
        f'<div class="heading">{safe(text)}</div>',
        unsafe_allow_html=True
    )


# =========================================================
# MODELL LADEN
# =========================================================

@st.cache_resource
def get_model():
    if not MODEL_PATH.exists():
        return None
    return tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )


def get_labels():
    if not LABEL_PATH.exists():
        return []

    labels = []

    for line in LABEL_PATH.read_text(
        encoding="utf-8"
    ).splitlines():

        line = line.strip()

        if not line:
            continue

        parts = line.split(maxsplit=1)

        if len(parts) == 2 and parts[0].isdigit():
            labels.append(parts[1])
        else:
            labels.append(line)

    return labels


def recognize(image):
    model = get_model()
    labels = get_labels()

    if model is None:
        raise FileNotFoundError(
            "keras_model.h5 fehlt im Ordner model."
        )

    if not labels:
        raise FileNotFoundError(
            "labels.txt fehlt oder ist leer."
        )

    image = image.convert("RGB")
    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR
    )

    array = np.asarray(image, dtype=np.float32)
    array = (array / 127.5) - 1
    array = np.expand_dims(array, axis=0)

    result = model.predict(array, verbose=0)[0]

    index = int(np.argmax(result))

    if index >= len(labels):
        raise ValueError("Modell-Ausgaben und Labels passen nicht zusammen.")

    return labels[index], float(result[index])


# =========================================================
# VERLAUF
# =========================================================

def read_history():
    if not HISTORY_PATH.exists():
        return []

    try:
        data = json.loads(
            HISTORY_PATH.read_text(encoding="utf-8")
        )
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError):
        return []


def write_history(data):
    temporary = HISTORY_PATH.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    temporary.replace(HISTORY_PATH)


def add_history(image, label, confidence, filename):
    identifier = str(uuid.uuid4())
    image_name = identifier + ".jpg"

    image.convert("RGB").save(
        IMAGE_DIR / image_name,
        "JPEG",
        quality=90
    )

    hints = {
        "Plastikmüll": "Gelbe Tonne / Gelber Sack",
        "Papiermüll": "Blaue Papiertonne",
        "Restmüll": "Graue Restmülltonne",
        "Biomüll": "Biotonne",
        "Dosen+Glas": "Wertstoffsammlung / Glascontainer"
    }

    entry = {
        "id": identifier,
        "image": image_name,
        "label": label,
        "confidence": confidence,
        "date": datetime.now().strftime("%d.%m.%Y %H:%M"),
        "filename": filename,
        "location": hints.get(
            label,
            "Örtliche Entsorgungshinweise prüfen"
        )
    }

    history = read_history()
    history.insert(0, entry)
    write_history(history)

    return entry


def image_path(entry):
    return IMAGE_DIR / entry["image"]


# =========================================================
# BILDERGALERIE
# =========================================================

def gallery(entries, key_prefix):
    if not entries:
        st.markdown(
            '<p class="small-note">Noch keine Bilder vorhanden.</p>',
            unsafe_allow_html=True
        )
        return

    columns = st.columns(3)

    for index, entry in enumerate(entries):
        with columns[index % 3]:
            path = image_path(entry)

            if path.exists():
                st.image(
                    str(path),
                    use_container_width=True
                )

            st.caption(entry["label"])

            if st.button(
                "ÖFFNEN",
                key=f"{key_prefix}_{entry['id']}",
                use_container_width=True
            ):
                st.session_state.selected = entry["id"]
                go("detail")


# =========================================================
# STARTSEITE – ENTSPRICHT ABBILDUNG 1
# =========================================================

def home_page():
    start_phone()

    heading("WILLKOMMEN")

    if st.button(
        "⇧   FOTO HOCHLADEN",
        key="home_upload",
        use_container_width=True
    ):
        go("upload")

    if st.button(
        "⌕   MÜLLART SUCHEN",
        key="home_search",
        use_container_width=True
    ):
        go("search")

    heading("LETZTE ERKENNUNGEN")

    gallery(read_history()[:6], "home")

    end_phone()


# =========================================================
# FOTO HOCHLADEN
# =========================================================

def upload_page():
    start_phone()

    if st.button("← ZURÜCK", key="upload_back"):
        go("home")

    heading("FOTO HOCHLADEN")

    st.markdown(
        '<p class="small-note">Fotografiere einen Gegenstand '
        'oder wähle ein Bild aus.</p>',
        unsafe_allow_html=True
    )

    camera = st.camera_input(
        "Kamera öffnen",
        key="camera"
    )

    uploads = st.file_uploader(
        "Bilder auswählen",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True
    )

    selected_images = []

    if camera is not None:
        selected_images.append(("Kamerafoto", camera))

    if uploads:
        selected_images.extend(
            (file.name, file) for file in uploads
        )

    if selected_images:
        st.write("")

        if st.button(
            "MÜLLART ERKENNEN",
            key="do_recognition",
            use_container_width=True
        ):
            try:
                results = []

                with st.spinner("Bilder werden analysiert ..."):
                    for filename, file in selected_images:
                        file.seek(0)
                        image = Image.open(file).convert("RGB")

                        label, confidence = recognize(image)

                        entry = add_history(
                            image,
                            label,
                            confidence,
                            filename
                        )

                        results.append(entry)

                st.session_state.selected = results[0]["id"]
                go("detail")

            except Exception as error:
                st.error(str(error))

    st.markdown(
        '<p class="small-note">Jedes Bild wird einzeln '
        'klassifiziert. Mehrere Gegenstände in einem Foto '
        'werden nicht separat erkannt.</p>',
        unsafe_allow_html=True
    )

    end_phone()


# =========================================================
# SUCHERGEBNISSE – ENTSPRICHT ABBILDUNG 2
# =========================================================

def search_page():
    start_phone()

    if st.button("← ZURÜCK", key="search_back"):
        go("home")

    query = st.text_input(
        "Suche",
        placeholder="(z.B.:) Plastik",
        key="query"
    )

    history = read_history()

    if query.strip():
        results = [
            entry for entry in history
            if query.lower() in entry["label"].lower()
            or query.lower() in entry.get(
                "filename", ""
            ).lower()
        ]
        title = f'ERGEBNISSE FÜR „{query.upper()}“'
    else:
        results = history
        title = "ALLE ERKENNUNGEN"

    heading(title)

    gallery(results, "search")

    end_phone()


# =========================================================
# DETAILANSICHT – ENTSPRICHT ABBILDUNG 3
# =========================================================

def detail_page():
    start_phone()

    if st.button("← ZURÜCK", key="detail_back"):
        go("search")

    history = read_history()

    entry = next(
        (
            item for item in history
            if item["id"] == st.session_state.selected
        ),
        None
    )

    if entry is None:
        st.warning("Erkennung nicht gefunden.")
        if st.button("STARTSEITE"):
            go("home")
        end_phone()
        return

    heading("DETAILANSICHT")

    path = image_path(entry)

    if path.exists():
        st.image(
            str(path),
            use_container_width=True
        )

    st.markdown(
        f"""
        <div class="info">
            <b>ERKANNT AM:</b>
            {safe(entry["date"])}
        </div>

        <div class="info">
            <b>MÜLLKATEGORIE:</b>
            {safe(entry["label"])}
        </div>

        <div class="info">
            <b>ERKENNUNGSSICHERHEIT:</b>
            {entry["confidence"] * 100:.1f} %
        </div>

        <div class="info">
            <b>ENTSORGUNGSORT:</b>
            {safe(entry["location"])}
        </div>

        <div class="info">
            <b>NOTIZEN:</b>
            {safe(entry.get("notes", "Keine Notiz vorhanden"))}
        </div>

        <div class="status">
            MÜLLKATEGORIE ZUGEORDNET ✓
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    note = st.text_area(
        "Eigene Notiz",
        value=entry.get("notes", ""),
        key=f"note_{entry['id']}"
    )

    if st.button(
        "NOTIZ SPEICHERN",
        key="save_note",
        use_container_width=True
    ):
        for item in history:
            if item["id"] == entry["id"]:
                item["notes"] = note

        write_history(history)
        st.success("Notiz gespeichert.")

    if st.button(
        "ZUR STARTSEITE",
        key="detail_home",
        use_container_width=True
    ):
        go("home")

    end_phone()


# =========================================================
# SEITEN STEUERN
# =========================================================

if st.session_state.page == "home":
    home_page()

elif st.session_state.page == "upload":
    upload_page()

elif st.session_state.page == "search":
    search_page()

elif st.session_state.page == "detail":
    detail_page()
