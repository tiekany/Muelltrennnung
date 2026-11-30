
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps
from pathlib import Path
from datetime import datetime
import json
import io
import re

# ============================================================
# MÜLLBÜRO – MÜLLTRENNUNGS-APP
# Google Teachable Machine + Streamlit
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model" / "keras_model.h5"
LABELS_PATH = BASE_DIR / "model" / "labels.txt"

HISTORY_PATH = BASE_DIR / "history.json"
IMAGE_DIR = BASE_DIR / "history_images"

IMAGE_SIZE = (224, 224)
CONFIDENCE_WARNING = 0.55

IMAGE_DIR.mkdir(exist_ok=True)

# ============================================================
# SEITENEINSTELLUNGEN
# ============================================================

st.set_page_config(
    page_title="MÜLLBÜRO",
    page_icon="♻️",
    layout="centered"
)

# ============================================================
# DESIGN
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Patrick+Hand&family=Nunito:wght@400;600;700;800;900&display=swap');

.stApp {
    background-color: #fffefa;
    color: #171717;
}

html, body, [class*="css"] {
    font-family: 'Nunito', sans-serif;
}

[data-testid="stSidebar"] {
    background-color: #f5f3ed;
    border-right: 2px solid black;
}

h1, h2, h3 {
    font-family: 'Patrick Hand', cursive !important;
    color: #171717 !important;
}

.brand {
    font-family: 'Patrick Hand', cursive;
    font-size: 55px;
    font-weight: bold;
    text-align: center;
    padding: 15px;
}

.subtitle {
    text-align: center;
    margin-bottom: 25px;
    color: #444;
}

.sketch-card {
    border: 2px solid black;
    border-radius: 22px 18px 24px 16px;
    padding: 20px;
    background: white;
    box-shadow: 3px 4px 0 black;
    margin-bottom: 20px;
}

.sketch-note {
    border: 2px dashed black;
    border-radius: 16px;
    padding: 15px;
    background: white;
    text-align: center;
}

.category-pill {
    display: inline-block;
    border: 2px solid black;
    border-radius: 20px;
    padding: 8px 15px;
    font-weight: bold;
    margin: 5px;
}

div.stButton > button {
    border: 2px solid black;
    border-radius: 14px;
    background: white;
    color: black;
    font-weight: bold;
    min-height: 45px;
    box-shadow: 2px 3px 0 black;
}

div.stButton > button:hover {
    background: #f2f0e9;
    color: black;
    border-color: black;
}

[data-testid="stFileUploader"] section {
    border: 2px dashed black;
    border-radius: 16px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# MODELL UND LABELS LADEN
# ============================================================

def read_labels():

    if not LABELS_PATH.exists():
        raise FileNotFoundError(
            "Die Datei labels.txt wurde nicht gefunden."
        )

    labels = []

    with open(LABELS_PATH, "r", encoding="utf-8") as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            match = re.match(r"^\s*\d+\s+(.+?)\s*$", line)

            if match:
                labels.append(match.group(1))
            else:
                labels.append(line)

    return labels


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Das Teachable-Machine-Modell wurde nicht gefunden."
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    return model


# ============================================================
# BILDER VORBEREITEN
# ============================================================

def prepare_image(image_bytes):

    image = Image.open(
        io.BytesIO(image_bytes)
    )

    image = ImageOps.exif_transpose(image)
    image = image.convert("RGB")

    preview = image.copy()

    image = image.resize(IMAGE_SIZE)

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # Teachable Machine erwartet Werte zwischen -1 und +1.

    image_array = (
        image_array / 127.5
    ) - 1.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return preview, image_array


# ============================================================
# BILDERKENNUNG
# ============================================================

def predict_image(image_bytes):

    model = load_model()

    preview, image_array = prepare_image(
        image_bytes
    )

    prediction = model.predict(
        image_array,
        verbose=0
    )[0]

    labels = read_labels()

    if len(prediction) != len(labels):
        raise ValueError(
            "Die Anzahl der Modellklassen stimmt "
            "nicht mit labels.txt überein."
        )

    results = []

    for index, score in enumerate(prediction):

        results.append({
            "label": labels[index],
            "score": float(score)
        })

    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return preview, results


# ============================================================
# ENTSORGUNGSHINWEISE
# ============================================================

def disposal_hint(label):

    hints = {

        "Plastikmüll":
        "Kunststoffverpackungen gehören normalerweise "
        "in die Gelbe Tonne oder den Gelben Sack.",

        "Papiermüll":
        "Sauberes und trockenes Papier sowie Pappe "
        "gehören in die Papiertonne.",

        "Restmüll":
        "Dieser Gegenstand wurde als Restmüll erkannt. "
        "Bitte beachte die örtlichen Entsorgungsregeln.",

        "Biomüll":
        "Geeignete Küchen- und Gartenabfälle gehören "
        "in die Biotonne.",

        "Dosen+Glas":
        "Dosen und Glas sind in deinem Modell eine "
        "gemeinsame Kategorie. Verpackungsmetalle "
        "gehören meist in die Gelbe Tonne, Glasflaschen "
        "und Gläser in den Altglascontainer."

    }

    return hints.get(
        label,
        "Bitte prüfe die örtlichen Entsorgungshinweise."
    )


# ============================================================
# VERLAUF LADEN
# ============================================================

def load_history():

    if not HISTORY_PATH.exists():
        return []

    try:

        with open(
            HISTORY_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return []


# ============================================================
# VERLAUF SPEICHERN
# ============================================================

def save_history(entry, image_bytes):

    image_name = (
        datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        ) + ".jpg"
    )

    image_path = IMAGE_DIR / image_name

    image = Image.open(
        io.BytesIO(image_bytes)
    )

    image = ImageOps.exif_transpose(
        image
    ).convert("RGB")

    image.thumbnail((900, 900))

    image.save(
        image_path,
        format="JPEG",
        quality=86
    )

    history = load_history()

    entry["image"] = image_name

    history.insert(0, entry)

    # Maximal 50 Erkennungen speichern.

    history = history[:50]

    with open(
        HISTORY_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            ensure_ascii=False,
            indent=2
        )


# ============================================================
# ERGEBNIS ANZEIGEN
# ============================================================

def show_prediction(label, score, results):

    st.markdown(
        '<div class="sketch-card">',
        unsafe_allow_html=True
    )

    st.markdown("### Das hat MÜLLBÜRO erkannt")

    st.markdown(
        f'<div class="category-pill">{label}</div>',
        unsafe_allow_html=True
    )

    st.metric(
        "Übereinstimmung",
        f"{score * 100:.1f} %"
    )

    st.progress(
        max(0.0, min(1.0, score))
    )

    st.markdown("**Entsorgungshinweis**")

    st.write(
        disposal_hint(label)
    )

    if label == "Dosen+Glas":

        st.warning(
            "Dein Modell unterscheidet Dosen und Glas "
            "nicht voneinander. Bitte prüfe das Material "
            "des Gegenstands selbst."
        )

    if score < CONFIDENCE_WARNING:

        st.warning(
            "Die Erkennung ist unsicher. "
            "Versuche ein besser beleuchtetes Foto."
        )

    with st.expander("Weitere Erkennungsergebnisse"):

        st.caption(
            "Alternative Klassenwerte des Modells. "
            "Sie stellen keine echte Mehrfacherkennung dar."
        )

        for item in results[1:]:

            st.write(
                f"{item['label']}: "
                f"{item['score'] * 100:.1f} %"
            )

            st.progress(
                max(0.0, min(1.0, item["score"]))
            )

    st.markdown(
        "</div>",
        unsafe_allow_html=True
    )


# ============================================================
# FOTO ANALYSIEREN UND SPEICHERN
# ============================================================

def classify_and_store(image_bytes, filename):

    preview, results = predict_image(
        image_bytes
    )

    best_result = results[0]

    st.image(
        preview,
        caption=filename,
        use_container_width=True
    )

    show_prediction(
        best_result["label"],
        best_result["score"],
        results
    )

    save_history(
        {
            "time": datetime.now().strftime(
                "%d.%m.%Y %H:%M"
            ),
            "filename": filename,
            "label": best_result["label"],
            "score": best_result["score"],
            "alternatives": results[1:]
        },
        image_bytes
    )


# ============================================================
# NAVIGATION
# ============================================================

st.sidebar.markdown("## ♻️ MÜLLBÜRO")

st.sidebar.caption(
    "Dein Helfer für die Mülltrennung"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Startseite",
        "Müll erkennen",
        "Verlauf"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Modellklassen: Plastik · Papier · Rest · Bio · Dosen+Glas"
)

st.sidebar.caption(
    "Die Bilder werden lokal verarbeitet und gespeichert."
)


# ============================================================
# STARTSEITE
# ============================================================

if page == "Startseite":

    st.markdown(
        '<div class="brand">MÜLLBÜRO</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Wohin mit deinem Müll? '
        'Wir finden es gemeinsam heraus.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="sketch-card" style="text-align:center">

        <div style="font-size:55px">♻️</div>

        <h2>Richtig trennen. Einfach machen.</h2>

        <p>
        Fotografiere einen Gegenstand oder lade ein Bild hoch.
        MÜLLBÜRO schlägt dir die passende Müllkategorie vor.
        </p>

    </div>
    """, unsafe_allow_html=True)

    left, right = st.columns(2)

    with left:

        st.markdown("### 📸 Foto aufnehmen")

        st.write(
            "Nutze die Kamera deines Geräts."
        )

        if st.button(
            "ZUR ERKENNUNG",
            use_container_width=True
        ):

            st.session_state["capture_mode"] = "camera"

            st.rerun()

    with right:

        st.markdown("### 🖼️ Bild hochladen")

        st.write(
            "Wähle ein vorhandenes Foto aus."
        )

        if st.button(
            "BILD AUSWÄHLEN",
            use_container_width=True
        ):

            st.session_state["capture_mode"] = "upload"

            st.rerun()

    st.markdown("---")

    st.markdown("### Deine fünf Müllkategorien")

    categories = [
        ("🧴", "Plastik"),
        ("📄", "Papier"),
        ("🗑️", "Rest"),
        ("🍎", "Bio"),
        ("🥫", "Dosen+Glas")
    ]

    columns = st.columns(5)

    for column, category in zip(
        columns,
        categories
    ):

        with column:

            st.markdown(
                f"""
                <div class="sketch-note">
                    <div style="font-size:25px">
                        {category[0]}
                    </div>
                    <b>{category[1]}</b>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("---")

    st.markdown("### Zuletzt erkannt")

    history = load_history()

    if history:

        for item in history[:3]:

            st.write(
                f"**{item['label']}** · "
                f"{item['time']} · "
                f"{item['score'] * 100:.1f} %"
            )

    else:

        st.caption(
            "Hier erscheinen deine letzten Erkennungen."
        )


# ============================================================
# MÜLL ERKENNEN
# ============================================================

elif page == "Müll erkennen":

    st.markdown(
        '<div class="brand">MÜLL ERKENNEN</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Ein Gegenstand pro Foto liefert meist das beste Ergebnis.'
        '</div>',
        unsafe_allow_html=True
    )

    camera_tab, upload_tab = st.tabs(
        [
            "📸 Kamera",
            "🖼️ Bild hochladen"
        ]
    )

    # --------------------------------------------------------
    # KAMERA
    # --------------------------------------------------------

    with camera_tab:

        camera_image = st.camera_input(
            "Gegenstand fotografieren"
        )

        if camera_image is not None:

            if st.button(
                "FOTO ANALYSIEREN",
                use_container_width=True,
                key="analyse_camera"
            ):

                try:

                    classify_and_store(
                        camera_image.getvalue(),
                        "Kamerafoto"
                    )

                except Exception as error:

                    st.error(
                        f"Fehler bei der Bilderkennung: {error}"
                    )

    # --------------------------------------------------------
    # BILD UPLOAD
    # --------------------------------------------------------

    with upload_tab:

        uploaded_image = st.file_uploader(
            "Foto auswählen",
            type=[
                "jpg",
                "jpeg",
                "png",
                "webp"
            ]
        )

        if uploaded_image is not None:

            st.image(
                uploaded_image,
                caption="Ausgewähltes Bild",
                use_container_width=True
            )

            if st.button(
                "BILD ANALYSIEREN",
                use_container_width=True,
                key="analyse_upload"
            ):

                try:

                    classify_and_store(
                        uploaded_image.getvalue(),
                        uploaded_image.name
                    )

                except Exception as error:

                    st.error(
                        f"Fehler bei der Bilderkennung: {error}"
                    )

    # --------------------------------------------------------
    # MEHRERE BESTANDTEILE
    # --------------------------------------------------------

    st.markdown("---")

    st.markdown("### Mehrere Bestandteile prüfen")

    st.markdown("""
    <div class="sketch-note">

        Dein aktuelles Modell erkennt pro Foto eine Hauptkategorie.

        Wenn ein Gegenstand aus mehreren Materialien besteht,
        kannst du die einzelnen Bestandteile separat fotografieren
        und gemeinsam hochladen.

    </div>
    """, unsafe_allow_html=True)

    parts = st.file_uploader(
        "Fotos einzelner Bestandteile auswählen",
        type=[
            "jpg",
            "jpeg",
            "png",
            "webp"
        ],
        accept_multiple_files=True,
        key="parts_upload"
    )

    if parts:

        if st.button(
            "BESTANDTEILE EINZELN ANALYSIEREN",
            use_container_width=True
        ):

            for index, part in enumerate(
                parts,
                start=1
            ):

                st.markdown(
                    f"#### Bestandteil {index}: {part.name}"
                )

                try:

                    classify_and_store(
                        part.getvalue(),
                        part.name
                    )

                except Exception as error:

                    st.error(
                        f"Fehler bei {part.name}: {error}"
                    )


# ============================================================
# ERKENNUNGSVERLAUF
# ============================================================

elif page == "Verlauf":

    st.markdown(
        '<div class="brand">DEIN VERLAUF</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Hier findest du deine letzten Müll-Erkennungen.'
        '</div>',
        unsafe_allow_html=True
    )

    history = load_history()

    if not history:

        st.info(
            "Du hast bisher noch keine Gegenstände erkannt."
        )

    else:

        if st.button(
            "VERLAUF LÖSCHEN",
            use_container_width=True
        ):

            for item in history:

                image_name = item.get("image")

                if image_name:

                    image_path = IMAGE_DIR / image_name

                    if image_path.exists():

                        image_path.unlink()

            if HISTORY_PATH.exists():

                HISTORY_PATH.unlink()

            st.success(
                "Dein Verlauf wurde gelöscht."
            )

            st.rerun()

        for item in history:

            st.markdown(
                '<div class="sketch-card">',
                unsafe_allow_html=True
            )

            columns = st.columns([1, 2])

            image_name = item.get("image")

            image_path = (
                IMAGE_DIR / image_name
                if image_name
                else None
            )

            with columns[0]:

                if image_path and image_path.exists():

                    st.image(
                        str(image_path),
                        use_container_width=True
                    )

                else:

                    st.write("♻️")

            with columns[1]:

                st.markdown(
                    f"### {item.get('label', 'Unbekannt')}"
                )

                st.write(
                    item.get("time", "")
                )

                st.write(
                    f"Übereinstimmung: "
                    f"{float(item.get('score', 0)) * 100:.1f} %"
                )

                st.caption(
                    item.get("filename", "")
                )

            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )

