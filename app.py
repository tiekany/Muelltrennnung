
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path
from datetime import datetime
import json
import uuid
import html
import h5py
import shutil
import tempfile


# ==================================================
# 1. GRUNDEINSTELLUNGEN
# ==================================================

st.set_page_config(
    page_title="FOR OUR FUTURE",
    page_icon="♻️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "model"
ASSET_DIR = BASE_DIR / "assets"
IMAGE_DIR = BASE_DIR / "history_images"
HISTORY_FILE = BASE_DIR / "history.json"

MODEL_PATH = MODEL_DIR / "keras_model.h5"
LABELS_PATH = MODEL_DIR / "labels.txt"

TU_ES_LOGO_PATH = ASSET_DIR / "tu_es_logo.jpeg"
MUELLTONNE_PATH = ASSET_DIR / "muelltonne.jpeg"

IMAGE_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)
ASSET_DIR.mkdir(exist_ok=True)


# ==================================================
# 2. DESIGN UND FARBEN
# ==================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Patrick+Hand:wght@400;700&display=swap');

:root {
    --red: #9B2421;
    --background: #FFFBF1;
    --highlight: #F5E9E3;
}

html, body, [data-testid="stAppViewContainer"] {
    background: #FFFBF1 !important;
    color: #9B2421 !important;
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stHeader"],
[data-testid="stSidebar"] {
    background: #FFFBF1 !important;
}

.block-container {
    max-width: 760px;
    padding: 2rem 1.5rem;
    background: #FFFBF1;
}

p, label, span, li, div,
h1, h2, h3, h4 {
    color: #9B2421;
}

#MainMenu, footer {
    visibility: hidden;
}

/* KOPFBEREICH */

.app-header {
    display: flex;
    align-items: center;
    justify-content: center;
    position: relative;
    border-bottom: 1.5px solid #9B2421;
    padding: 0.3rem 0 1.1rem 0;
    margin-bottom: 2rem;
}

.app-name {
    font-family: 'Patrick Hand', cursive;
    font-size: 2.6rem;
    line-height: 1.1;
    font-weight: 700;
    letter-spacing: 1px;
    text-align: center;
    color: #9B2421;
}

.profile-symbol {
    position: absolute;
    right: 0;
    top: 50%;
    transform: translateY(-50%);
    width: 38px;
    height: 38px;
    border: 1.5px solid #9B2421;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 21px;
    color: #9B2421;
}

/* ÜBERSCHRIFTEN */

.section-title {
    font-family: 'Patrick Hand', cursive;
    font-size: 1.9rem;
    font-weight: 700;
    line-height: 1.15;
    margin-top: 2rem;
    margin-bottom: 1rem;
    text-transform: uppercase;
    color: #9B2421;
}

.page-intro {
    font-size: 0.95rem;
    line-height: 1.6;
    margin-bottom: 1.2rem;
    color: #9B2421;
}

/* BUTTONS */

div.stButton > button {
    width: 100%;
    min-height: 64px;
    border: 1.5px solid #9B2421;
    border-radius: 0;
    background: #FFFBF1;
    color: #9B2421;
    font-family: 'DM Sans', sans-serif;
    font-size: 0.95rem;
    font-weight: 700;
    letter-spacing: 1px;
    transition: background 0.2s ease;
}

div.stButton > button:hover {
    background: #F5E9E3;
    border: 1.5px solid #9B2421;
    color: #9B2421;
}

div.stButton > button:focus {
    box-shadow: none;
    outline: none;
    color: #9B2421;
}

/* EINGABEN */

div[data-baseweb="input"] input,
div[data-baseweb="textarea"] textarea {
    border-radius: 0 !important;
    background: #FFFBF1 !important;
    color: #9B2421 !important;
    border-color: #9B2421 !important;
}

div[data-testid="stFileUploader"] {
    border: 1.5px dashed #9B2421;
    border-radius: 0;
    padding: 1rem;
    background: #FFFBF1;
}

div[data-testid="stCameraInput"] {
    border-radius: 0;
}

/* BILDER: KEINE RAHMEN ODER SCHATTEN */

[data-testid="stImage"],
[data-testid="stImage"] img,
[data-testid="stImage"] > img,
[data-testid="stImage"] figure {
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    background: transparent !important;
}

[data-testid="stImage"] img {
    object-fit: cover;
}

/* BILDERKACHELN */

.tile-caption {
    font-size: 0.83rem;
    font-weight: 700;
    margin-top: 0.3rem;
    color: #9B2421;
}

.tile-date {
    color: #9B2421;
    font-size: 0.72rem;
    margin-top: 0.1rem;
}

/* DETAILINFORMATIONEN */

.info-row {
    border: 1px solid #9B2421;
    padding: 0.8rem;
    margin-bottom: -1px;
    overflow-wrap: anywhere;
    background: #FFFBF1;
    color: #9B2421;
}

.info-label {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
    color: #9B2421;
}

.info-value {
    font-size: 0.9rem;
    line-height: 1.45;
    color: #9B2421;
}

/* ERFOLGSMELDUNG */

.success-row {
    background: #F5E9E3;
    border: 1.5px solid #9B2421;
    color: #9B2421;
    padding: 1rem;
    text-align: center;
    font-weight: 700;
    letter-spacing: 0.7px;
    margin-top: 1rem;
}

/* FUSSBEREICH */

.app-footer {
    width: 100%;
    margin-top: 3rem;
    padding-top: 1rem;
    display: flex;
    justify-content: center;
    align-items: center;
    border: none !important;
    background: transparent !important;
}

.small-note {
    font-size: 0.78rem;
    color: #9B2421;
}

hr {
    border: none;
    border-top: 1px solid #9B2421;
    margin: 1.5rem 0;
}

/* AUSWAHLFELDER */

div[data-baseweb="select"] > div {
    background: #FFFBF1;
    border-color: #9B2421;
    border-radius: 0;
    color: #9B2421;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. MODELL UND LABELS LADEN
# ==================================================

def make_compatible_model(source_path):
    """
    Erstellt eine Kopie des H5-Modells und entfernt
    den nicht unterstützten Parameter 'groups' aus
    den DepthwiseConv2D-Konfigurationen.
    Das Originalmodell bleibt unverändert.
    """

    source_path = Path(source_path)

    compatible_path = (
        Path(tempfile.gettempdir())
        / f"compatible_{source_path.name}"
    )

    shutil.copy2(source_path, compatible_path)

    with h5py.File(compatible_path, "r+") as h5_file:

        if "model_config" not in h5_file.attrs:
            raise ValueError(
                "Das Modell enthält keine gespeicherte model_config."
            )

        raw_config = h5_file.attrs["model_config"]

        if isinstance(raw_config, bytes):
            raw_config = raw_config.decode("utf-8")

        model_config = json.loads(raw_config)

        def remove_groups_parameter(obj):

            if isinstance(obj, dict):

                if obj.get("class_name") == "DepthwiseConv2D":
                    layer_config = obj.get("config", {})

                    if isinstance(layer_config, dict):
                        layer_config.pop("groups", None)

                for value in obj.values():
                    remove_groups_parameter(value)

            elif isinstance(obj, list):

                for value in obj:
                    remove_groups_parameter(value)

        remove_groups_parameter(model_config)

        new_config = json.dumps(model_config)

        del h5_file.attrs["model_config"]
        h5_file.attrs["model_config"] = new_config

    return compatible_path


@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None, None, "Die Datei model/keras_model.h5 fehlt."

    if not LABELS_PATH.exists():
        return None, None, "Die Datei model/labels.txt fehlt."

    try:

        compatible_model_path = make_compatible_model(MODEL_PATH)

        loaded_model = tf.keras.models.load_model(
            compatible_model_path,
            compile=False
        )

        loaded_labels = []

        with open(LABELS_PATH, "r", encoding="utf-8") as file:

            for line in file:
                line = line.strip()

                if not line:
                    continue

                parts = line.split(maxsplit=1)

                if len(parts) == 2 and parts[0].isdigit():
                    loaded_labels.append(parts[1].strip())
                else:
                    loaded_labels.append(line)

        output_shape = loaded_model.output_shape
        number_of_classes = output_shape[-1]

        if number_of_classes != len(loaded_labels):
            raise ValueError(
                f"Das Modell hat {number_of_classes} Ausgabeklassen, "
                f"aber labels.txt enthält {len(loaded_labels)} Labels."
            )

        return loaded_model, loaded_labels, None

    except Exception as error:
        return None, None, f"{type(error).__name__}: {error}"


model, labels, model_error = load_model()


# ==================================================
# 4. HISTORIE LADEN UND SPEICHERN
# ==================================================

def load_history():

    if not HISTORY_FILE.exists():
        return []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        return data if isinstance(data, list) else []

    except (json.JSONDecodeError, OSError):
        return []


def save_history():

    with open(HISTORY_FILE, "w", encoding="utf-8") as file:

        json.dump(
            st.session_state.history,
            file,
            ensure_ascii=False,
            indent=4
        )


if "history" not in st.session_state:
    st.session_state.history = load_history()

if "page" not in st.session_state:
    st.session_state.page = "home"

if "selected_item_id" not in st.session_state:
    st.session_state.selected_item_id = None

if "detail_return_page" not in st.session_state:
    st.session_state.detail_return_page = "home"


# ==================================================
# 5. ENTSORGUNGSHINWEISE
# ==================================================

def get_disposal_hint(category):

    hints = {

        "Plastikmüll":
        "Verpackungen aus Kunststoff gehören in der Regel "
        "in die Gelbe Tonne oder den Gelben Sack.",

        "Papiermüll":
        "Papier und Pappe gehören in die Papiertonne. "
        "Stark verschmutztes Papier gehört nicht hinein.",

        "Restmüll":
        "Gegenstände, die nicht recycelt werden können, "
        "gehören in die Restmülltonne.",

        "Biomüll":
        "Geeignete Küchen- und Gartenabfälle gehören in die Biotonne.",

        "Dosen+Glas":
        "Dosen und Glas bitte getrennt nach den örtlichen "
        "Entsorgungsvorgaben entsorgen."
    }

    return hints.get(
        category,
        "Bitte beachte die örtlichen Entsorgungsvorgaben."
    )


# ==================================================
# 6. BILDERKENNUNG
# ==================================================

def predict_image(image):

    if model is None:
        raise RuntimeError(
            model_error or "Das Modell konnte nicht geladen werden."
        )

    image = image.convert("RGB")
    image = image.resize((224, 224))

    image_array = np.asarray(image).astype(np.float32)
    image_array = (image_array / 127.5) - 1.0
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    confidence = float(predictions[predicted_index])

    if predicted_index < len(labels):
        category = labels[predicted_index]
    else:
        category = f"Klasse {predicted_index}"

    return category, confidence


# ==================================================
# 7. ERKENNUNG SPEICHERN
# ==================================================

def save_recognition(uploaded_file):

    image = Image.open(uploaded_file).convert("RGB")

    category, confidence = predict_image(image)

    item_id = str(uuid.uuid4())

    image_filename = f"{item_id}.jpg"
    image_path = IMAGE_DIR / image_filename

    image.save(image_path, format="JPEG", quality=90)

    item = {

        "id": item_id,
        "filename": uploaded_file.name,
        "image": image_filename,
        "category": category,
        "confidence": round(confidence * 100, 1),
        "date": datetime.now().strftime("%d.%m.%Y"),
        "time": datetime.now().strftime("%H:%M"),
        "notes": "",
        "disposal": get_disposal_hint(category)

    }

    st.session_state.history.insert(0, item)

    save_history()

    return item


# ==================================================
# 8. NAVIGATION
# ==================================================

def navigate(page):

    st.session_state.page = page
    st.rerun()


def open_detail(item_id, return_page):

    st.session_state.selected_item_id = item_id
    st.session_state.detail_return_page = return_page

    navigate("detail")


# ==================================================
# 9. KOPF- UND FUSSBEREICH
# ==================================================

def show_header():

    st.markdown("""
    <div class="app-header">
        <div class="app-name">FOR OUR FUTURE</div>
        <div class="profile-symbol">○</div>
    </div>
    """, unsafe_allow_html=True)


def show_footer():

    st.markdown('<div class="app-footer">', unsafe_allow_html=True)

    if TU_ES_LOGO_PATH.exists():

        left, center, right = st.columns([1, 2, 1])

        with center:
            st.image(
                str(TU_ES_LOGO_PATH),
                width=110
            )

    else:
        st.warning(
            "Das Logo wurde nicht gefunden. "
            "Bitte prüfe assets/tu_es_logo.jpeg."
        )

    st.markdown('</div>', unsafe_allow_html=True)


def show_section_title(title):

    safe_title = html.escape(title)

    st.markdown(
        f'<div class="section-title">{safe_title}</div>',
        unsafe_allow_html=True
    )


def show_info_row(label, value):

    safe_label = html.escape(str(label))
    safe_value = html.escape(str(value))

    st.markdown(
        f"""
        <div class="info-row">
            <div class="info-label">{safe_label}</div>
            <div class="info-value">{safe_value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ==================================================
# 10. STARTSEITE
# ==================================================

def home_page():

    show_header()

    # Mülltonnen-Grafik mittig und ohne Rahmen anzeigen
    if MUELLTONNE_PATH.exists():

        left, center, right = st.columns([1, 2, 1])

        with center:
            st.image(
                str(MUELLTONNE_PATH),
                use_container_width=True
            )

    else:
        st.warning(
            "Die Grafik muelltonne.jpeg wurde nicht gefunden."
        )

    if st.button(
        "▧   FOTO HOCHLADEN",
        key="home_upload"
    ):
        navigate("upload")

    if st.button(
        "⌕   MÜLLART SUCHEN",
        key="home_search"
    ):
        navigate("search")

    show_section_title("LETZTE ERKENNUNGEN")

    recent_items = st.session_state.history[:6]

    if not recent_items:

        st.markdown(
            '<p class="small-note">'
            'Hier erscheinen deine zuletzt erkannten Gegenstände.'
            '</p>',
            unsafe_allow_html=True
        )

    else:

        columns = st.columns(3)

        for index, item in enumerate(recent_items):

            with columns[index % 3]:

                image_path = IMAGE_DIR / item["image"]

                if image_path.exists():

                    st.image(
                        str(image_path),
                        use_container_width=True
                    )

                st.markdown(
                    f'<div class="tile-caption">'
                    f'{html.escape(item["category"])}</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f'<div class="tile-date">'
                    f'{html.escape(item["date"])}</div>',
                    unsafe_allow_html=True
                )

                if st.button(
                    "ANSEHEN",
                    key=f"home_detail_{item['id']}"
                ):

                    open_detail(item["id"], "home")

    show_footer()


# ==================================================
# 11. FOTO HOCHLADEN
# ==================================================

def upload_page():

    show_header()

    if st.button("←  ZURÜCK", key="upload_back"):
        navigate("home")

    show_section_title("FOTO HOCHLADEN")

    st.markdown(
        '<div class="page-intro">'
        'Fotografiere einen Gegenstand oder wähle ein Bild '
        'aus deiner Galerie aus.'
        '</div>',
        unsafe_allow_html=True
    )

    camera_image = st.camera_input("FOTO AUFNEHMEN")

    uploaded_files = st.file_uploader(
        "BILDER AUSWÄHLEN",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True
    )

    files_to_process = []

    if camera_image is not None:
        files_to_process.append(camera_image)

    if uploaded_files:
        files_to_process.extend(uploaded_files)

    if files_to_process:

        st.write(
            f"{len(files_to_process)} Bild(er) ausgewählt."
        )

        if st.button(
            "MÜLLART ERKENNEN",
            key="recognize_button"
        ):

            if model is None:

                st.error(
                    model_error or "Das Modell ist nicht verfügbar."
                )

            else:

                successful = 0

                for uploaded_file in files_to_process:

                    try:

                        with st.spinner(
                            f"{uploaded_file.name} wird analysiert ..."
                        ):

                            item = save_recognition(uploaded_file)

                        st.success(
                            f"{uploaded_file.name}: "
                            f"{item['category']} "
                            f"({item['confidence']} %)"
                        )

                        successful += 1

                    except Exception as error:

                        st.error(
                            f"Fehler bei {uploaded_file.name}: {error}"
                        )

                if successful:

                    st.info(
                        f"{successful} Erkennung(en) wurden gespeichert."
                    )

    show_footer()


# ==================================================
# 12. SUCHSEITE
# ==================================================

def search_page():

    show_header()

    if st.button("←  ZURÜCK", key="search_back"):
        navigate("home")

    search_term = st.text_input(
        "SUCHBEGRIFF",
        placeholder="(z.B.:) Plastik",
        label_visibility="collapsed",
        key="search_input"
    )

    query = search_term.strip().casefold()

    if query:

        show_section_title(
            f"ERGEBNISSE FÜR „{search_term.upper()}“"
        )

    else:

        show_section_title("ALLE ERKENNUNGEN")

    results = []

    for item in st.session_state.history:

        category = item.get("category", "").casefold()
        filename = item.get("filename", "").casefold()

        if not query or query in category or query in filename:
            results.append(item)

    if not results:

        st.info("Keine passenden Erkennungen gefunden.")

    else:

        columns = st.columns(3)

        for index, item in enumerate(results):

            with columns[index % 3]:

                image_path = IMAGE_DIR / item["image"]

                if image_path.exists():

                    st.image(
                        str(image_path),
                        use_container_width=True
                    )

                st.markdown(
                    f'<div class="tile-caption">'
                    f'{html.escape(item["category"])}</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f'<div class="tile-date">'
                    f'{html.escape(item["date"])}</div>',
                    unsafe_allow_html=True
                )

                if st.button(
                    "ANSEHEN",
                    key=f"search_detail_{item['id']}"
                ):

                    open_detail(item["id"], "search")

    show_footer()


# ==================================================
# 13. DETAILANSICHT
# ==================================================

def detail_page():

    show_header()

    return_page = st.session_state.detail_return_page

    if st.button("←  ZURÜCK", key="detail_back"):
        navigate(return_page)

    item = next(
        (
            entry for entry in st.session_state.history
            if entry["id"] == st.session_state.selected_item_id
        ),
        None
    )

    if item is None:

        st.warning("Diese Erkennung wurde nicht gefunden.")

        if st.button("ZUR STARTSEITE", key="missing_home"):
            navigate("home")

        show_footer()
        return

    show_section_title("DETAILANSICHT")

    image_path = IMAGE_DIR / item["image"]

    if image_path.exists():

        st.image(
            str(image_path),
            use_container_width=True
        )

    show_info_row(
        "ERKANNT AM",
        f"{item['date']} · {item['time']}"
    )

    show_info_row(
        "MÜLLKATEGORIE",
        item["category"]
    )

    show_info_row(
        "ERKENNUNGSSICHERHEIT",
        f"{item['confidence']} %"
    )

    st.markdown(
        """
        <div class="info-row">
            <div class="info-label">NOTIZEN</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    new_notes = st.text_area(
        "NOTIZEN",
        value=item.get("notes", ""),
        placeholder="Hier kannst du eine Notiz ergänzen ...",
        label_visibility="collapsed",
        key=f"notes_{item['id']}"
    )

    show_info_row(
        "ENTSORGUNGSHINWEIS",
        item.get("disposal", "Keine Angabe vorhanden.")
    )

    if st.button("NOTIZ SPEICHERN", key="save_note"):

        item["notes"] = new_notes

        save_history()

        st.success("Deine Notiz wurde gespeichert.")

    st.markdown(
        """
        <div class="success-row">
            MÜLLKATEGORIE ZUGEORDNET
        </div>
        """,
        unsafe_allow_html=True
    )

    st.write("")

    if st.button("ZUR STARTSEITE", key="detail_home"):
        navigate("home")

    show_footer()


# ==================================================
# 14. APP AUSFÜHREN
# ==================================================

if model_error:

    st.error(
        "Das Erkennungsmodell konnte nicht geladen werden. "
        + model_error
    )


if st.session_state.page == "home":

    home_page()

elif st.session_state.page == "upload":

    upload_page()

elif st.session_state.page == "search":

    search_page()

elif st.session_state.page == "detail":

    detail_page()
