from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# --- PATH CONFIGURATION ---
BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "potato_dataset"
MODEL_PATH = BASE_DIR / "potato_model.keras"
TRAINING_CURVES = BASE_DIR / "figures" / "training_curves.png"
CONFUSION_MATRIX = BASE_DIR / "figures" / "confusion_matrix.png"
ROC_CURVE = BASE_DIR / "figures" / "roc_curves.png"
BENCHMARK_CHART = BASE_DIR / "figures" / "benchmark.png"

IMG_SIZE = (128, 128)
CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]
CLASS_FOLDERS = {
    "Early Blight": "Potato___Early_blight",
    "Late Blight": "Potato___Late_blight",
    "Healthy": "Potato___healthy",
}

# --- REFINED MULTILINGUAL AGRONOMIC DICTIONARY ---
TRANSLATIONS = {
    "English": {
        "title": "Crop Disease Management",
        "subtitle": "AI-Powered Plant Health & Multilingual Farmer Advisory System (Phase 1: Potato Specialist)",
        "scan_title": "Leaf Scan & Diagnosis",
        "select_crop": "Target Crop",
        "select_lang": "Language / भाषा",
        "upload_label": "Choose a leaf",
        "dataset_tab": "Dataset Overview",
        "train_tab": "Training Lab",
        "reports_tab": "Model Reports",
        "confidence": "Prediction Confidence",
        "latency": "Inference Latency",
        "risk_levels": {"Early Blight": "⚠️ Moderate Risk (Early Blight)", "Late Blight": "🚨 Critical High Risk (Late Blight)", "Healthy": "✅ Healthy Foliage"},
        "summary": {
            "Early Blight": "Concentric brown spots caused by Alternaria solani. Treat promptly to protect yield.",
            "Late Blight": "Aggressive water-soaked dark lesions caused by Phytophthora infestans. Requires immediate spray within 48h.",
            "Healthy": "Vibrant leaf with no detectable pathogen activity. Continue regular field monitoring."
        },
        "actions": {
            "Early Blight": [
                "Remove and safely discard infected lower leaves.",
                "Apply Mancozeb or Copper fungicide sprays at 7-10 day intervals.",
                "Use drip irrigation; avoid overhead sprinkler watering to keep leaves dry."
            ],
            "Late Blight": [
                "Immediate Quarantine: Uproot and burn severely infected plants to prevent spore dispersal.",
                "Spray systemic curative fungicide (Metalaxyl or Dimethomorph) immediately.",
                "Ensure proper field drainage and avoid entering wet fields."
            ],
            "Healthy": [
                "Perform scheduled crop scouting every 5-7 days.",
                "Apply balanced N-P-K fertilizer and avoid excess nitrogen.",
                "Keep farm tools clean between field visits."
            ]
        }
    },
    "हिंदी (Hindi)": {
        "title": "फसल रोग प्रबंधन",
        "subtitle": "एआई-आधारित पौध स्वास्थ्य एवं किसान सलाह प्रणाली (फेज 1: आलू फसल विशेषज्ञ)",
        "scan_title": "पत्ती जांच एवं रोग निदान",
        "select_crop": "फसल चुनें",
        "select_lang": "भाषा चुनें",
        "upload_label": "आलू पत्ती की फोटो अपलोड करें",
        "dataset_tab": "डेटासेट विवरण",
        "train_tab": "ट्रेनिंग लैब",
        "reports_tab": "जांच रिपोर्ट एवं ग्राफ",
        "confidence": "सटीकता (Confidence)",
        "latency": "निदान समय",
        "risk_levels": {"Early Blight": "⚠️ मध्यम जोखिम (अगेती झुलसा)", "Late Blight": "🚨 गंभीर उच्च जोखिम (पछेती झुलसा)", "Healthy": "✅ स्वस्थ पत्ती"},
        "summary": {
            "Early Blight": "अल्टरनेरिया सोलानी जनित गोल भूरे धब्बे। समय पर छिड़काव से फसल 40% नुकसान से बचती है।",
            "Late Blight": "फाइटोफ्थोरा इन्फेस्टन्स जनित काले गीले धब्बे। 48 घंटे के भीतर फफूंदनाशक छिड़काव अति-आवश्यक है।",
            "Healthy": "पत्ती पूरी तरह स्वस्थ है और कोई रोग नहीं है। नियमित देखभाल जारी रखें।"
        },
        "actions": {
            "Early Blight": [
                "संक्रमित निचली पत्तियों को तोड़कर खेत से दूर नष्ट करें।",
                "7-10 दिन के अंतराल पर मैंकोजेब (Mancozeb) या कॉपर फफूंदनाशक का छिड़काव करें।",
                "ड्रिप सिंचाई अपनाएं, पत्तियों पर ऊपर से पानी डालने से बचें।"
            ],
            "Late Blight": [
                "तुरंत रोकथाम: गंभीर रूप से संक्रमित पौधों को उखाड़कर नष्ट करें ताकि रोग न फैले।",
                "तुरंत मेटालैक्सिल (Metalaxyl) या डाइनमेथोमॉर्फ फफूंदनाशक का छिड़काव करें।",
                "खेत में जलभराव न होने दें और गीली फसल में आवाजाही बंद रखें।"
            ],
            "Healthy": [
                "हर 5-7 दिन में फसल का सामान्य निरीक्षण करते रहें।",
                "संतुलित खाद (NPK) का उपयोग करें, अधिक यूरिया/नाइट्रोजन से बचें।",
                "खेती के औजारों को समय-समय पर साफ रखें।"
            ]
        }
    },
    "ਪੰਜਾਬੀ (Punjabi)": {
        "title": "ਫ਼ਸਲ ਰੋਗ ਪ੍ਰਬੰਧਨ",
        "subtitle": "ਏ.ਆਈ. ਆਧਾਰਿਤ ਪੌਦਿਆਂ ਦੀ ਜਾਂਚ ਅਤੇ ਕਿਸਾਨ ਸਲਾਹ ਪ੍ਰਣਾਲੀ",
        "scan_title": "ਪੱਤੇ ਦੀ ਜਾਂਚ",
        "select_crop": "ਫ਼ਸਲ ਚੁਣੋ",
        "select_lang": "ਭਾਸ਼ਾ ਚੁਣੋ",
        "upload_label": "ਪੱਤੇ ਦੀ ਫੋਟੋ ਅਪਲੋਡ ਕਰੋ",
        "dataset_tab": "ਡਾਟਾਸੈੱਟ",
        "train_tab": "ਟ੍ਰੇਨਿੰਗ ਲੈਬ",
        "reports_tab": "ਰਿਪੋਰਟਾਂ",
        "confidence": "ਭਰੋਸਾ (Accuracy)",
        "latency": "ਸਮਾਂ",
        "risk_levels": {"Early Blight": "⚠️ ਦਰਮਿਆਨਾ ਖ਼ਤਰਾ (ਅਗੇਤਾ ਝੁਲਸ ਰੋਗ)", "Late Blight": "🚨 ਗੰਭੀਰ ਖ਼ਤਰਾ (ਪਛੇਤਾ ਝੁਲਸ ਰੋਗ)", "Healthy": "✅ ਤੰਦਰੁਸਤ ਪੱਤਾ"},
        "summary": {
            "Early Blight": "ਪੱਤਿਆਂ 'ਤੇ ਗੋਲ ਭੂਰੇ ਧੱਬੇ। ਸਮੇਂ ਸਿਰ ਸਪਰੇਅ ਨਾਲ ਫ਼ਸਲ ਬਚਾਈ ਜਾ ਸਕਦੀ ਹੈ।",
            "Late Blight": "ਕਾਲੇ ਗਿੱਲੇ ਧੱਬੇ ਜੋ 48 ਘੰਟਿਆਂ ਵਿੱਚ ਤੇਜ਼ੀ ਨਾਲ ਫੈਲਦੇ ਹਨ। ਤੁਰੰਤ ਦਵਾਈ ਦੀ ਲੋੜ ਹੈ।",
            "Healthy": "ਪੱਤਾ ਬਿਲਕੁਲ ਤੰਦਰੁਸਤ ਹੈ। ਨਿਯਮਿਤ ਦੇਖਭਾਲ ਜਾਰੀ ਰੱਖੋ।"
        },
        "actions": {
            "Early Blight": [
                "ਬਿਮਾਰੀ ਵਾਲੇ ਪੱਤਿਆਂ ਨੂੰ ਤੋੜ ਕੇ ਨਸ਼ਟ ਕਰੋ।",
                "ਮੈਨਕੋਜ਼ੈਬ (Mancozeb) ਜਾਂ ਕਾਪਰ ਦਵਾਈ ਦਾ 7-10 ਦਿਨਾਂ ਬਾਅਦ ਛਿੜਕਾਅ ਕਰੋ।"
            ],
            "Late Blight": [
                "ਤੁਰੰਤ ਬਚਾਅ: ਪ੍ਰਭਾਵਿਤ ਬੂਟਿਆਂ ਨੂੰ ਖੇਤ ਵਿੱਚੋਂ ਬਾਹਰ ਕੱਢੋ।",
                "ਤੁਰੰਤ ਮੈਟਾਲੈਕਸਿਲ (Metalaxyl) ਦਵਾਈ ਦਾ ਛਿੜਕਾਅ ਕਰੋ।"
            ],
            "Healthy": [
                "ਹਰ ਹਫ਼ਤੇ ਖੇਤ ਦਾ ਨਿਰੀਖਣ ਕਰਦੇ ਰਹੋ।"
            ]
        }
    },
    "मराठी (Marathi)": {
        "title": "पीक रोग व्यवस्थापन",
        "subtitle": "एआय-आधारित पीक रोग निदान व शेतकरी सल्ला प्रणाली",
        "scan_title": "रोग निदान",
        "select_crop": "पीक निवडा",
        "select_lang": "भाषा निवडा",
        "upload_label": "पानाचा फोटो अपलोड करा",
        "dataset_tab": "डेटासेट",
        "train_tab": "ट्रेनिंग लॅब",
        "reports_tab": "अहवाल",
        "confidence": "अचूकता",
        "latency": "वेळ",
        "risk_levels": {"Early Blight": "⚠️ मध्यम धोका (अगेती करपा)", "Late Blight": "🚨 गंभीर धोका (पछेती करपा)", "Healthy": "✅ निरोगी पान"},
        "summary": {
            "Early Blight": "पानांवर तपकिरी वर्तुळाकार ठिपके. योग्य वेळी फवारणी करा.",
            "Late Blight": "पानांवर काळे डाग, रोग ४८ तासांत वेगाने पसरतो. त्वरित उपाययोजना आवश्यक.",
            "Healthy": "पान पूर्णपणे निरोगी आहे. नियमित निरीक्षण सुरू ठेवा."
        },
        "actions": {
            "Early Blight": [
                "रोगग्रस्त पाने तोडून नष्ट करा.",
                "मॅन्कोझेब किंवा कॉपरयुक्त बुरशीनाशकाची फवारणी करा."
            ],
            "Late Blight": [
                "रोगग्रस्त झाडे शेतातून तात्काळ काढून नष्ट करा.",
                "मेटालॅक्सिल बुरशीनाशकाची तातडीने फवारणी करा."
            ],
            "Healthy": [
                "दर आठवड्याला पिकाची पाहणी करत राहा."
            ]
        }
    }
}

st.set_page_config(
    page_title="Crop Disease Management",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

import re
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200d]+")
def clean(text):
    """Strip emoji so labels read as plain, editorial text."""
    return _EMOJI.sub("", text).strip()

# --- SIDEBAR ---
with st.sidebar:
    st.markdown('<p class="side-title">Crop Disease<br>Management</p>', unsafe_allow_html=True)
    st.markdown('<p class="side-sub">Potato leaf diagnosis and advisory</p>', unsafe_allow_html=True)
    selected_lang = st.selectbox("Language / भाषा", list(TRANSLATIONS.keys()), index=0)
    T = TRANSLATIONS[selected_lang]
    st.markdown(
        """
        <div class="spec">
            <p class="eyebrow">About the model</p>
            <dl>
                <dt>Backbone</dt><dd>MobileNetV2, fine-tuned</dd>
                <dt>Test accuracy</dt><dd>98.1% ± 0.7 <span>(3 seeds)</span></dd>
                <dt>Model size</dt><dd>9.8 MB</dd>
                <dt>CPU time</dt><dd>3.3 ms per image</dd>
                <dt>Classes</dt><dd>Early Blight, Late Blight, Healthy</dd>
            </dl>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- STYLING (light, editorial) ---
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

        html, body, .stApp, [class*="css"], .stMarkdown, p, li, label, input, textarea, button, [data-baseweb] {
            font-family: 'IBM Plex Sans', system-ui, sans-serif;
        }
        .stApp { background: #FBFAF7; color: #1A1A1A; }
        header[data-testid="stHeader"] { background: transparent; }
        h1, h2, h3, h4, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
            font-family: 'Newsreader', Georgia, serif !important; color: #111111 !important;
            font-weight: 500 !important; letter-spacing: -0.01em;
        }
        code, [data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace !important; }
        [data-testid="stMetricValue"] { color: #111111; font-size: 1.7rem; }

        [data-testid="stSidebar"] { background: #F3F1EB !important; border-right: 1px solid #E4E0D6; }
        .side-title { font-family: 'Newsreader', Georgia, serif !important; font-size: 1.7rem !important; line-height: 1.1 !important; color: #111; margin: 0 0 6px !important; }
        .side-sub { color: #6B6B6B; font-size: 0.9rem; margin: 0 0 1.4rem; }
        .eyebrow { font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase; color: #6B6B6B; margin: 0 0 8px; font-weight: 600; }
        .spec { margin-top: 1.6rem; padding-top: 1.2rem; border-top: 1px solid #E4E0D6; }
        .spec dl { margin: 0; }
        .spec dt { font-size: 0.78rem; color: #6B6B6B; margin-top: 10px; }
        .spec dd { margin: 0; font-size: 0.95rem; color: #111; font-weight: 500; }
        .spec dd span { color: #6B6B6B; font-weight: 400; font-size: 0.82rem; }

        .masthead { padding: 0.4rem 0 1.4rem; border-bottom: 1px solid #E4E0D6; margin-bottom: 1.2rem; }
        .masthead h1 { font-size: 3rem !important; line-height: 1.05; margin: 6px 0 10px !important; padding: 0 !important; }
        .masthead .lede { font-size: 1.08rem; color: #4A4A4A; max-width: 46rem; margin: 0; }
        .facts { display: flex; flex-wrap: wrap; gap: 0; margin-top: 1.4rem; }
        .fact { padding: 0 1.6rem; border-left: 1px solid #E4E0D6; }
        .fact:first-child { padding-left: 0; border-left: none; }
        .fact b { display: block; font-family: 'Newsreader', Georgia, serif; font-size: 1.7rem; font-weight: 500; color: #111; }
        .fact small { font-size: 0.78rem; color: #6B6B6B; }

        .stTabs [data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid #E4E0D6; }
        .stTabs [data-baseweb="tab"] { background: transparent !important; padding: 10px 0 !important; color: #6B6B6B !important; }
        .stTabs [data-baseweb="tab"] p { font-size: 0.98rem; }
        .stTabs [aria-selected="true"], .stTabs [aria-selected="true"] p { color: #111111 !important; font-weight: 600; }
        .stTabs [data-baseweb="tab-highlight"] { background: #111111 !important; }

        .result { border-left: 3px solid var(--tone); padding: 0.2rem 0 0.2rem 1.2rem; margin: 0.4rem 0 1.4rem; }
        .result .risk { color: var(--tone); font-size: 0.75rem; letter-spacing: 0.12em; text-transform: uppercase; font-weight: 600; margin: 0; }
        .result h2 { font-size: 2.4rem !important; margin: 4px 0 8px !important; padding: 0 !important; }
        .result .summary { color: #3A3A3A; font-size: 1rem; margin: 0 0 1rem; }
        .result ol { margin: 0; padding-left: 1.2rem; }
        .result li { margin-bottom: 6px; color: #1A1A1A; }
        [data-testid="stImage"] img { border-radius: 4px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="masthead">
        <p class="eyebrow">Capstone ID 33 · Manav Rachna University</p>
        <h1>{T['title']}</h1>
        <p class="lede">{T['subtitle']}</p>
        <div class="facts">
            <div class="fact"><b>98.1%</b><small>test accuracy</small></div>
            <div class="fact"><b>9.8 MB</b><small>model size</small></div>
            <div class="fact"><b>3.3 ms</b><small>per image on CPU</small></div>
            <div class="fact"><b>4</b><small>languages</small></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource(show_spinner=False)
def load_deep_model():
    if MODEL_PATH.exists():
        m = load_model(MODEL_PATH, compile=False)
        infer = tf.function(lambda x: m(x, training=False), reduce_retracing=True)  # compiled graph: no per-call overhead
        for _ in range(3):
            infer(tf.zeros((1, *IMG_SIZE, 3)))  # warm-up so the first scan is not slow
        return infer
    return None

model = load_deep_model()

def preprocess_leaf(img):
    img = ImageOps.exif_transpose(img).convert("RGB")
    resized = img.resize(IMG_SIZE)
    arr = image.img_to_array(resized)
    return img, np.expand_dims(arr, axis=0)

def predict_leaf_disease(img):
    if model is None:
        return None
    _, arr = preprocess_leaf(img)
    t0 = perf_counter()
    preds = model(tf.constant(arr)).numpy()[0]
    lat = (perf_counter() - t0) * 1000
    top_idx = int(np.argmax(preds))
    label = CLASS_NAMES[top_idx]
    conf = float(preds[top_idx] * 100)
    scores = pd.DataFrame({
        "Class Condition": CLASS_NAMES,
        "Probability (%)": [float(p * 100) for p in preds]
    })
    return {"label": label, "conf": conf, "lat": lat, "scores": scores}

# --- TABS ---
tab_diag, tab_data, tab_lab, tab_charts = st.tabs([T['scan_title'], T['dataset_tab'], T['train_tab'], T['reports_tab']])

with tab_diag:
    col_upload, col_result = st.columns([1, 1], gap="large")

    with col_upload:
        st.markdown(f"### {clean(T['upload_label'])}")
        input_type = st.radio("Input source", ["Camera", "Upload image", "Dataset sample"], index=2, horizontal=True)

        leaf_img = None
        img_name = ""

        if input_type == "Camera":
            camera_file = st.camera_input("Take a photo of the potato leaf", label_visibility="collapsed")
            if camera_file:
                leaf_img = Image.open(camera_file)
                img_name = "Camera photo"
        elif input_type == "Upload image":
            uploaded = st.file_uploader("Upload leaf JPG/PNG", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
            if uploaded:
                leaf_img = Image.open(uploaded)
                img_name = uploaded.name
        else:
            c1, c2 = st.columns(2)
            selected_class = c1.selectbox("Condition", list(CLASS_FOLDERS.keys()))
            class_dir = DATASET_DIR / CLASS_FOLDERS[selected_class]
            if class_dir.exists():
                samples = sorted(list(class_dir.glob("*.*")))[:8]
                if samples:
                    picked_file = c2.selectbox("Sample", samples, format_func=lambda x: f"Leaf {samples.index(x) + 1}")
                    leaf_img = Image.open(picked_file)
                    img_name = picked_file.name

        if leaf_img:
            st.image(leaf_img, width="stretch")
        else:
            st.caption("Take a photo, upload an image or pick a dataset sample to start.")

    with col_result:
        st.markdown("### Diagnosis & treatment")
        if leaf_img and model:
            res = predict_leaf_disease(leaf_img)
            label = res["label"]
            risk_label = clean(T["risk_levels"].get(label, label))
            tone = {"Early Blight": "#B7791F", "Late Blight": "#B23A2E", "Healthy": "#2F6B3B"}[label]
            actions_html = "".join(f"<li>{act}</li>" for act in T["actions"].get(label, []))

            st.markdown(
                f"""
                <div class="result" style="--tone: {tone};">
                    <p class="risk">{risk_label}</p>
                    <h2>{label}</h2>
                    <p class="summary">{T['summary'].get(label, '')}</p>
                    <p class="eyebrow">Treatment plan</p>
                    <ol>{actions_html}</ol>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m_col1, m_col2 = st.columns(2)
            m_col1.metric(T["confidence"], f"{res['conf']:.1f}%")
            m_col2.metric(T["latency"], f"{res['lat']:.1f} ms")

            st.markdown("#### Probability by class")
            st.dataframe(
                res["scores"],
                hide_index=True,
                width="stretch",
                column_config={"Probability (%)": st.column_config.ProgressColumn("Probability (%)", min_value=0, max_value=100, format="%.1f%%")},
            )

with tab_data:
    st.subheader("Dataset")
    st.markdown("""
    - **Current Phase 1 Specialist:** *Solanum tuberosum* (Potato) with **2,152 leaf images (PlantVillage)**.
    - **Class Breakdown:** Early Blight (1,000), Late Blight (1,000), Healthy Foliage (152).
    - **Phase 2 Expansion:** Tomato, Wheat, Corn using the same Transfer Learning architecture.
    """)
    if (BASE_DIR / "figures" / "dataset_split.png").exists():
        st.image(str(BASE_DIR / "figures" / "dataset_split.png"), width="stretch")

with tab_lab:
    st.subheader("Training setup")
    st.markdown("""
    - **Backbone:** MobileNetV2 with Depthwise Separable Convolutions
    - **Resolution:** $128 \times 128 \times 3$ RGB
    - **Training:** Two-stage fine-tuning (head first, then last 30 layers at lr 1e-5) + Class Weights + Dropout (0.3) + Data Augmentation
    - **Evaluation:** Stratified 70/15/15 split; 323-image held-out test set; 3 seeds
    """)
    if TRAINING_CURVES.exists():
        st.image(str(TRAINING_CURVES), caption="Accuracy and loss (seed 42; fine-tuning starts at epoch 11)", width="stretch")

with tab_charts:
    st.subheader("Evaluation & benchmark")
    r1, r2 = st.columns(2)
    if CONFUSION_MATRIX.exists():
        r1.image(str(CONFUSION_MATRIX), caption="Confusion Matrix (held-out test set)", width="stretch")
    if ROC_CURVE.exists():
        r2.image(str(ROC_CURVE), caption="Multi-Class ROC Curves", width="stretch")
    
    st.divider()
    if BENCHMARK_CHART.exists():
        st.image(str(BENCHMARK_CHART), caption="6 models trained on the same split: accuracy, size and CPU time", width="stretch")
