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
TRAINING_CURVES = BASE_DIR / "figures" / "app" / "training_curves.png"
CONFUSION_MATRIX = BASE_DIR / "figures" / "app" / "confusion_matrix.png"
ROC_CURVE = BASE_DIR / "figures" / "app" / "roc_curves.png"
BENCHMARK_CHART = BASE_DIR / "figures" / "app" / "benchmark.png"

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
    initial_sidebar_state="auto",
)

import re, base64, io
_EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍]+")
def clean(text):
    """Strip emoji so labels read as plain text."""
    return _EMOJI.sub("", text).strip()

HERO_LEAVES = [("Early Blight", "Potato___Early_blight", "001187a0-57ab-4329-baff-e7246a9edeb0___RS_Early.B 8178.JPG", "99.6%"),
               ("Late Blight", "Potato___Late_blight", "0051e5e8-d1c4-4a84-bf3a-a426cdad6285___RS_LB 4640.JPG", "97.3%"),
               ("Healthy", "Potato___healthy", "00fc2ee5-729f-4757-8aeb-65c3355874f2___RS_HL 1864.JPG", "94.2%")]

@st.cache_data(show_spinner=False)
def leaf_b64(folder, name):
    path = DATASET_DIR / folder / name
    if not path.exists():
        files = sorted((DATASET_DIR / folder).glob("*.*"))
        if not files:
            return ""
        path = files[0]
    img = Image.open(path).convert("RGB").resize((240, 240))
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()

# --- SIDEBAR ---
with st.sidebar:
    st.markdown('<div class="brand"><span class="mark"></span><span>Crop<em>DM</em></span></div>', unsafe_allow_html=True)
    selected_lang = st.selectbox("Language / भाषा", list(TRANSLATIONS.keys()), index=0)
    T = TRANSLATIONS[selected_lang]
    st.markdown(
        """
        <div class="spec">
            <p class="eyebrow">Model card</p>
            <dl>
                <dt>Backbone</dt><dd>MobileNetV2 · fine-tuned</dd>
                <dt>Test accuracy</dt><dd>98.1% <span>± 0.7 · 3 seeds</span></dd>
                <dt>Macro F1 · ROC-AUC</dt><dd>0.956 <span>·</span> 0.9986</dd>
                <dt>Size</dt><dd>9.8 MB <span>· 4.6 MB TFLite</span></dd>
                <dt>CPU time</dt><dd>3.3 ms <span>per image</span></dd>
                <dt>Test set</dt><dd>323 unseen images</dd>
            </dl>
        </div>
        <div class="team">
            <p class="eyebrow">Team</p>
            <p>Daksh Dedha <span>2K23CSUN01201</span></p>
            <p>Gaurav Negi <span>2K23CSUN01206</span></p>
            <p class="mentor">Mentor · Dr. Urmila, Associate Professor, CST</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- STYLING (light, professional) ---
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;1,6..72,400;1,6..72,500&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
        :root {
            --bg: #FAF9F6; --panel: #FFFFFF; --panel-2: #F4F2EC; --line: #E6E2D8; --line-2: #D6D0C2;
            --text: #16181A; --muted: #55534E; --faint: #8A877F; --accent: #2F5D3A;
        }
        html, body, .stApp, p, li, label, input, textarea, button, [data-baseweb], .stMarkdown {
            font-family: 'IBM Plex Sans', system-ui, sans-serif;
        }
        .stApp { background: var(--bg); color: var(--text); }
        header[data-testid="stHeader"] { background: transparent; }
        .block-container { padding-top: 2.2rem; max-width: 1240px; }
        h1, h2, h3, h4, .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
            font-family: 'Newsreader', Georgia, serif !important; color: var(--text) !important;
            font-weight: 400 !important; letter-spacing: -0.015em;
        }
        h3 { font-size: 1.55rem !important; }
        code { font-family: 'IBM Plex Mono', monospace !important; }
        [data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace !important; color: var(--text); font-size: 1.6rem; }
        [data-testid="stMetricLabel"] p { color: var(--muted) !important; font-size: 0.8rem; }
        .eyebrow { font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; letter-spacing: 0.14em; text-transform: uppercase;
                   color: var(--faint); margin: 0 0 10px; font-weight: 500; }

        /* sidebar */
        [data-testid="stSidebar"] { background: #F4F2EC !important; border-right: 1px solid var(--line); }
        .brand { display: flex; align-items: center; gap: 10px; font-family: 'Newsreader', serif; font-size: 1.45rem; color: var(--text); margin: 0 0 1.6rem; }
        .brand em { font-style: italic; color: var(--accent); }
        .brand .mark { width: 14px; height: 14px; border-radius: 50% 0 50% 50%; background: var(--accent); transform: rotate(-45deg); display: inline-block; }
        .spec, .team { margin-top: 1.6rem; padding-top: 1.2rem; border-top: 1px solid var(--line); }
        .spec dl { margin: 0; }
        .spec dt { font-size: 0.74rem; color: var(--faint); margin-top: 11px; }
        .spec dd { margin: 2px 0 0; font-size: 0.92rem; color: var(--text); }
        .spec dd span, .team span { color: var(--muted); font-size: 0.8rem; }
        .team p { margin: 0 0 6px; font-size: 0.9rem; color: var(--text); }
        .team span { font-family: 'IBM Plex Mono', monospace; margin-left: 6px; font-size: 0.74rem; }
        .team .mentor { color: var(--muted); font-size: 0.8rem; margin-top: 10px; }

        /* hero */
        .hero { position: relative; overflow: hidden; border: 1px solid var(--line); border-radius: 18px; box-shadow: 0 1px 2px rgba(22,24,26,0.04), 0 12px 32px -12px rgba(22,24,26,0.10); padding: 2.4rem 2.6rem 2.2rem;
                margin-bottom: 2rem;
                background:
                    radial-gradient(900px 420px at 90% -20%, rgba(47,93,58,0.09), transparent 60%),
                    var(--panel); }
        .hero::after { content: ""; position: absolute; inset: 0; pointer-events: none;
                       background: linear-gradient(180deg, rgba(255,255,255,0.0) 0%, rgba(255,255,255,0.9) 22%, var(--panel) 100%); }
        .hero > * { position: relative; z-index: 1; }
        .hero-top { display: flex; flex-wrap: wrap; gap: 8px; justify-content: space-between; align-items: center; margin-bottom: 2.6rem; }
        .chip { font-family: 'IBM Plex Mono', monospace; font-size: 0.7rem; letter-spacing: 0.12em; text-transform: uppercase; color: var(--muted);
                border: 1px solid var(--line-2); border-radius: 999px; padding: 5px 12px; }
        .chip i { display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: var(--accent); margin-right: 8px; vertical-align: middle; }
        .hero-grid { display: grid; grid-template-columns: 1.25fr 1fr; gap: 3rem; align-items: end; }
        .hero h1 { font-size: clamp(2.6rem, 5vw, 4.4rem) !important; line-height: 0.98 !important; margin: 0 0 1.1rem !important; padding: 0 !important; }
        .hero h1 em { font-style: italic; color: var(--accent); }
        .hero .lede { color: var(--muted); font-size: 1.05rem; line-height: 1.6; max-width: 34rem; margin: 0; }
        .facts { display: grid; grid-template-columns: repeat(4, auto); justify-content: start; gap: 0; margin-top: 2.2rem; border-top: 1px solid var(--line); padding-top: 1.2rem; }
        .fact { padding: 0 1.8rem; border-left: 1px solid var(--line); }
        .fact:first-child { padding-left: 0; border-left: none; }
        .fact b { display: block; font-family: 'IBM Plex Mono', monospace; font-weight: 500; font-size: 1.45rem; color: var(--text); }
        .fact small { font-size: 0.76rem; color: var(--faint); }
        .specimens { border: 1px solid var(--line-2); border-radius: 14px; padding: 1rem; background: var(--panel-2); }
        .specimens .cap { display: flex; justify-content: space-between; margin-bottom: 0.8rem; }
        .specimens .row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
        .leaf { margin: 0; }
        .leaf img { width: 100%; aspect-ratio: 1; object-fit: cover; border-radius: 8px; display: block; filter: saturate(0.9); }
        .leaf figcaption { margin-top: 8px; font-size: 0.82rem; color: var(--text); }
        .leaf figcaption span { display: block; font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: var(--faint); margin-top: 2px; }
        @media (max-width: 900px) {
            .hero { padding: 1.6rem 1.3rem; } .hero-grid { grid-template-columns: 1fr; gap: 1.6rem; }
            .facts { grid-template-columns: repeat(2, auto); row-gap: 1rem; } .fact:nth-child(3) { padding-left: 0; border-left: none; }
            .hero-top { margin-bottom: 1.6rem; }
        }

        /* tabs */
        .stTabs [data-baseweb="tab-list"] { gap: 2rem; border-bottom: 1px solid var(--line); }
        .stTabs [data-baseweb="tab"] { background: transparent !important; padding: 12px 0 !important; }
        .stTabs [data-baseweb="tab"] p { font-size: 0.95rem; color: var(--faint); }
        .stTabs [aria-selected="true"] p { color: var(--text) !important; }
        .stTabs [data-baseweb="tab-highlight"] { background: var(--accent) !important; height: 2px; }
        .stTabs [data-baseweb="tab-border"] { display: none; }

        /* result */
        .result { border: 1px solid var(--line); border-radius: 14px; background: var(--panel); box-shadow: 0 10px 28px -16px rgba(22,24,26,0.14); padding: 1.4rem 1.5rem; margin: 0.4rem 0 1.2rem; position: relative; }
        .result::before { content: ""; position: absolute; left: 0; top: 18px; bottom: 18px; width: 3px; border-radius: 3px; background: var(--tone); }
        .result .risk { font-family: 'IBM Plex Mono', monospace; color: var(--tone); font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase; margin: 0; }
        .result h2 { font-size: 2.5rem !important; margin: 6px 0 8px !important; padding: 0 !important; }
        .result .summary { color: var(--muted); font-size: 0.98rem; line-height: 1.6; margin: 0 0 1.2rem; }
        .result ol { margin: 0; padding-left: 0; list-style: none; counter-reset: step; }
        .result li { counter-increment: step; display: grid; grid-template-columns: 2rem 1fr; padding: 10px 0; border-top: 1px solid var(--line); color: var(--text); font-size: 0.95rem; }
        .result li::before { content: counter(step, decimal-leading-zero); font-family: 'IBM Plex Mono', monospace; color: var(--faint); font-size: 0.8rem; padding-top: 2px; }
        .figure { border: 1px solid var(--line); border-radius: 14px; background: #FFFFFF; padding: 0.9rem; }
        [data-testid="stImage"] img { border-radius: 10px; }
        [data-testid="stCaptionContainer"], .stCaption { color: var(--faint) !important; }
        hr { border-color: var(--line) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

_title = T["title"].split(" ")
title_html = (" ".join(_title[:-1]) + f" <em>{_title[-1]}</em>") if len(_title) > 1 else T["title"]
leaves_html = "".join(
    f'<figure class="leaf"><img src="data:image/jpeg;base64,{leaf_b64(folder, name)}" alt="{lab}">'
    f'<figcaption>{lab}<span>recall {rec}</span></figcaption></figure>'
    for lab, folder, name, rec in HERO_LEAVES)
st.markdown(
    f"""
    <section class="hero">
        <div class="hero-top">
            <span class="chip"><i></i>Capstone ID 33</span>
            <span class="chip">Manav Rachna University · 2026-27</span>
        </div>
        <div class="hero-grid">
            <div>
                <p class="eyebrow">Potato leaf disease detection</p>
                <h1>{title_html}</h1>
                <p class="lede">{T['subtitle']}</p>
                <div class="facts">
                    <div class="fact"><b>98.1%</b><small>test accuracy</small></div>
                    <div class="fact"><b>9.8 MB</b><small>model size</small></div>
                    <div class="fact"><b>3.3 ms</b><small>per image · CPU</small></div>
                    <div class="fact"><b>4</b><small>languages</small></div>
                </div>
            </div>
            <div class="specimens">
                <div class="cap"><span class="eyebrow" style="margin:0">Fig. 1 · Classes</span><span class="eyebrow" style="margin:0">Held-out recall</span></div>
                <div class="row">{leaves_html}</div>
            </div>
        </div>
    </section>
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
            tone = {"Early Blight": "#A8741A", "Late Blight": "#B4432F", "Healthy": "#2F5D3A"}[label]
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

def stat_row(items):
    st.markdown('<div class="facts" style="margin:0 0 1.6rem;border:none;padding:0">' + "".join(
        f'<div class="fact"><b>{v}</b><small>{l}</small></div>' for v, l in items) + "</div>", unsafe_allow_html=True)

def notes(rows):
    st.markdown('<div class="notes">' + "".join(f"<div><p class='eyebrow'>{k}</p><p>{v}</p></div>" for k, v in rows) + "</div>",
                unsafe_allow_html=True)

st.markdown("""<style>
    .notes > div { padding: 14px 0; border-top: 1px solid var(--line); }
    .notes .eyebrow { margin-bottom: 4px; }
    .notes p:not(.eyebrow) { margin: 0; color: var(--text); font-size: 0.95rem; line-height: 1.55; }
    .tab-intro { color: var(--muted); max-width: 44rem; margin: 0.2rem 0 1.6rem; line-height: 1.6; }
</style>""", unsafe_allow_html=True)

with tab_data:
    st.markdown("### PlantVillage potato leaves")
    st.markdown('<p class="tab-intro">A public, expert-labelled benchmark. The split is fixed and stratified, so every model in this project was trained and tested on exactly the same images.</p>', unsafe_allow_html=True)
    stat_row([("2,152", "images"), ("3", "classes"), ("1,506", "train"), ("323", "validation"), ("323", "test")])
    c1, c2 = st.columns([1.35, 1], gap="large")
    if (BASE_DIR / "figures" / "app" / "dataset_split.png").exists():
        c1.image(str(BASE_DIR / "figures" / "app" / "dataset_split.png"), width="stretch")
    with c2:
        notes([("Classes", "Early Blight 1,000 · Late Blight 1,000 · Healthy 152"),
               ("Split", "Stratified 70 / 15 / 15 with a fixed seed; file list saved in splits.csv"),
               ("Imbalance", "Healthy is small, so balanced class weights (about 4.7×) are used in training"),
               ("Augmentation", "Random flip, ±20° rotation, 15% zoom and shift to mimic phone photos")])

with tab_lab:
    st.markdown("### Training setup")
    st.markdown('<p class="tab-intro">Transfer learning from ImageNet, trained in two stages so the pretrained features are not destroyed.</p>', unsafe_allow_html=True)
    stat_row([("2.42 M", "parameters"), ("128×128", "input"), ("2", "training stages"), ("3", "random seeds")])
    if TRAINING_CURVES.exists():
        st.image(str(TRAINING_CURVES), width="stretch")
        st.caption("Seed 42 · accuracy and loss · fine-tuning starts at epoch 11; early stopping restores the best epoch")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        notes([("Architecture", "Input 128×128 → augmentation → MobileNetV2 → global average pool → Dense 128 + Dropout 0.3 → Softmax (3)"),
               ("Stage 1", "Backbone frozen, only the new head is trained (Adam, lr 5e-4)")])
    with c2:
        notes([("Stage 2", "Last 30 layers unfrozen at lr 1e-5; BatchNorm stays frozen"),
               ("Stopping", "Early stopping on validation loss; the test set is never used for any decision")])

with tab_charts:
    st.markdown("### Evaluation on unseen images")
    st.markdown('<p class="tab-intro">All numbers come from the 323-image test set. Accuracy is the mean of three training runs, not the best one.</p>', unsafe_allow_html=True)
    stat_row([("98.1%", "accuracy ± 0.7"), ("0.956", "macro F1"), ("0.9986", "ROC-AUC"), ("97.3%", "Late Blight recall")])
    r1, r2 = st.columns(2, gap="large")
    if CONFUSION_MATRIX.exists():
        r1.image(str(CONFUSION_MATRIX), width="stretch")
        r1.caption("314 of 323 correct (seed 42). Main error: 6 Late Blight leaves called Healthy.")
    if ROC_CURVE.exists():
        r2.image(str(ROC_CURVE), width="stretch")
        r2.caption("Every class has AUC above 0.99.")
    st.markdown("### Six models, same conditions")
    st.markdown('<p class="tab-intro">Same split, augmentation, head and training budget for every model. Ours is the most accurate while staying small and fast.</p>', unsafe_allow_html=True)
    if BENCHMARK_CHART.exists():
        st.image(str(BENCHMARK_CHART), width="stretch")
        st.caption("CPU time = median of 200 single-image runs, one model at a time")
