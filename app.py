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
        "upload_label": "Upload Potato Leaf Image (JPG / PNG)",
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

if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "🌙 Night Mode (Dark)"

# --- SIDEBAR ---
with st.sidebar:
    st.markdown("## 🌿 Crop Management")
    st.caption("Precision AI Diagnostic Platform")
    st.divider()
    
    theme_choice = st.radio(
        "🌓 Display Mode / दृश्य मोड",
        ["🌙 Night Mode (Dark)", "☀️ Day Mode (Light)"],
        index=0 if st.session_state.theme_mode == "🌙 Night Mode (Dark)" else 1,
        key="theme_radio"
    )
    st.session_state.theme_mode = theme_choice
    is_dark = "Night" in theme_choice
    
    st.divider()
    selected_lang = st.selectbox("🌐 Language / भाषा", list(TRANSLATIONS.keys()), index=0)
    T = TRANSLATIONS[selected_lang]
    
    st.divider()
    st.markdown("### 🌾 Target Crop Selection")
    crop_selected = st.selectbox(
        "Active Crop Pipeline",
        ["🥔 Potato (Phase 1 Active)", "🍅 Tomato (Phase 2 Ready)", "🌽 Corn / Maize (Phase 2)", "🌾 Wheat (Phase 2)"],
        index=0
    )
    
    st.divider()
    st.markdown("### ⚡ Model Specifications")
    st.write("• **Backbone:** `MobileNetV2`")
    st.write("• **Model Size:** `9.75 MB`")
    st.write("• **Test Accuracy:** `98.1% ± 0.7` (held-out test set, 3 seeds)")
    st.write("• **Inference Latency:** `3.3 ms / image (CPU)`")

# --- STYLING ---
if is_dark:
    st.markdown(
        """
        <style>
            .stApp {
                background: linear-gradient(135deg, #090d16 0%, #0f172a 50%, #0d1e18 100%);
                color: #f1f5f9;
            }
            [data-testid="stSidebar"] {
                background: #09130e !important;
                border-right: 1px solid rgba(16, 185, 129, 0.2);
            }
            [data-testid="stSidebar"] * {
                color: #f1f5f9 !important;
            }
            .hero-container {
                background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(6, 78, 59, 0.4) 100%);
                border: 1px solid rgba(16, 185, 129, 0.35);
                border-radius: 14px;
                padding: 1.6rem 2rem;
                margin-bottom: 1.5rem;
                box-shadow: 0 12px 30px rgba(0, 0, 0, 0.4);
            }
            .hero-title {
                color: #34d399 !important;
                font-size: 2.3rem;
                font-weight: 800;
                margin: 0 0 6px 0;
            }
            .hero-sub {
                color: #94a3b8 !important;
                font-size: 1.05rem;
                margin: 0;
            }
            .metric-badge {
                display: inline-block;
                background: rgba(16, 185, 129, 0.2);
                border: 1px solid rgba(52, 211, 153, 0.4);
                color: #a7f3d0 !important;
                padding: 4px 12px;
                border-radius: 999px;
                font-size: 0.85rem;
                font-weight: 700;
                margin-right: 8px;
                margin-top: 10px;
            }
            .stTabs [data-baseweb="tab"] {
                background: rgba(15, 23, 42, 0.6) !important;
                border: 1px solid rgba(255, 255, 255, 0.08) !important;
                border-radius: 8px;
                padding: 8px 16px;
                color: #94a3b8 !important;
            }
            .stTabs [aria-selected="true"] {
                background: #059669 !important;
                color: #ffffff !important;
                border: 1px solid #10b981 !important;
            }
        </style>
        """,
        unsafe_allow_html=True
    )
else:
    st.markdown(
        """
        <style>
            .stApp {
                background: linear-gradient(135deg, #f8fafc 0%, #f0fdf4 50%, #fdfbf7 100%);
                color: #0f172a;
            }
            [data-testid="stSidebar"] {
                background: #0f291e !important;
                border-right: 1px solid rgba(22, 101, 52, 0.2);
            }
            [data-testid="stSidebar"] * {
                color: #f1fdf5 !important;
            }
            .hero-container {
                background: linear-gradient(135deg, #0f291e 0%, #166534 100%);
                border: 1px solid rgba(22, 101, 52, 0.25);
                border-radius: 14px;
                padding: 1.6rem 2rem;
                margin-bottom: 1.5rem;
                box-shadow: 0 12px 30px rgba(15, 41, 30, 0.12);
            }
            .hero-title {
                color: #ffffff !important;
                font-size: 2.3rem;
                font-weight: 800;
                margin: 0 0 6px 0;
            }
            .hero-sub {
                color: #dcfce7 !important;
                font-size: 1.05rem;
                margin: 0;
            }
            .metric-badge {
                display: inline-block;
                background: rgba(255, 255, 255, 0.2);
                border: 1px solid rgba(255, 255, 255, 0.4);
                color: #ffffff !important;
                padding: 4px 12px;
                border-radius: 999px;
                font-size: 0.85rem;
                font-weight: 700;
                margin-right: 8px;
                margin-top: 10px;
            }
            .stTabs [data-baseweb="tab"] {
                background: #ffffff !important;
                border: 1px solid #cbd5e1 !important;
                border-radius: 8px;
                padding: 8px 16px;
                color: #334155 !important;
            }
            .stTabs [aria-selected="true"] {
                background: #166534 !important;
                color: #ffffff !important;
                border: 1px solid #166534 !important;
            }
        </style>
        """,
        unsafe_allow_html=True
    )

st.markdown(
    f"""
    <div class="hero-container">
        <div class="hero-title">🌿 {T['title']}</div>
        <div class="hero-sub">{T['subtitle']}</div>
        <div>
            <span class="metric-badge">🥔 Primary Crop: Potato Specialist</span>
            <span class="metric-badge">⚡ 98.1% Test Accuracy</span>
            <span class="metric-badge">⏱️ 3.3 ms CPU Latency</span>
            <span class="metric-badge">🌐 Multilingual Advisory</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource(show_spinner=False)
def load_deep_model():
    if MODEL_PATH.exists():
        m = load_model(MODEL_PATH, compile=False)
        m(np.zeros((1, *IMG_SIZE, 3), dtype="float32"), training=False)  # warm-up so the first scan is not slow
        return m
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
    preds = model(arr, training=False).numpy()[0]
    lat = (perf_counter() - t0) * 1000
    top_idx = int(np.argmax(preds))
    label = CLASS_NAMES[top_idx]
    conf = float(preds[top_idx] * 100)
    scores = pd.DataFrame({
        "Class Condition": CLASS_NAMES,
        "Probability (%)": [float(p * 100) for p in preds]
    })
    return {"label": label, "conf": conf, "lat": lat, "scores": scores}

# --- 4 CLEAN TABS (DEFENSE TAB REMOVED AS REQUESTED) ---
tab_diag, tab_data, tab_lab, tab_charts = st.tabs([
    f"🔬 {T['scan_title']}",
    f"📊 {T['dataset_tab']}",
    f"🧪 {T['train_tab']}",
    f"📈 {T['reports_tab']}"
])

with tab_diag:
    col_upload, col_result = st.columns([1.05, 0.95], gap="large")
    
    with col_upload:
        st.markdown(f"### 📷 {T['upload_label']}")
        input_type = st.radio("Input Source / इनपुट माध्यम", ["📸 Live Camera Capture", "📁 Upload Image", "🌾 Dataset Sample"], horizontal=True)
        
        leaf_img = None
        img_name = ""
        
        if input_type == "📸 Live Camera Capture":
            camera_file = st.camera_input("Take a photo of the potato leaf / पत्ती की फोटो खींचे", label_visibility="collapsed")
            if camera_file:
                leaf_img = Image.open(camera_file)
                img_name = "Live Camera Photo"
        elif input_type == "📁 Upload Image":
            uploaded = st.file_uploader("Upload leaf JPG/PNG", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
            if uploaded:
                leaf_img = Image.open(uploaded)
                img_name = uploaded.name
        else:
            selected_class = st.selectbox("Condition", list(CLASS_FOLDERS.keys()))
            class_dir = DATASET_DIR / CLASS_FOLDERS[selected_class]
            if class_dir.exists():
                samples = sorted(list(class_dir.glob("*.*")))[:8]
                if samples:
                    picked_file = st.selectbox("Sample", samples, format_func=lambda x: x.name)
                    leaf_img = Image.open(picked_file)
                    img_name = picked_file.name
        
        if leaf_img:
            st.image(leaf_img, caption=f"Selected: {img_name}", use_container_width=True)
        else:
            st.info("👆 Use Camera, Upload an image or pick a demo sample to start diagnosis.")
            
    with col_result:
        st.markdown(f"### 📋 AI Diagnosis & Prescription")
        if leaf_img and model:
            res = predict_leaf_disease(leaf_img)
            label = res["label"]
            risk_label = T["risk_levels"].get(label, label)
            
            color = "#f59e0b" if label == "Early Blight" else ("#ef4444" if label == "Late Blight" else "#10b981")
            card_bg = "rgba(15, 23, 42, 0.85)" if is_dark else "#ffffff"
            text_color = "#f1f5f9" if is_dark else "#1e293b"
            
            actions_list_html = "".join([f"<li style='margin-bottom: 6px; color: {text_color};'>{act}</li>" for act in T["actions"].get(label, [])])
            
            st.markdown(
                f"""
                <div style="background: {card_bg}; border: 2px solid {color}; border-radius: 12px; padding: 1.2rem; box-shadow: 0 10px 30px rgba(0,0,0,0.15); margin-bottom: 1rem;">
                    <div style="background: {color}; color: white; display: inline-block; padding: 4px 12px; border-radius: 999px; font-weight: bold; font-size: 0.85rem; margin-bottom: 8px;">
                        {risk_label}
                    </div>
                    <h2 style="color: {color}; margin: 6px 0 8px 0; font-size: 1.8rem;">{label}</h2>
                    <p style="color: {text_color}; font-size: 0.95rem; margin-bottom: 12px;"><strong>Summary:</strong> {T['summary'].get(label, '')}</p>
                    <div style="background: {'rgba(255,255,255,0.05)' if is_dark else '#f8fafc'}; border: 1px solid {'rgba(255,255,255,0.1)' if is_dark else '#e2e8f0'}; border-radius: 8px; padding: 12px;">
                        <h4 style="margin: 0 0 8px 0; color: {'#34d399' if is_dark else '#166534'};">💡 Actionable Treatment Plan:</h4>
                        <ul style="margin: 0; padding-left: 20px;">
                            {actions_list_html}
                        </ul>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            m_col1, m_col2 = st.columns(2)
            m_col1.metric(T["confidence"], f"{res['conf']:.2f}%")
            m_col2.metric(T["latency"], f"{res['lat']:.1f} ms")
            
            st.markdown("#### Probability Breakdown")
            st.dataframe(
                res["scores"],
                hide_index=True,
                use_container_width=True,
                column_config={"Probability (%)": st.column_config.ProgressColumn("Probability (%)", min_value=0, max_value=100, format="%.2f%%")}
            )

with tab_data:
    st.subheader("🌾 Multi-Crop Dataset Structure")
    st.markdown("""
    - **Current Phase 1 Specialist:** *Solanum tuberosum* (Potato) with **2,152 field images**.
    - **Class Breakdown:** Early Blight (1,000), Late Blight (1,000), Healthy Foliage (152).
    - **Phase 2 Expansion:** Tomato, Wheat, Corn using the same Transfer Learning architecture.
    """)
    if (BASE_DIR / "figures" / "dataset_split.png").exists():
        st.image(str(BASE_DIR / "figures" / "dataset_split.png"), use_container_width=True)

with tab_lab:
    st.subheader("🧪 Training Lab & Hyperparameters")
    st.markdown("""
    - **Backbone:** MobileNetV2 with Depthwise Separable Convolutions
    - **Resolution:** $128 \times 128 \times 3$ RGB
    - **Training:** Two-stage fine-tuning (head first, then last 30 layers at lr 1e-5) + Class Weights + Dropout (0.3) + Data Augmentation
    - **Evaluation:** Stratified 70/15/15 split; 323-image held-out test set; 3 seeds
    """)
    if TRAINING_CURVES.exists():
        st.image(str(TRAINING_CURVES), caption="Accuracy and loss (seed 42; fine-tuning starts at epoch 11)", use_container_width=True)

with tab_charts:
    st.subheader("📈 Statistical Evaluation & Benchmark Reports")
    r1, r2 = st.columns(2)
    if CONFUSION_MATRIX.exists():
        r1.image(str(CONFUSION_MATRIX), caption="Confusion Matrix (held-out test set)", use_container_width=True)
    if ROC_CURVE.exists():
        r2.image(str(ROC_CURVE), caption="Multi-Class ROC Curves", use_container_width=True)
    
    st.divider()
    if BENCHMARK_CHART.exists():
        st.image(str(BENCHMARK_CHART), caption="6 models trained on the same split: accuracy, size and CPU time", use_container_width=True)
