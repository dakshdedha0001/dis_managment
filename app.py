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

import i18n

MIN_CONFIDENCE = 70.0  # below this, ask for a clearer photo (same as the Android app)

st.set_page_config(
    page_title="Crop Disease Management",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="auto",
)

import re, base64, io
HERO_LEAVES = [(0, "Potato___Early_blight", "001187a0-57ab-4329-baff-e7246a9edeb0___RS_Early.B 8178.JPG", "99.6%"),
               (1, "Potato___Late_blight", "0051e5e8-d1c4-4a84-bf3a-a426cdad6285___RS_LB 4640.JPG", "97.3%"),
               (2, "Potato___healthy", "00fc2ee5-729f-4757-8aeb-65c3355874f2___RS_HL 1864.JPG", "94.2%")]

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
    mode = st.selectbox("Language · भाषा · ਭਾਸ਼ਾ", range(len(i18n.MODES)), index=0,
                        format_func=lambda i: i18n.MODES[i][0], key="mode")
    _, LANG, LANG2 = i18n.MODES[mode]


def t(key):
    """Text in the chosen language."""
    return i18n.get(key, LANG)


def b(key, sep="<br>"):
    """HTML text; in a bilingual mode the English line follows in smaller grey text."""
    if LANG2 is None:
        return t(key)
    return f'{t(key)}{sep}<span class="en2">{i18n.get(key, LANG2)}</span>'


def w(key):
    """Plain-text label for widgets: 'local / English' in bilingual mode."""
    return t(key) if LANG2 is None else f"{t(key)} / {i18n.get(key, LANG2)}"


def disease(i, english_in_brackets=True):
    name = t(f"d{i}")
    if LANG != i18n.EN and english_in_brackets:
        name += f" ({i18n.get(f'd{i}', i18n.EN)})"
    return name


with st.sidebar:
    st.markdown(
        f"""
        <div class="spec">
            <p class="eyebrow">{t('model_card')}</p>
            <dl>
                <dt>{t('backbone')}</dt><dd>MobileNetV2 <span>· {t('fine_tuned')}</span></dd>
                <dt>{t('test_acc')}</dt><dd>98.1% <span>± 0.7 · {t('three_runs')}</span></dd>
                <dt>Macro F1 · ROC-AUC</dt><dd>0.956 <span>·</span> 0.9986</dd>
                <dt>{t('size')}</dt><dd>9.8 MB <span>· {t('app_size')}</span></dd>
                <dt>{t('speed')}</dt><dd>3.3 ms <span>{t('per_photo').lower() if LANG == i18n.EN else t('per_photo')}</span></dd>
                <dt>{t('test_set')}</dt><dd>{t('unseen')}</dd>
            </dl>
        </div>
        <div class="team">
            <p class="eyebrow">{t('team')}</p>
            <p>Daksh Dedha <span>2K23CSUN01201</span></p>
            <p>Gaurav Negi <span>2K23CSUN01206</span></p>
            <p class="mentor">{t('mentor')}</p>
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
        .en2 { display: block; color: var(--faint); font-size: 0.82em; font-weight: 400; font-style: normal; margin-top: 2px; }
        .result .conf { color: var(--muted); font-size: 0.9rem; margin: 0 0 1rem; }
        .result .note { color: var(--faint); font-size: 0.84rem; margin: 1rem 0 0; line-height: 1.5; }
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

_title = t("app_name").split(" ")
title_html = (" ".join(_title[:-1]) + f" <em>{_title[-1]}</em>") if len(_title) > 1 else t("app_name")
leaves_html = "".join(
    f'<figure class="leaf"><img src="data:image/jpeg;base64,{leaf_b64(folder, name)}" alt="{i18n.get(f"d{i}", i18n.EN)}">'
    f'<figcaption>{disease(i, False)}<span>{rec} {t("recall")}</span></figcaption></figure>'
    for i, folder, name, rec in HERO_LEAVES)
st.markdown(
    f"""
    <section class="hero">
        <div class="hero-top">
            <span class="chip"><i></i>{t('chip_id')}</span>
            <span class="chip">{t('chip_uni')}</span>
        </div>
        <div class="hero-grid">
            <div>
                <p class="eyebrow">{t('hero_eyebrow')}</p>
                <h1>{title_html}</h1>
                <p class="lede">{b('lede')}</p>
                <div class="facts">
                    <div class="fact"><b>98.1%</b><small>{t('test_acc')}</small></div>
                    <div class="fact"><b>9.8 MB</b><small>{t('model_size')}</small></div>
                    <div class="fact"><b>3.3 ms</b><small>{t('per_photo')}</small></div>
                    <div class="fact"><b>4</b><small>{t('languages')}</small></div>
                </div>
            </div>
            <div class="specimens">
                <div class="cap"><span class="eyebrow" style="margin:0">{t('fig_classes')}</span><span class="eyebrow" style="margin:0">{t('held_recall')}</span></div>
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
    conf = float(preds[top_idx] * 100)
    scores = pd.DataFrame({
        w("col_class"): [disease(i) for i in range(len(CLASS_NAMES))],
        w("col_prob"): [float(p * 100) for p in preds],
    })
    return {"idx": top_idx, "conf": conf, "lat": lat, "scores": scores}

# --- TABS ---
tab_diag, tab_data, tab_lab, tab_charts = st.tabs([w("tab_scan"), w("tab_data"), w("tab_train"), w("tab_reports")])

with tab_diag:
    col_upload, col_result = st.columns([1, 1], gap="large")

    with col_upload:
        st.markdown(f"### {b('choose_leaf', sep=' ')}", unsafe_allow_html=True)
        sources = ["take_photo", "upload", "sample"]
        input_type = st.radio(w("src_label"), sources, index=2, horizontal=True, format_func=w, key="source")

        leaf_img = None

        if input_type == "take_photo":
            camera_file = st.camera_input(w("take_photo"), label_visibility="collapsed")
            if camera_file:
                leaf_img = Image.open(camera_file)
        elif input_type == "upload":
            uploaded = st.file_uploader(w("upload"), type=["jpg", "jpeg", "png"], label_visibility="collapsed")
            if uploaded:
                leaf_img = Image.open(uploaded)
        else:
            c1, c2 = st.columns(2)
            selected_class = c1.selectbox(w("condition"), range(len(CLASS_NAMES)), format_func=disease, key="cls")
            class_dir = DATASET_DIR / CLASS_FOLDERS[CLASS_NAMES[selected_class]]
            if class_dir.exists():
                samples = sorted(list(class_dir.glob("*.*")))[:8]
                if samples:
                    pick = c2.selectbox(w("leaf"), range(len(samples)), format_func=lambda k: f"{t('leaf')} {k + 1}",
                                        key=f"sample{selected_class}")
                    leaf_img = Image.open(samples[pick])

        if leaf_img:
            st.image(leaf_img, width="stretch")
        else:
            st.caption(w("start_hint"))

    with col_result:
        st.markdown(f"### {b('diag_heading', sep=' ')}", unsafe_allow_html=True)
        if leaf_img and model:
            res = predict_leaf_disease(leaf_img)
            idx = res["idx"]
            if res["conf"] < MIN_CONFIDENCE:
                st.markdown(
                    f"""
                    <div class="result" style="--tone: #A8741A;">
                        <h2>{b('unclear_title')}</h2>
                        <p class="summary">{b('unclear_msg')}</p>
                        <p class="note">{b('tip')}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                tone = ["#A8741A", "#B4432F", "#2F5D3A"][idx]
                steps_html = "".join(f"<li><span>{b(f'a{idx}{k}')}</span></li>" for k in range(3))
                sure = "sure_high" if res["conf"] >= 90 else "sure_mid"
                conf_line = f"{t('confidence')}: {res['conf']:.0f}% ({t(sure)})"
                if LANG2 is not None:
                    conf_line += (f'<span class="en2">{i18n.get("confidence", LANG2)}: {res["conf"]:.0f}% '
                                  f'({i18n.get(sure, LANG2)})</span>')
                st.markdown(
                    f"""
                    <div class="result" style="--tone: {tone};">
                        <p class="risk">{t(f'risk{idx}')}</p>
                        <h2>{disease(idx)}</h2>
                        <p class="summary">{b(f'sum{idx}')}</p>
                        <p class="conf">{conf_line}</p>
                        <p class="eyebrow">{b('what_to_do', sep=' · ')}</p>
                        <ol>{steps_html}</ol>
                        <p class="note">{b('disclaimer')}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            m_col1, m_col2 = st.columns(2)
            m_col1.metric(w("confidence"), f"{res['conf']:.1f}%")
            m_col2.metric(w("time_taken"), f"{res['lat']:.1f} ms")

            st.markdown(f"#### {b('prob_heading', sep=' ')}", unsafe_allow_html=True)
            st.dataframe(
                res["scores"],
                hide_index=True,
                width="stretch",
                column_config={w("col_prob"): st.column_config.ProgressColumn(w("col_prob"), min_value=0, max_value=100, format="%.1f%%")},
            )

def stat_row(items):
    st.markdown('<div class="facts" style="margin:0 0 1.6rem;border:none;padding:0">' + "".join(
        f'<div class="fact"><b>{v}</b><small>{b(l)}</small></div>' for v, l in items) + "</div>", unsafe_allow_html=True)

def notes(rows):
    st.markdown('<div class="notes">' + "".join(f"<div><p class='eyebrow'>{b(k, sep=' · ')}</p><p>{v}</p></div>" for k, v in rows) + "</div>",
                unsafe_allow_html=True)

st.markdown("""<style>
    .notes > div { padding: 14px 0; border-top: 1px solid var(--line); }
    .notes .eyebrow { margin-bottom: 4px; }
    .notes p:not(.eyebrow) { margin: 0; color: var(--text); font-size: 0.95rem; line-height: 1.55; }
    .tab-intro { color: var(--muted); max-width: 44rem; margin: 0.2rem 0 1.6rem; line-height: 1.6; }
</style>""", unsafe_allow_html=True)

with tab_data:
    st.markdown(f"### {b('data_h', sep=' ')}", unsafe_allow_html=True)
    st.markdown(f'<p class="tab-intro">{b("data_intro")}</p>', unsafe_allow_html=True)
    stat_row([("2,152", "s_images"), ("3", "s_classes"), ("1,506", "s_train"), ("323", "s_val"), ("323", "s_test")])
    c1, c2 = st.columns([1.35, 1], gap="large")
    if (BASE_DIR / "figures" / "app" / "dataset_split.png").exists():
        c1.image(str(BASE_DIR / "figures" / "app" / "dataset_split.png"), width="stretch")
    with c2:
        notes([("n_classes", f"{disease(0, False)} 1,000 · {disease(1, False)} 1,000 · {disease(2, False)} 152"),
               ("n_split", b("v_split")), ("n_imb", b("v_imb")), ("n_aug", b("v_aug"))])

with tab_lab:
    st.markdown(f"### {b('train_h', sep=' ')}", unsafe_allow_html=True)
    st.markdown(f'<p class="tab-intro">{b("train_intro")}</p>', unsafe_allow_html=True)
    stat_row([("2.42 M", "s_params"), ("128×128", "s_input"), ("2", "s_stages"), ("3", "s_runs")])
    if TRAINING_CURVES.exists():
        st.image(str(TRAINING_CURVES), width="stretch")
        st.caption(w("curves_cap"))
    c1, c2 = st.columns(2, gap="large")
    with c1:
        notes([("n_arch", b("v_arch")), ("n_st1", b("v_st1"))])
    with c2:
        notes([("n_st2", b("v_st2")), ("n_stop", b("v_stop"))])

with tab_charts:
    st.markdown(f"### {b('rep_h', sep=' ')}", unsafe_allow_html=True)
    st.markdown(f'<p class="tab-intro">{b("rep_intro")}</p>', unsafe_allow_html=True)
    st.markdown('<div class="facts" style="margin:0 0 1.6rem;border:none;padding:0">'
                f'<div class="fact"><b>98.1%</b><small>{b("s_acc_pm")}</small></div>'
                '<div class="fact"><b>0.956</b><small>macro F1</small></div>'
                '<div class="fact"><b>0.9986</b><small>ROC-AUC</small></div>'
                f'<div class="fact"><b>97.3%</b><small>{b("lb_recall")}</small></div></div>', unsafe_allow_html=True)
    r1, r2 = st.columns(2, gap="large")
    if CONFUSION_MATRIX.exists():
        r1.image(str(CONFUSION_MATRIX), width="stretch")
        r1.caption(w("cm_cap"))
    if ROC_CURVE.exists():
        r2.image(str(ROC_CURVE), width="stretch")
        r2.caption(w("roc_cap"))
    st.markdown(f"### {b('bench_h', sep=' ')}", unsafe_allow_html=True)
    st.markdown(f'<p class="tab-intro">{b("bench_intro")}</p>', unsafe_allow_html=True)
    if BENCHMARK_CHART.exists():
        st.image(str(BENCHMARK_CHART), width="stretch")
        st.caption(w("bench_cap"))
