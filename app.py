from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras import layers, models
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.preprocessing.image import ImageDataGenerator


BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "potato_dataset"
MODEL_PATH = BASE_DIR / "potato_model.keras"
ACCURACY_GRAPH = BASE_DIR / "accuracy_graph.png"
LOSS_GRAPH = BASE_DIR / "loss_graph.png"
CONFUSION_MATRIX = BASE_DIR / "confusion_matrix.png"

IMG_SIZE = (128, 128)
CLASS_NAMES = ["Early Blight", "Late Blight", "Healthy"]
CLASS_FOLDERS = {
    "Early Blight": "Potato___Early_blight",
    "Late Blight": "Potato___Late_blight",
    "Healthy": "Potato___healthy",
}
ADVICE = {
    "Early Blight": {
        "tone": "Moderate risk",
        "color": "#f59e0b",
        "summary": "Brown circular spots are usually controlled well when action starts early.",
        "actions": [
            "Remove infected leaves and avoid overhead watering.",
            "Improve spacing so leaves dry faster after irrigation or rain.",
            "Use a recommended fungicide schedule if infection is spreading.",
        ],
    },
    "Late Blight": {
        "tone": "High risk",
        "color": "#ef4444",
        "summary": "Late blight spreads fast in cool, wet weather and needs quick intervention.",
        "actions": [
            "Isolate badly infected plants and remove diseased foliage carefully.",
            "Keep the field dry where possible and monitor nearby plants daily.",
            "Ask an agriculture expert before applying curative treatment.",
        ],
    },
    "Healthy": {
        "tone": "Low risk",
        "color": "#22c55e",
        "summary": "Leaf looks healthy to the model. Keep monitoring under changing weather.",
        "actions": [
            "Continue balanced watering and avoid leaf wetness overnight.",
            "Check lower leaves weekly for new spots.",
            "Keep tools clean when moving between plants.",
        ],
    },
}


st.set_page_config(
    page_title="Potato Leaf AI Lab",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
        :root {
            --leaf: #1f7a4c;
            --field: #f4f1e8;
            --ink: #17211a;
            --muted: #5c665e;
            --line: rgba(23, 33, 26, .12);
        }
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(86, 135, 82, .20), transparent 28rem),
                linear-gradient(120deg, #f9f7ef 0%, #eef6ef 45%, #f8f3e6 100%);
            color: var(--ink);
        }
        [data-testid="stSidebar"] {
            background: #143522;
        }
        [data-testid="stSidebar"] * {
            color: #f5fff7 !important;
        }
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2rem;
            max-width: 1240px;
        }
        .hero {
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1.4rem 1.6rem;
            background:
                linear-gradient(135deg, rgba(18, 54, 34, .92), rgba(32, 92, 57, .88)),
                url("https://images.unsplash.com/photo-1518977676601-b53f82aba655?auto=format&fit=crop&w=1600&q=80");
            background-size: cover;
            background-position: center;
            color: #f7fff7;
            box-shadow: 0 18px 50px rgba(21, 50, 27, .16);
        }
        .hero h1 {
            margin: 0 0 .3rem 0;
            font-size: 2.45rem;
            line-height: 1.05;
            letter-spacing: 0;
        }
        .hero p {
            max-width: 760px;
            color: rgba(247, 255, 247, .88) !important;
            margin: 0;
            font-size: 1.02rem;
        }
        .metric-row {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: .8rem;
            margin: 1rem 0;
        }
        .mini-card {
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: .9rem 1rem;
            background: rgba(255, 255, 255, .78);
            box-shadow: 0 10px 24px rgba(31, 58, 39, .08);
        }
        .mini-card .label {
            color: var(--muted);
            font-size: .78rem;
            text-transform: uppercase;
            letter-spacing: .08em;
        }
        .mini-card .value {
            font-size: 1.55rem;
            font-weight: 800;
            margin-top: .15rem;
            color: var(--ink);
        }
        .result-panel {
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 1rem;
            background: rgba(255, 255, 255, .86);
            box-shadow: 0 10px 30px rgba(23, 33, 26, .08);
        }
        .result-title {
            font-size: 1.75rem;
            line-height: 1.1;
            font-weight: 850;
            margin-bottom: .15rem;
        }
        .pill {
            display: inline-block;
            border-radius: 999px;
            padding: .25rem .65rem;
            font-size: .78rem;
            font-weight: 800;
            color: #fff;
        }
        .action-list {
            margin: .7rem 0 0 1rem;
            padding: 0;
        }
        .action-list li {
            margin-bottom: .35rem;
        }
        div[data-testid="stMetric"] {
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: .8rem;
            background: rgba(255, 255, 255, .76);
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: .4rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: .55rem .9rem;
            background: rgba(255, 255, 255, .65);
            border: 1px solid var(--line);
        }
        .stTabs [data-baseweb="tab"] p {
            color: var(--ink) !important;
            font-weight: 700;
        }
        .stTabs [aria-selected="true"] {
            background: #1f7a4c !important;
            color: white !important;
        }
        .stTabs [aria-selected="true"] p {
            color: white !important;
        }
        div[role="radiogroup"] label p,
        [data-testid="stWidgetLabel"] p {
            color: var(--ink) !important;
            font-weight: 650;
        }
        @media (max-width: 900px) {
            .metric-row {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .hero h1 {
                font-size: 1.9rem;
            }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def clean_label(folder_name):
    return folder_name.replace("Potato___", "").replace("_", " ").title()


@st.cache_data(show_spinner=False)
def get_dataset_stats():
    rows = []
    total = 0
    for label, folder in CLASS_FOLDERS.items():
        folder_path = DATASET_DIR / folder
        count = 0
        examples = []
        if folder_path.exists():
            files = sorted(
                [
                    p
                    for p in folder_path.iterdir()
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
                ]
            )
            count = len(files)
            examples = files[:8]
        total += count
        rows.append({"Class": label, "Images": count, "Folder": folder, "Examples": examples})
    df = pd.DataFrame(rows)
    return df, total


@st.cache_resource(show_spinner=False)
def load_leaf_model(model_mtime):
    del model_mtime
    if not MODEL_PATH.exists():
        return None
    return load_model(MODEL_PATH, compile=False)


def get_model():
    mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0
    return load_leaf_model(mtime)


def preprocess_pil(img):
    img = ImageOps.exif_transpose(img).convert("RGB")
    resized = img.resize(IMG_SIZE)
    arr = image.img_to_array(resized) / 255.0
    return img, np.expand_dims(arr, axis=0)


def predict_image(img):
    model = get_model()
    if model is None:
        return None
    _, arr = preprocess_pil(img)
    start = perf_counter()
    prediction = model.predict(arr, verbose=0)[0]
    latency_ms = (perf_counter() - start) * 1000
    order = np.argsort(prediction)[::-1]
    top_index = int(order[0])
    return {
        "label": CLASS_NAMES[top_index],
        "confidence": float(prediction[top_index] * 100),
        "latency_ms": latency_ms,
        "scores": pd.DataFrame(
            {
                "Class": [CLASS_NAMES[i] for i in order],
                "Confidence": [float(prediction[i] * 100) for i in order],
            }
        ),
    }


def build_model():
    model = models.Sequential(
        [
            layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
            layers.Conv2D(32, (3, 3), activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(64, (3, 3), activation="relu"),
            layers.MaxPooling2D(),
            layers.Conv2D(128, (3, 3), activation="relu"),
            layers.MaxPooling2D(),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(3, activation="softmax"),
        ]
    )
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def make_generators(batch_size, validation_split, augment):
    if augment:
        datagen = ImageDataGenerator(
            rescale=1.0 / 255,
            validation_split=validation_split,
            rotation_range=18,
            width_shift_range=0.08,
            height_shift_range=0.08,
            zoom_range=0.12,
            horizontal_flip=True,
        )
    else:
        datagen = ImageDataGenerator(rescale=1.0 / 255, validation_split=validation_split)

    train_gen = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        seed=7,
    )
    val_gen = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=7,
    )
    return train_gen, val_gen


def plot_history(history):
    fig_acc, ax_acc = plt.subplots(figsize=(6, 4))
    ax_acc.plot(history.history["accuracy"], label="Training", linewidth=2.5)
    ax_acc.plot(history.history["val_accuracy"], label="Validation", linewidth=2.5)
    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Score")
    ax_acc.grid(alpha=0.25)
    ax_acc.legend()
    fig_acc.tight_layout()
    fig_acc.savefig(ACCURACY_GRAPH, dpi=160)

    fig_loss, ax_loss = plt.subplots(figsize=(6, 4))
    ax_loss.plot(history.history["loss"], label="Training", linewidth=2.5)
    ax_loss.plot(history.history["val_loss"], label="Validation", linewidth=2.5)
    ax_loss.set_title("Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(alpha=0.25)
    ax_loss.legend()
    fig_loss.tight_layout()
    fig_loss.savefig(LOSS_GRAPH, dpi=160)
    return fig_acc, fig_loss


def train_model(epochs, batch_size, validation_split, augment):
    train_gen, val_gen = make_generators(batch_size, validation_split, augment)
    model = build_model()
    history = model.fit(train_gen, validation_data=val_gen, epochs=epochs, verbose=0)
    loss, acc = model.evaluate(val_gen, verbose=0)
    model.save(MODEL_PATH)
    load_leaf_model.clear()
    fig_acc, fig_loss = plot_history(history)
    return {
        "accuracy": float(acc),
        "loss": float(loss),
        "history": history.history,
        "fig_acc": fig_acc,
        "fig_loss": fig_loss,
        "class_indices": train_gen.class_indices,
    }


def render_metric_cards(total_images, model_exists, chart_count, dataset_classes):
    model_status = "Ready" if model_exists else "Missing"
    html = f"""
    <div class="metric-row">
        <div class="mini-card"><div class="label">Leaf Images</div><div class="value">{total_images:,}</div></div>
        <div class="mini-card"><div class="label">Classes</div><div class="value">{dataset_classes}</div></div>
        <div class="mini-card"><div class="label">Model</div><div class="value">{model_status}</div></div>
        <div class="mini-card"><div class="label">Reports</div><div class="value">{chart_count}/3</div></div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_result(result):
    advice = ADVICE[result["label"]]
    st.markdown(
        f"""
        <div class="result-panel">
            <span class="pill" style="background:{advice['color']}">{advice['tone']}</span>
            <div class="result-title">{result['label']}</div>
            <div>{advice['summary']}</div>
            <ul class="action-list">
                {''.join(f'<li>{item}</li>' for item in advice['actions'])}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


stats_df, total_images = get_dataset_stats()
chart_count = sum(p.exists() for p in [ACCURACY_GRAPH, LOSS_GRAPH, CONFUSION_MATRIX])

with st.sidebar:
    st.markdown("## Potato AI Lab")
    st.caption("Upload, predict, train, evaluate.")
    st.divider()
    st.metric("Dataset images", f"{total_images:,}")
    st.metric("Saved model", "Available" if MODEL_PATH.exists() else "Not found")
    st.metric("Image size", f"{IMG_SIZE[0]} x {IMG_SIZE[1]}")
    st.divider()
    st.markdown("### Class order")
    for name in CLASS_NAMES:
        st.write(f"- {name}")

st.markdown(
    """
    <div class="hero">
        <h1>Potato Leaf Disease Intelligence</h1>
        <p>Computer vision dashboard for detecting early blight, late blight, and healthy leaves with live prediction, training, and evaluation in one Streamlit app.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
render_metric_cards(total_images, MODEL_PATH.exists(), chart_count, len(stats_df))

tab_detect, tab_dataset, tab_train, tab_reports, tab_about = st.tabs(
    ["Diagnose", "Dataset", "Training Lab", "Reports", "Project Story"]
)

with tab_detect:
    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        st.subheader("Leaf scan")
        source = st.radio("Image source", ["Upload image", "Use dataset sample"], horizontal=True)
        selected_img = None
        selected_name = None

        if source == "Upload image":
            uploaded_file = st.file_uploader(
                "Drop a potato leaf image",
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed",
            )
            if uploaded_file is not None:
                selected_img = Image.open(uploaded_file)
                selected_name = uploaded_file.name
        else:
            class_choice = st.selectbox("Pick class", list(CLASS_FOLDERS.keys()))
            examples = stats_df.loc[stats_df["Class"] == class_choice, "Examples"].iloc[0]
            if examples:
                sample_path = st.selectbox(
                    "Pick sample",
                    examples,
                    format_func=lambda p: Path(p).name,
                )
                selected_img = Image.open(sample_path)
                selected_name = Path(sample_path).name
            else:
                st.warning("No sample images found for this class.")

        if selected_img is not None:
            preview, _ = preprocess_pil(selected_img)
            st.image(preview, caption=selected_name, width="stretch")
        else:
            st.info("Upload a leaf image or choose a dataset sample to start diagnosis.")

    with right:
        st.subheader("AI diagnosis")
        if selected_img is None:
            st.empty()
        elif not MODEL_PATH.exists():
            st.error("Model file is missing. Train a model from the Training Lab tab first.")
        else:
            result = predict_image(selected_img)
            render_result(result)
            m1, m2 = st.columns(2)
            m1.metric("Confidence", f"{result['confidence']:.2f}%")
            m2.metric("Inference", f"{result['latency_ms']:.0f} ms")
            st.progress(min(result["confidence"] / 100, 1.0))
            st.dataframe(
                result["scores"],
                width="stretch",
                hide_index=True,
                column_config={
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence",
                        format="%.2f%%",
                        min_value=0,
                        max_value=100,
                    )
                },
            )

with tab_dataset:
    st.subheader("Dataset overview")
    chart_df = stats_df[["Class", "Images"]].copy()
    col_a, col_b = st.columns([0.9, 1.1], gap="large")
    with col_a:
        st.dataframe(chart_df, width="stretch", hide_index=True)
        st.bar_chart(chart_df.set_index("Class"))
    with col_b:
        selected_class = st.selectbox("Gallery class", list(CLASS_FOLDERS.keys()), key="gallery_class")
        examples = stats_df.loc[stats_df["Class"] == selected_class, "Examples"].iloc[0]
        if examples:
            cols = st.columns(4)
            for idx, img_path in enumerate(examples[:8]):
                with cols[idx % 4]:
                    st.image(str(img_path), caption=Path(img_path).name[:18], width="stretch")
        else:
            st.warning("No images available.")

with tab_train:
    st.subheader("Train a fresh CNN")
    st.write(
        "Use this when you want to retrain the model from the local dataset and refresh the saved model plus accuracy/loss graphs."
    )
    c1, c2, c3, c4 = st.columns(4)
    epochs = c1.slider("Epochs", min_value=1, max_value=20, value=3)
    batch_size = c2.select_slider("Batch size", options=[8, 16, 32, 64], value=32)
    validation_split = c3.slider("Validation split", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
    augment = c4.toggle("Augmentation", value=True)

    st.warning(
        "Training can take time depending on your laptop. For a classroom demo, 2-3 epochs is usually enough to show the workflow."
    )
    if st.button("Start training", type="primary", width="stretch"):
        if not DATASET_DIR.exists():
            st.error("Dataset folder not found.")
        else:
            progress = st.progress(0)
            status = st.empty()
            status.info("Preparing image generators and CNN...")
            progress.progress(15)
            try:
                with st.spinner("Training model..."):
                    result = train_model(epochs, batch_size, validation_split, augment)
                progress.progress(100)
                status.success("Training completed. Model and graphs were refreshed.")
                r1, r2 = st.columns(2)
                r1.metric("Validation accuracy", f"{result['accuracy'] * 100:.2f}%")
                r2.metric("Validation loss", f"{result['loss']:.4f}")
                g1, g2 = st.columns(2)
                g1.pyplot(result["fig_acc"])
                g2.pyplot(result["fig_loss"])
                st.json(result["class_indices"])
            except Exception as exc:
                status.error(f"Training failed: {exc}")

with tab_reports:
    st.subheader("Model reports")
    r1, r2, r3 = st.columns(3)
    with r1:
        st.markdown("#### Accuracy")
        if ACCURACY_GRAPH.exists():
            st.image(str(ACCURACY_GRAPH), width="stretch")
        else:
            st.info("Run training/evaluation to create this graph.")
    with r2:
        st.markdown("#### Loss")
        if LOSS_GRAPH.exists():
            st.image(str(LOSS_GRAPH), width="stretch")
        else:
            st.info("Run training/evaluation to create this graph.")
    with r3:
        st.markdown("#### Confusion matrix")
        if CONFUSION_MATRIX.exists():
            st.image(str(CONFUSION_MATRIX), width="stretch")
        else:
            st.info("Run evalute.py to create this matrix.")

with tab_about:
    st.subheader("Project story")
    st.markdown(
        """
        This project detects potato leaf condition from an image using a convolutional neural network.
        The app is designed like a practical crop health lab: a user can inspect the dataset, test a leaf,
        retrain the CNN, and show model reports without leaving the Streamlit interface.
        """
    )
    st.markdown("#### Pipeline")
    st.code(
        "Dataset folders -> ImageDataGenerator -> CNN training -> saved .keras model -> Streamlit diagnosis",
        language="text",
    )
    st.markdown("#### Files used")
    st.write(f"- Model: `{MODEL_PATH.name}`")
    st.write(f"- Dataset: `{DATASET_DIR.name}`")
    st.write("- Reports: `accuracy_graph.png`, `loss_graph.png`, `confusion_matrix.png`")
