"""
Defensible benchmark for Crop Disease Management (Potato leaf).

What makes these numbers defensible:
  * One fixed, stratified 70 / 15 / 15 split (seed 42), saved to splits.csv.
  * The TEST set is never used for training, early stopping or checkpoint selection.
  * Every model gets the same images, augmentation, epochs budget, optimiser and early stopping.
  * Size = bytes of the saved .keras file; latency = mean of 100 single-image CPU runs after warm-up.
  * The proposed MobileNetV2 is trained with 3 seeds and reported as mean +/- std.

Run:  python3 experiments/defensible_benchmark.py
Outputs go to experiments/results/.
"""
import os, json, time, random, csv
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             confusion_matrix, roc_auc_score, classification_report)
from sklearn.utils import class_weight
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "potato_dataset")
OUT = os.path.join(ROOT, "experiments", "results")
os.makedirs(OUT, exist_ok=True)
IMG = 128
EPOCHS = 20
BATCH = 32
CLASSES = sorted(os.listdir(DATA))
CLASSES = [c for c in CLASSES if os.path.isdir(os.path.join(DATA, c))]


def set_seed(s):
    random.seed(s); np.random.seed(s); tf.random.set_seed(s)


def load_all():
    paths, labels = [], []
    for i, c in enumerate(CLASSES):
        for f in sorted(os.listdir(os.path.join(DATA, c))):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                paths.append(os.path.join(DATA, c, f)); labels.append(i)
    X = np.stack([np.asarray(Image.open(p).convert("RGB").resize((IMG, IMG))) for p in paths]).astype(np.uint8)
    return np.array(paths), X, np.array(labels)


def make_split(paths, y):
    idx = np.arange(len(y))
    tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=42)
    va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=42)
    with open(os.path.join(OUT, "splits.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "label", "split"])
        for name, ids in (("train", tr), ("val", va), ("test", te)):
            for i in ids:
                w.writerow([os.path.relpath(paths[i], ROOT), CLASSES[y[i]], name])
    return tr, va, te


def make_aug():
  return tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(20 / 360),
    layers.RandomZoom(0.15),
    layers.RandomTranslation(0.15, 0.15),
  ], name="augmentation")


def head(x, n):
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    return layers.Dense(n, activation="softmax")(x)


def build(name, n=3):
    inp = layers.Input((IMG, IMG, 3))
    x = make_aug()(inp)
    if name == "Custom CNN (scratch)":
        x = layers.Rescaling(1 / 255.)(x)
        for f in (32, 64, 128):
            x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
            x = layers.MaxPooling2D()(x)
        out = head(x, n)
        return models.Model(inp, out, name="custom_cnn")
    apps = {
        "VGG16": (tf.keras.applications.VGG16, tf.keras.applications.vgg16.preprocess_input),
        "ResNet50": (tf.keras.applications.ResNet50, tf.keras.applications.resnet50.preprocess_input),
        "EfficientNetB0": (tf.keras.applications.EfficientNetB0, tf.keras.applications.efficientnet.preprocess_input),
        "MobileNetV2 (proposed)": (tf.keras.applications.MobileNetV2, tf.keras.applications.mobilenet_v2.preprocess_input),
    }
    ctor, pre = apps[name]
    base = ctor(include_top=False, weights="imagenet", input_shape=(IMG, IMG, 3))
    base.trainable = False  # same transfer-learning protocol for every backbone
    # Lambda wrapper: VGG16/ResNet50 preprocess uses x[..., ::-1], which Keras cannot serialise as a raw op
    x = layers.Lambda(pre, name='preprocess')(x)
    x = base(x, training=False)
    out = head(x, n)
    return models.Model(inp, out, name=name.split()[0].lower())


def train_eval(name, X, y, tr, va, te, seed, save_path=None):
    set_seed(seed)
    tf.keras.backend.clear_session()
    m = build(name)
    m.compile(optimizers.legacy.Adam(5e-4 if "Custom" not in name else 1e-3),
              "sparse_categorical_crossentropy", metrics=["accuracy"])
    cw = class_weight.compute_class_weight("balanced", classes=np.unique(y[tr]), y=y[tr])
    cbs = [callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
           callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6)]
    t0 = time.time()
    h = m.fit(X[tr], y[tr], validation_data=(X[va], y[va]), epochs=EPOCHS, batch_size=BATCH,
              class_weight=dict(enumerate(cw)), callbacks=cbs, verbose=2)
    train_time = time.time() - t0
    probs = m.predict(X[te], batch_size=64, verbose=0)
    pred = probs.argmax(1)
    yt = y[te]
    path = save_path or os.path.join(OUT, "_tmp_model.keras")
    m.save(path)
    size_mb = os.path.getsize(path) / 1024 ** 2
    with tf.device("/CPU:0"):
        one = tf.constant(X[te][:1].astype("float32"))
        for _ in range(10): m(one, training=False)
        lats = []
        for _ in range(100):
            t = time.perf_counter(); m(one, training=False); lats.append((time.perf_counter() - t) * 1000)
    if not save_path: os.remove(path)
    return {
        "model": name, "seed": seed,
        "accuracy": accuracy_score(yt, pred),
        "macro_f1": f1_score(yt, pred, average="macro"),
        "macro_precision": precision_score(yt, pred, average="macro"),
        "macro_recall": recall_score(yt, pred, average="macro"),
        "roc_auc_ovr": roc_auc_score(np.eye(3)[yt], probs, multi_class="ovr"),
        "per_class_recall": dict(zip(CLASSES, recall_score(yt, pred, average=None).round(4).tolist())),
        "per_class_precision": dict(zip(CLASSES, precision_score(yt, pred, average=None).round(4).tolist())),
        "confusion_matrix": confusion_matrix(yt, pred).tolist(),
        "report": classification_report(yt, pred, target_names=CLASSES, digits=4),
        "params": int(m.count_params()),
        "size_mb": size_mb,
        "cpu_latency_ms": float(np.mean(lats)), "cpu_latency_p95_ms": float(np.percentile(lats, 95)),
        "epochs_run": len(h.history["loss"]), "train_time_s": train_time,
        "history": {k: [float(v) for v in vals] for k, vals in h.history.items()},
        "test_probs": probs.tolist() if save_path else None,
        "test_true": yt.tolist() if save_path else None,
    }


def main():
    # Metal plugin aborts mid-run on this Mac; CPU (Apple M4) is stable and fast enough.
    tf.config.set_visible_devices([], "GPU")
    paths, X, y = load_all()
    tr, va, te = make_split(paths, y)
    counts = {s: {c: int((y[ids] == i).sum()) for i, c in enumerate(CLASSES)}
              for s, ids in (("train", tr), ("val", va), ("test", te))}
    print("Split counts:", json.dumps(counts))
    rp = os.path.join(OUT, "results.json")
    results = json.load(open(rp)) if os.path.exists(rp) else {"split_counts": counts, "classes": CLASSES, "runs": []}
    done = {(r["model"], r["seed"]) for r in results["runs"]}

    # Proposed model: 3 seeds, the seed-42 model is saved for the app/report.
    for s in (42, 7, 123):
        if ("MobileNetV2 (proposed)", s) in done: continue
        sp = os.path.join(OUT, "mobilenetv2_seed42.keras") if s == 42 else None
        r = train_eval("MobileNetV2 (proposed)", X, y, tr, va, te, s, sp)
        results["runs"].append(r); print(r["model"], s, r["accuracy"], r["macro_f1"])
        json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=1)

    for name in ("Custom CNN (scratch)", "EfficientNetB0", "ResNet50", "VGG16"):
        if (name, 42) in done: continue
        r = train_eval(name, X, y, tr, va, te, 42)
        results["runs"].append(r); print(r["model"], r["accuracy"], r["macro_f1"], r["size_mb"], r["cpu_latency_ms"])
        json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=1)

    # TFLite (float16) size of the proposed model for the mobile claim
    m = tf.keras.models.load_model(os.path.join(OUT, "mobilenetv2_seed42.keras"))
    conv = tf.lite.TFLiteConverter.from_keras_model(m)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.target_spec.supported_types = [tf.float16]
    tfl = conv.convert()
    open(os.path.join(OUT, "mobilenetv2_fp16.tflite"), "wb").write(tfl)
    results["tflite_fp16_mb"] = len(tfl) / 1024 ** 2
    json.dump(results, open(os.path.join(OUT, "results.json"), "w"), indent=1)
    print("DONE")


if __name__ == "__main__":
    main()
