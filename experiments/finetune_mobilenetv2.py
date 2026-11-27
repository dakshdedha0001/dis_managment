"""
Stage-2 experiment: two-stage fine-tuning of MobileNetV2 on the SAME split as
defensible_benchmark.py (experiments/results/splits.csv). Test set still untouched
until the final evaluation.

Stage 1: frozen backbone, train the head (lr 5e-4, up to 15 epochs, early stopping on val).
Stage 2: unfreeze the last 30 backbone layers (BatchNorm layers stay frozen), lr 1e-5, up to 15 epochs.

3 seeds -> mean +/- std. Seed-42 model saved as experiments/results/mobilenetv2_finetuned.keras
"""
import os, sys, json, time, csv
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             confusion_matrix, roc_auc_score, classification_report)
from sklearn.utils import class_weight
from PIL import Image

# Metal plugin aborts when the backbone is unfrozen and recompiled; run on CPU (M4) instead.
tf.config.set_visible_devices([], "GPU")
Adam = optimizers.legacy.Adam

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from defensible_benchmark import make_aug, set_seed, IMG, BATCH, ROOT, OUT

rows = list(csv.DictReader(open(os.path.join(OUT, "splits.csv"))))
CLASSES = sorted({r["label"] for r in rows})


def load(split):
    rs = [r for r in rows if r["split"] == split]
    X = np.stack([np.asarray(Image.open(os.path.join(ROOT, r["path"])).convert("RGB").resize((IMG, IMG))) for r in rs])
    y = np.array([CLASSES.index(r["label"]) for r in rs])
    return X, y


Xtr, ytr = load("train"); Xva, yva = load("val"); Xte, yte = load("test")
cw = dict(enumerate(class_weight.compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)))


def run(seed, save):
    set_seed(seed); tf.keras.backend.clear_session()
    base = tf.keras.applications.MobileNetV2(include_top=False, weights="imagenet", input_shape=(IMG, IMG, 3))
    base.trainable = False
    inp = layers.Input((IMG, IMG, 3))
    x = make_aug()(inp)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(3, activation="softmax")(x)
    m = models.Model(inp, out)
    es = lambda: callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    m.compile(Adam(5e-4), "sparse_categorical_crossentropy", metrics=["accuracy"])
    h1 = m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=15, batch_size=BATCH, class_weight=cw, callbacks=[es()], verbose=2)
    base.trainable = True
    for l in base.layers[:-30]:
        l.trainable = False
    for l in base.layers:
        if isinstance(l, layers.BatchNormalization):
            l.trainable = False
    m.compile(Adam(1e-5), "sparse_categorical_crossentropy", metrics=["accuracy"])
    h2 = m.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=15, batch_size=BATCH, class_weight=cw, callbacks=[es()], verbose=2)
    probs = m.predict(Xte, verbose=0); pred = probs.argmax(1)
    path = os.path.join(OUT, "mobilenetv2_finetuned.keras" if save else "_tmp_ft.keras")
    m.save(path); size = os.path.getsize(path) / 1024 ** 2
    with tf.device("/CPU:0"):
        one = tf.constant(Xte[:1].astype("float32"))
        for _ in range(10): m(one, training=False)
        lats = []
        for _ in range(100):
            t = time.perf_counter(); m(one, training=False); lats.append((time.perf_counter() - t) * 1000)
    if not save: os.remove(path)
    hist = {k: [float(v) for v in h1.history[k] + h2.history.get(k, [])] for k in ("loss", "accuracy", "val_loss", "val_accuracy")}
    return {
        "model": "MobileNetV2 fine-tuned (proposed)", "seed": seed,
        "accuracy": accuracy_score(yte, pred), "macro_f1": f1_score(yte, pred, average="macro"),
        "macro_precision": precision_score(yte, pred, average="macro"),
        "macro_recall": recall_score(yte, pred, average="macro"),
        "roc_auc_ovr": roc_auc_score(np.eye(3)[yte], probs, multi_class="ovr"),
        "per_class_recall": dict(zip(CLASSES, recall_score(yte, pred, average=None).round(4).tolist())),
        "per_class_precision": dict(zip(CLASSES, precision_score(yte, pred, average=None).round(4).tolist())),
        "confusion_matrix": confusion_matrix(yte, pred).tolist(),
        "report": classification_report(yte, pred, target_names=CLASSES, digits=4),
        "params": int(m.count_params()), "size_mb": size,
        "cpu_latency_ms": float(np.mean(lats)), "cpu_latency_p95_ms": float(np.percentile(lats, 95)),
        "stage1_epochs": len(h1.history["loss"]), "stage2_epochs": len(h2.history["loss"]),
        "history": hist,
        "test_probs": probs.tolist() if save else None, "test_true": yte.tolist() if save else None,
    }


res = []
for s in (42, 7, 123):
    r = run(s, s == 42); res.append(r)
    print("FT", s, r["accuracy"], r["macro_f1"], r["per_class_recall"])
    json.dump(res, open(os.path.join(OUT, "finetune_results.json"), "w"), indent=1)

m = tf.keras.models.load_model(os.path.join(OUT, "mobilenetv2_finetuned.keras"))
conv = tf.lite.TFLiteConverter.from_keras_model(m)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.target_spec.supported_types = [tf.float16]
tfl = conv.convert()
open(os.path.join(OUT, "mobilenetv2_finetuned_fp16.tflite"), "wb").write(tfl)
json.dump({"runs": res, "tflite_fp16_mb": len(tfl) / 1024 ** 2},
          open(os.path.join(OUT, "finetune_results.json"), "w"), indent=1)
print("DONE")
