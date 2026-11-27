"""Blue-theme figures for the showcase deck, built only from measured results."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "experiments", "results")
FIG = os.path.join(ROOT, "ppt2", "figures")
os.makedirs(FIG, exist_ok=True)
NAVY, BLUE, SKY, GREY, LIGHT = "#0B2A5B", "#1F4E9E", "#8FB3E8", "#6B7280", "#E8EFFA"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 12, "axes.edgecolor": "#C9D3E3",
                     "axes.labelcolor": NAVY, "xtick.color": GREY, "ytick.color": GREY,
                     "axes.spines.top": False, "axes.spines.right": False})
LABELS = ["Early Blight", "Late Blight", "Healthy"]

bench = json.load(open(os.path.join(RES, "results.json")))
ft = json.load(open(os.path.join(RES, "finetune_results.json")))
LAT = json.load(open(os.path.join(RES, "latency.json")))  # clean sequential CPU timing
ft_runs = ft["runs"]; best = ft_runs[0]  # seed 42

# 1. Confusion matrix
cm = np.array(best["confusion_matrix"])
fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
ax.imshow(cm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#FFFFFF", BLUE]))
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{cm[i, j]}\n{cm[i, j] / cm[i].sum():.1%}", ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else NAVY, fontsize=13, fontweight="bold")
ax.set_xticks(range(3), LABELS); ax.set_yticks(range(3), LABELS)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"Confusion Matrix - held-out test set (n={cm.sum()})", color=NAVY, fontweight="bold", pad=12)
for s in ax.spines.values(): s.set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "confusion_matrix.png"), facecolor="white"); plt.close()

# 2. ROC
yt = np.array(best["test_true"]); pr = np.array(best["test_probs"])
fig, ax = plt.subplots(figsize=(6, 5), dpi=300)
for i, c in enumerate([NAVY, BLUE, SKY]):
    f, t, _ = roc_curve(yt == i, pr[:, i]); ax.plot(f, t, color=c, lw=2.2, label=f"{LABELS[i]} (AUC {auc(f, t):.4f})")
ax.plot([0, 1], [0, 1], ls="--", color="#C9D3E3")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("ROC curves (one-vs-rest)", color=NAVY, fontweight="bold"); ax.legend(frameon=False, loc="lower right")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "roc_curves.png"), facecolor="white"); plt.close()

# 3. Training curves
h = best["history"]; ep = np.arange(1, len(h["loss"]) + 1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=300)
for ax, k, t in ((axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Loss")):
    ax.plot(ep, h[k], color=SKY, lw=2.2, label="Train"); ax.plot(ep, h["val_" + k], color=NAVY, lw=2.2, label="Validation")
    s1 = best["stage1_epochs"]; ax.axvline(s1 + 0.5, color=GREY, ls=":", lw=1)
    lo, hi = ax.get_ylim(); ax.text(s1 + 0.7, lo + (hi - lo) * 0.04, "fine-tuning starts", color=GREY, fontsize=9, va="bottom")
    ax.set_title(t, color=NAVY, fontweight="bold"); ax.set_xlabel("Epoch"); ax.legend(frameon=False, loc="center right")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "training_curves.png"), facecolor="white"); plt.close()

# 4. Benchmark bars (accuracy + size)
rows = {}
for r in bench["runs"]:
    rows.setdefault(r["model"], []).append(r)
rows["MobileNetV2 fine-tuned (proposed)"] = ft_runs
names = ["Custom CNN (scratch)", "VGG16", "ResNet50", "EfficientNetB0", "MobileNetV2 (proposed)", "MobileNetV2 fine-tuned (proposed)"]
short = ["Custom CNN", "VGG16", "ResNet50", "EfficientNetB0", "MobileNetV2\n(frozen)", "MobileNetV2\n(fine-tuned, ours)"]
acc = [np.mean([r["accuracy"] for r in rows[n]]) * 100 for n in names]
size = [rows[n][0]["size_mb"] for n in names]
lat = [LAT[n]["median_ms"] for n in names]
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=300)
cols = [SKY] * 5 + [NAVY]
for ax, vals, t, fmt in ((axes[0], acc, "Test accuracy (%)", "{:.1f}"), (axes[1], size, "Saved model size (MB)", "{:.1f}"), (axes[2], lat, "CPU time per image (ms)", "{:.1f}")):
    b = ax.barh(short, vals, color=cols); ax.invert_yaxis(); ax.set_title(t, color=NAVY, fontweight="bold")
    for bar, v in zip(b, vals): ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, " " + fmt.format(v), va="center", color=NAVY, fontsize=10)
    if "accuracy" in t: ax.set_xlim(min(vals) - 5, 101)
    if ax is not axes[0]: ax.set_yticklabels([])
plt.tight_layout(); plt.savefig(os.path.join(FIG, "benchmark.png"), facecolor="white"); plt.close()

# 5. Dataset distribution
sc = bench["split_counts"]; cls = bench["classes"]
fig, ax = plt.subplots(figsize=(7, 4), dpi=300)
left = np.zeros(3)
for s, c in zip(("train", "val", "test"), (NAVY, BLUE, SKY)):
    v = np.array([sc[s][k] for k in cls]); ax.barh(LABELS, v, left=left, color=c, label=s.capitalize()); left += v
for i, tot in enumerate(left): ax.text(tot + 10, i, f"{int(tot)}", va="center", color=NAVY)
ax.invert_yaxis(); ax.legend(frameon=False, ncol=3, loc="lower right"); ax.set_title("Dataset: 2,152 images, stratified 70/15/15 split", color=NAVY, fontweight="bold")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "dataset_split.png"), facecolor="white"); plt.close()

# Summary table
summary = []
for n in names:
    rs = rows[n]; a = [r["accuracy"] for r in rs]; f = [r["macro_f1"] for r in rs]
    summary.append({"model": n, "seeds": len(rs), "acc_mean": float(np.mean(a)), "acc_std": float(np.std(a)),
                    "f1_mean": float(np.mean(f)), "auc": float(np.mean([r["roc_auc_ovr"] for r in rs])),
                    "params_m": rs[0]["params"] / 1e6, "size_mb": rs[0]["size_mb"], "cpu_ms": LAT[n]["median_ms"]})
json.dump({"summary": summary, "best": {k: best[k] for k in ("accuracy", "macro_f1", "roc_auc_ovr", "per_class_recall", "per_class_precision", "confusion_matrix", "report", "size_mb", "cpu_latency_ms", "params")},
           "tflite_fp16_mb": ft["tflite_fp16_mb"], "tflite_ms": LAT["TFLite FP16 MobileNetV2"]["median_ms"], "split_counts": sc},
          open(os.path.join(RES, "summary.json"), "w"), indent=1)
for s in summary: print(s)
print("best", best["accuracy"], best["per_class_recall"], "tflite", ft["tflite_fp16_mb"])
