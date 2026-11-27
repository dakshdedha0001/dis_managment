"""Builds ppt2/Project_Defense_Guide.docx from the measured results in experiments/results/summary.json."""
import os, json
from docx import Document
from docx.shared import Pt, RGBColor, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(os.path.join(ROOT, "experiments", "results", "summary.json")))
FIG = os.path.join(ROOT, "ppt2", "figures")
NAVY = RGBColor(0x0B, 0x2A, 0x5B); BLUE = RGBColor(0x1F, 0x4E, 0x9E); GREY = RGBColor(0x55, 0x5F, 0x6D)

summ = {r["model"]: r for r in S["summary"]}
ft = summ["MobileNetV2 fine-tuned (proposed)"]
fz = summ["MobileNetV2 (proposed)"]
best = S["best"]
pc = lambda x: f"{x * 100:.2f}%"
rec = best["per_class_recall"]; prec = best["per_class_precision"]
sc = S["split_counts"]
n_test = sum(sc["test"].values())
cm = best["confusion_matrix"]; correct = sum(cm[i][i] for i in range(3))

doc = Document()
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
for s, size in (("Heading 1", 16), ("Heading 2", 13), ("Title", 26)):
    doc.styles[s].font.color.rgb = NAVY; doc.styles[s].font.size = Pt(size); doc.styles[s].font.name = "Calibri"


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcolor); tcPr.append(sh)


def table(header, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.text = ""; r = c.paragraphs[0].add_run(h); r.bold = True
        r.font.color.rgb = RGBColor(255, 255, 255); shade(c, "0B2A5B")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row): cells[i].text = str(v)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths): row.cells[i].width = Inches(w)
    doc.add_paragraph()


def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        if isinstance(it, tuple):
            r = p.add_run(it[0] + ": "); r.bold = True; r.font.color.rgb = BLUE; p.add_run(it[1])
        else:
            p.add_run(it)


def qa(pairs):
    for q, a in pairs:
        p = doc.add_paragraph(); r = p.add_run("Q. " + q); r.bold = True; r.font.color.rgb = NAVY
        p = doc.add_paragraph(); r = p.add_run("A. "); r.bold = True; p.add_run(a)


def item(title, what, why, alt=None):
    doc.add_heading(title, 2)
    p = doc.add_paragraph(); r = p.add_run("What we used: "); r.bold = True; r.font.color.rgb = BLUE; p.add_run(what)
    p = doc.add_paragraph(); r = p.add_run("Why: "); r.bold = True; r.font.color.rgb = BLUE; p.add_run(why)
    if alt:
        p = doc.add_paragraph(); r = p.add_run("Alternatives we considered: "); r.bold = True; r.font.color.rgb = BLUE; p.add_run(alt)


# ---------- Cover ----------
doc.add_paragraph("Capstone Project Showcase 2026-27").runs[0].font.color.rgb = GREY
doc.add_heading("Crop Disease Management", 0)
p = doc.add_paragraph("AI-powered potato leaf disease detection with multilingual farmer advice")
p.runs[0].font.size = Pt(14); p.runs[0].font.color.rgb = BLUE
doc.add_paragraph("Project Defense Guide: what we used, why we used it, and how to answer questions")
doc.add_paragraph("Team: Daksh Dedha and Gaurav Negi | B.Tech CSE (AI & ML), School of Engineering | Manav Rachna University")

doc.add_heading("1. The project in 60 seconds", 1)
doc.add_paragraph(
    "Farmers lose potato crops to Early Blight and Late Blight because the two diseases look similar early on and "
    "expert help is slow to reach villages. We built a system where a farmer photographs a leaf; a MobileNetV2 deep-learning "
    f"model classifies it as Early Blight, Late Blight or Healthy, and the app shows the diagnosis and a treatment plan in "
    f"English, Hindi, Punjabi or Marathi. On a held-out test set of {n_test} images that the model never saw during training "
    f"or model selection, it scored {pc(ft['acc_mean'])} ± {ft['acc_std']*100:.2f} accuracy (mean of 3 training seeds), "
    f"with a {ft['size_mb']:.1f} MB model that runs in about {ft['cpu_ms']:.1f} ms per image on a laptop CPU ({S['tflite_ms']:.1f} ms as TFLite).")

doc.add_heading("2. Our headline numbers (memorise these)", 1)
table(["Metric", "Value", "How it was measured"], [
    ["Test accuracy (headline)", f"{pc(ft['acc_mean'])} ± {ft['acc_std']*100:.2f}", "Mean of 3 seeds (42, 7, 123): 97.21%, 98.76%, 98.45%"],
    ["Saved seed-42 model", pc(best["accuracy"]), f"{correct} of {n_test} held-out test images correct (the model file we ship)"],
    ["Macro F1-score", f"{ft['f1_mean']:.3f}", "Mean over 3 seeds; average F1 of the 3 classes (treats the small Healthy class fairly)"],
    ["ROC-AUC (one-vs-rest)", f"{ft['auc']:.4f}", "Mean over 3 seeds; how well the model ranks the right class above the others"],
    ["Late Blight recall", "97.3% mean (96.0% in seed-42 model)", "Share of Late Blight leaves the model caught"],
    ["Model size", f"{ft['size_mb']:.1f} MB (.keras), {S['tflite_fp16_mb']:.1f} MB (TFLite FP16)", "File size on disk"],
    ["Parameters", f"{ft['params_m']:.2f} million", "model.count_params()"],
    ["Inference time", f"{ft['cpu_ms']:.1f} ms (Keras), {S['tflite_ms']:.1f} ms (TFLite)", "Median of 200 single-image runs on Apple M4 CPU, nothing else running"],
], [1.9, 1.7, 2.9])

doc.add_heading("Numbers we corrected (and why this makes us stronger)", 2)
doc.add_paragraph(
    "Our earlier draft quoted 99.53% accuracy, 5 languages and a comparison table for VGG16 / ResNet50 / CNN. When we audited it "
    "before the showcase we found three problems, fixed them, and re-ran every experiment:")
bullets([
    ("99.53% was measured on the validation set", "the same images used to pick the best checkpoint, so it was optimistic. "
     "We now keep a separate 15% test set that is only used once, at the very end."),
    ("The comparison table was not measured", "the baseline numbers were typed in from typical literature values. "
     "We have now trained every baseline ourselves on the same split, same augmentation and same training budget."),
    ("Languages", "the app supports 4 languages (English, Hindi, Punjabi, Marathi), not 5. Bengali is future work."),
    ("Architecture description", "the old slides said the deployed model used BatchNorm and fine-tuned 25 layers; the saved file actually had a frozen backbone. "
     "The new proposed model really is fine-tuned (last 30 layers) and is saved as experiments/results/mobilenetv2_finetuned.keras."),
])
doc.add_paragraph("If an examiner asks about the old number, say exactly this: “We noticed our first evaluation reused the "
                  "validation set, so we rebuilt the split with an untouched test set. The honest number is "
                  f"{pc(best['accuracy'])}, and it is reproducible with experiments/finetune_mobilenetv2.py.”")

# ---------- Data ----------
doc.add_heading("3. Data: what and why", 1)
item("Dataset: PlantVillage potato subset",
     "2,152 leaf images in 3 folders: Early Blight 1,000, Late Blight 1,000, Healthy 152.",
     "It is the most widely used public plant-disease benchmark, labelled by plant pathologists, freely available, so our results "
     "can be compared with published work and anyone can reproduce them. Potato was chosen because Late Blight (the disease behind "
     "the Irish famine) can wipe out a field in days and India is the world's second-largest potato producer.",
     "Collecting our own field images (no time or expert labels), PlantDoc (only a few potato images).")
item("Stratified 70 / 15 / 15 split (seed 42)",
     f"Train {sum(sc['train'].values())}, validation {sum(sc['val'].values())}, test {n_test} images; every split keeps the same class ratio. "
     "The exact file list is saved in experiments/results/splits.csv.",
     "Train: the model learns from it. Validation: we use it for early stopping and to pick the learning rate. Test: touched only "
     "once at the end, so the reported score is an honest estimate on unseen leaves. Stratifying keeps the 23 Healthy test images "
     "instead of leaving it to chance.",
     "A plain 80/20 split (what we did first; it mixes model selection with reporting), k-fold cross-validation (more expensive; "
     "we used 3 seeds instead to show stability).")
item("Image size 128 x 128",
     "Every image resized from 256 x 256 to 128 x 128 x 3.",
     "4x fewer pixels means faster training and inference on phones while keeping the lesion patterns visible. MobileNetV2 has "
     "ImageNet weights for 128 px input.",
     "224 x 224 (slightly more detail but ~3x slower).")
item("Data augmentation",
     "Random horizontal flip, rotation ±20°, zoom 15%, shift 15%, applied only while training.",
     "Farmers will photograph leaves at random angles and distances. Augmentation shows the model these variations so it "
     "does not memorise the exact PlantVillage pose, and it reduces overfitting on a small dataset.",
     "Colour jitter / brightness (future work for field lighting).")
item("Class weighting",
     "Loss weights computed with sklearn compute_class_weight('balanced'): Healthy gets about 4.7x the weight of each disease class.",
     "Healthy has only 152 images versus 1,000 per disease. Without weights the model could ignore Healthy and still look accurate. "
     "This is why we also report macro F1, which punishes a model that ignores a small class.",
     "Oversampling Healthy images (duplicates), or SMOTE (not meaningful for images).")

# ---------- Model ----------
doc.add_heading("4. Model: what and why", 1)
item("Transfer learning from ImageNet",
     "MobileNetV2 backbone pre-trained on 1.2 million ImageNet images.",
     "With only ~1,500 training images, training a deep network from scratch overfits. The pre-trained network already knows edges, "
     "textures and shapes; we only teach it what blight lesions look like. Our own from-scratch CNN baseline shows the difference.")
item("MobileNetV2 backbone",
     f"MobileNetV2 (depthwise-separable convolutions + inverted residual blocks), {ft['params_m']:.2f} M parameters.",
     "Designed by Google for phones: depthwise-separable convolutions need roughly 8-9x fewer multiply-adds than normal 3x3 "
     "convolutions. It gave the best balance of accuracy, size and speed in our own benchmark (section 6).",
     "VGG16, ResNet50, EfficientNetB0 and a custom CNN: all trained and compared in section 6.")
item("Classification head",
     "GlobalAveragePooling2D → Dense(128, ReLU) → Dropout(0.3) → Dense(3, Softmax).",
     "Global average pooling turns the 4x4x1280 feature map into one 1280-number vector with zero parameters (Flatten would add "
     "~2.6 M weights and overfit). Dense 128 learns disease-specific combinations. Dropout 0.3 randomly switches off 30% of neurons "
     "during training to prevent overfitting. Softmax outputs 3 probabilities that sum to 1, which we show as confidence.")
item("Two-stage fine-tuning",
     "Stage 1: backbone frozen, only the head trains (Adam, lr 5e-4). Stage 2: last 30 backbone layers unfrozen, "
     "lr 1e-5 (50x smaller), BatchNorm layers kept frozen. Each stage stops early when validation loss stops improving.",
     f"Stage 1 alone (feature extraction) gave {pc(fz['acc_mean'])}; fine-tuning adapts the high-level ImageNet features to leaf lesions and "
     f"raised it to {pc(ft['acc_mean'])}. The tiny learning rate stops the pre-trained weights from being destroyed; frozen BatchNorm "
     "keeps ImageNet statistics stable with small batches.")
item("Training settings",
     "Adam optimiser, sparse categorical cross-entropy loss, batch size 32, early stopping on validation loss (patience 4, best weights restored), "
     "ReduceLROnPlateau in the baseline runs.",
     "Adam adapts the learning rate per weight and converges fast. Cross-entropy is the standard loss for multi-class softmax. "
     "Early stopping picks the epoch with the lowest validation loss, so we never choose by test accuracy.")

# ---------- Results ----------
doc.add_heading("5. Results in detail", 1)
doc.add_paragraph(f"All numbers below are on the {n_test}-image held-out test set (150 Early Blight, 150 Late Blight, 23 Healthy). "
                  "The per-class table and confusion matrix are from the saved seed-42 model (97.21%), the weakest of the three seeds, so we are not cherry-picking.")
table(["Class", "Precision", "Recall", "Meaning"], [
    ["Early Blight", pc(prec["Potato___Early_blight"]), pc(rec["Potato___Early_blight"]), "Fungus Alternaria solani; target-like rings"],
    ["Late Blight", pc(prec["Potato___Late_blight"]), pc(rec["Potato___Late_blight"]), "Oomycete Phytophthora infestans; fast spreading"],
    ["Healthy", pc(prec["Potato___healthy"]), pc(rec["Potato___healthy"]), "Only 23 test images, so one mistake moves this ~4%"],
], [1.3, 1.1, 1.1, 3.0])
doc.add_paragraph("Confusion matrix (rows = actual, columns = predicted; order Early, Late, Healthy):")
table(["", "Pred. Early", "Pred. Late", "Pred. Healthy"],
      [[n] + [str(v) for v in row] for n, row in zip(["Actual Early", "Actual Late", "Actual Healthy"], cm)])
bullets([
    ("Precision", "of all leaves the model called X, how many really were X. High precision = few false alarms, so no needless spraying."),
    ("Recall (sensitivity)", "of all leaves that really were X, how many the model caught. For Late Blight this matters most: a missed case can destroy a field."),
    ("F1-score", "harmonic mean of precision and recall; one number that is low if either is low."),
    ("Macro average", "plain average over the 3 classes, so the small Healthy class counts as much as the big ones."),
    ("ROC-AUC", "probability that the model scores a random positive leaf higher than a random negative one; 1.0 is perfect, 0.5 is guessing."),
    ("Why 3 seeds", "a single run can be lucky. Repeating with different random initialisations and reporting mean ± std shows the result is stable."),
])
doc.add_paragraph("Reading the curves: validation accuracy jumps around in stage 1 because the validation set is small (323 images: one image = 0.3%). "
                  "After fine-tuning starts, loss falls further. The last epoch's spike is why we use early stopping with restore_best_weights.")
for f, cap in (("confusion_matrix.png", "Confusion matrix"), ("roc_curves.png", "ROC curves"), ("training_curves.png", "Training curves")):
    if os.path.exists(os.path.join(FIG, f)):
        doc.add_picture(os.path.join(FIG, f), width=Inches(5.8 if "training" in f else 4.2))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        c = doc.add_paragraph(cap); c.alignment = WD_ALIGN_PARAGRAPH.CENTER; c.runs[0].font.color.rgb = GREY

# ---------- Benchmark ----------
doc.add_heading("6. Comparison with other models (all measured by us)", 1)
doc.add_paragraph("Same split, same augmentation, same head, same optimiser, up to 20 epochs with early stopping. Pre-trained backbones "
                  "were frozen (feature extraction) so the comparison is fair; our proposed model then adds fine-tuning.")
order = ["Custom CNN (scratch)", "VGG16", "ResNet50", "EfficientNetB0", "MobileNetV2 (proposed)", "MobileNetV2 fine-tuned (proposed)"]
nice = {"Custom CNN (scratch)": "Custom 3-layer CNN (from scratch)", "MobileNetV2 (proposed)": "MobileNetV2 (frozen)",
        "MobileNetV2 fine-tuned (proposed)": "MobileNetV2 fine-tuned (OURS)"}
rows = []
for k in order:
    if k in summ:
        r = summ[k]
        acc = pc(r["acc_mean"]) + (f" ± {r['acc_std']*100:.2f}" if r["seeds"] > 1 else "")
        rows.append([nice.get(k, k), acc, f"{r['f1_mean']:.3f}", f"{r['params_m']:.1f} M", f"{r['size_mb']:.1f} MB", f"{r['cpu_ms']:.0f} ms"])
table(["Model", "Test accuracy", "Macro F1", "Params", "Size", "CPU time / image"], rows)
if os.path.exists(os.path.join(FIG, "benchmark.png")):
    doc.add_picture(os.path.join(FIG, "benchmark.png"), width=Inches(6.2)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph("How to read it: choose MobileNetV2 not because it wins every column, but because it gives the best accuracy per MB "
                  "and per millisecond, which is what matters on a farmer's low-cost phone.")

# ---------- Software ----------
doc.add_heading("7. Software, tools and the app", 1)
table(["Tool", "What we used it for", "Why this tool"], [
    ["Python 3", "All code", "Standard language for ML; huge library ecosystem"],
    ["TensorFlow / Keras 2.15", "Building, training, saving the model", "Ready-made MobileNetV2 + ImageNet weights; exports to TFLite for Android"],
    ["scikit-learn", "Stratified split, class weights, all metrics", "Trusted, standard implementations of accuracy, F1, ROC-AUC, confusion matrix"],
    ["NumPy, Pillow", "Loading and resizing images", "Fast arrays; simple image I/O"],
    ["Matplotlib", "Confusion matrix, ROC, training curves, benchmark charts", "Publication-quality plots from the raw results"],
    ["Streamlit (app.py)", "Main farmer web app: camera / upload, diagnosis, confidence, treatment plan, 4 languages", "Pure-Python web UI, camera input built in, quick to deploy"],
    ["Gradio (gradio_app.py)", "Lightweight demo, also runs inside Google Colab", "One-line sharing link for demos"],
    ["Google Colab", "Notebook version of the full pipeline", "Free GPU, examiners can re-run it in the browser"],
    ["TFLite (FP16)", f"Compressed {S['tflite_fp16_mb']:.1f} MB model for Android", "Runs offline on phones; FP16 halves size with negligible accuracy loss"],
    ["Canva", "Presentation and printed project template", "Professional layouts quickly"],
], [1.5, 2.6, 2.4])
item("Multilingual advisory",
     "Diagnosis and treatment text stored for English, हिंदी (Hindi), ਪੰਜਾਬੀ (Punjabi), मराठी (Marathi); the farmer picks the language.",
     "Most small farmers are not comfortable with English. Advice is only useful if the farmer can read it.")
item("Treatment plans shown by the app",
     "Early Blight: remove infected lower leaves, protective fungicide such as Mancozeb or copper oxychloride, avoid overhead watering. "
     "Late Blight: isolate/destroy infected plants quickly, systemic fungicide such as Metalaxyl + Mancozeb, alert neighbouring fields. "
     "Healthy: continue weekly scouting and balanced nutrition.",
     "Turns a prediction into an action. Advice follows standard agricultural extension guidance; the app tells farmers to confirm "
     "dosage with their local Krishi Vigyan Kendra.")

# ---------- Impact ----------
doc.add_heading("8. Impact, sustainability and feasibility (rubric d, f, i)", 1)
bullets([
    ("SDG 2 Zero Hunger", "earlier detection protects yield and farmer income."),
    ("SDG 12 Responsible consumption", "spray only when and what is needed instead of blanket spraying."),
    ("SDG 13 / 15 Environment", "fewer unnecessary fungicide sprays means less chemical run-off into soil and water."),
    ("Low cost", "runs on an existing smartphone or any browser; no special hardware, no per-scan fees."),
    ("Scalable", "the same pipeline retrains for tomato, maize or wheat by swapping the dataset folder."),
])

doc.add_heading("9. Limitations (say these before they are asked)", 1)
bullets([
    "PlantVillage photos are single leaves on a plain background; accuracy on cluttered field photos will be lower. Next step: test on PlantDoc / our own field photos.",
    "Healthy class is small (152 images, 23 in test), so its per-class numbers have wide uncertainty.",
    "Only one crop and three classes; other potato problems (viruses, pests, nutrient deficiency) would be misclassified into one of the three.",
    "The web app needs internet; the offline TFLite Android app is built as a model file but not yet as a full app.",
])
doc.add_heading("10. Future scope", 1)
bullets(["Field-image dataset and test with farmers in Haryana / Punjab",
         "Offline Android app using the TFLite model", "More crops (tomato, maize, wheat) and more classes",
         "Voice output in regional languages for farmers who cannot read", "Grad-CAM heat-maps to show which spots the model looked at"])

# ---------- Team ----------
doc.add_heading("11. Who did what (rubric g)", 1)
table(["Member", "Main responsibilities"], [
    ["Daksh Dedha", "Dataset preparation, model design, training & fine-tuning, benchmarking, evaluation metrics"],
    ["Gaurav Negi", "Streamlit & Gradio apps, multilingual advisory content, UI testing, presentation & project template"],
], [1.6, 4.9])
doc.add_paragraph("Edit this table if your actual split of work was different; both members must be able to explain every section of this guide.")

# ---------- Viva ----------
doc.add_heading("12. Likely viva questions with answers", 1)
qa([
    ("Why did you choose MobileNetV2?",
     f"It is built for phones. In our own benchmark it reached {pc(ft['acc_mean'])} after fine-tuning with only {ft['params_m']:.1f} M parameters and "
     f"{ft['size_mb']:.1f} MB, while VGG16 and ResNet50 are many times larger and slower."),
    ("What is a depthwise-separable convolution?",
     "A normal convolution mixes space and channels in one step. Depthwise-separable splits it into a per-channel 3x3 filter (depthwise) and a "
     "1x1 filter that mixes channels (pointwise). Same idea, roughly 8-9x fewer computations."),
    ("What is transfer learning?",
     "Re-using a network trained on a large dataset (ImageNet) and re-training only the last part on our small dataset. It works because "
     "low-level features like edges and textures are shared across all images."),
    ("How do you know the model is not overfitting?",
     "Training and validation curves stay close, early stopping restores the best validation epoch, and the final score is on a test set the "
     "model never saw. Results are also stable across 3 seeds."),
    ("Your dataset is imbalanced. How did you handle it?",
     "Stratified splitting, balanced class weights in the loss, and reporting macro F1 and per-class recall instead of accuracy alone."),
    ("Why is accuracy not enough?",
     "With imbalanced classes a model could ignore Healthy and still score high. Per-class recall shows whether each disease is caught; for Late "
     "Blight a missed case is the most costly error."),
    ("Why did your accuracy drop from 99.53% to the current value?",
     "The old figure was measured on the validation set that also chose the checkpoint. We rebuilt the evaluation with an untouched test set. "
     "The new number is lower but honest and reproducible."),
    ("Will it work in a real field?",
     "Not yet at the same accuracy; PlantVillage images are clean. That is our first limitation and our next step is field-image testing."),
    ("What happens if someone uploads a tomato leaf or a random photo?",
     "The model can only answer one of three classes, so it will still pick one. We show the confidence score; a low score should be treated as "
     "‘not sure’. Adding an ‘unknown’ class is future work."),
    ("How long does a prediction take?",
     f"About {ft['cpu_ms']:.1f} ms per image on a laptop CPU (median of 200 runs), {S['tflite_ms']:.1f} ms with the TFLite model. On a mid-range phone expect tens of milliseconds, still well under a second."),
    ("What is Dropout and why 0.3?",
     "During training it randomly turns off 30% of the dense neurons so the network cannot depend on any single one. 0.2 to 0.5 is the usual range; "
     "0.3 gave stable validation loss."),
    ("Why learning rate 1e-5 for fine-tuning?",
     "The unfrozen layers already hold good ImageNet features; a large learning rate would destroy them. A rate 50x smaller than stage 1 only nudges them."),
    ("How is this different from apps like Plantix?",
     "Ours is open, lightweight enough to run offline, focused on Indian regional languages, and every number is reproducible from our code. "
     "We do not claim to beat commercial apps; it is an academic prototype."),
    ("Can you reproduce the results?",
     "Yes: python3 experiments/defensible_benchmark.py and python3 experiments/finetune_mobilenetv2.py, with the fixed split in splits.csv."),
])

doc.add_heading("13. Files to show if asked", 1)
table(["File", "Purpose"], [
    ["experiments/defensible_benchmark.py", "Fixed split + fair benchmark of all models"],
    ["experiments/finetune_mobilenetv2.py", "Proposed two-stage fine-tuned MobileNetV2, 3 seeds"],
    ["experiments/results/summary.json", "Every number in the presentation"],
    ["experiments/results/splits.csv", "Exact list of train / val / test images"],
    ["app.py", "Streamlit farmer app (4 languages)"],
    ["gradio_app.py", "Gradio demo"],
    ["Potato_Leaf_Disease_Detection_and_Evaluation.ipynb", "Colab notebook"],
], [3.2, 3.3])

out = os.path.join(ROOT, "ppt2", "Project_Defense_Guide.docx")
doc.save(out); print("saved", out)
