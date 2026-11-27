"""Final 8-slide version of the showcase deck (for print).
Reuses the theme helpers and slides 1-3 from build_deck.py, then condenses the rest.
Output: ppt2/Crop_Disease_Management_Final.pptx
"""
import os
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_deck.py")
code = open(SRC).read()
exec(code[:code.index("# 4 ── Application")])  # helpers + Title, Team, Faculty Mentor

# 4 ── Application & Problem
s = page("Application & Problem Statement", "Where it is used · what it solves", 4)
tb(s, 0.7, 1.75, 7.5, 1.0, "Early and Late Blight look alike in early stages. Late Blight can destroy a field within days, "
   "yet expert diagnosis is slow to reach villages, so farmers act too late or spray blindly.", size=14, color=INK, font=HEAD, italic=True)
rows = [("Target users", "Smallholder potato farmers, agri-extension officers, Krishi Vigyan Kendras, agri-tech start-ups"),
        ("How it works", "Photograph a leaf → disease, confidence score and treatment plan in seconds"),
        ("Languages", "English, हिंदी Hindi, ਪੰਜਾਬੀ Punjabi, मराठी Marathi"),
        ("Industries", "Precision agriculture, crop insurance, agrochemical advisory, agri-extension")]
for i, (k, v) in enumerate(rows):
    y = 3.0 + i * 0.92
    tb(s, 0.7, y, 2.0, 0.5, k, size=13, color=NAVY, font=HEAD, bold=True)
    tb(s, 2.75, y, 5.4, 0.8, v, size=12, color=INK)
    rect(s, 0.7, y + 0.78, 7.45, 0.01, fill=LINE, line=None)
rect(s, 8.6, 1.8, 4.05, 5.0, fill=NAVY, line=None)
tb(s, 8.9, 1.95, 3.5, 0.45, "Objectives", size=17, color=WHITE, font=HEAD)
tb(s, 8.9, 2.45, 3.55, 2.2, [[(f"{n}  ", {"color": SKY, "bold": True, "font": HEAD}), t] for n, t in
                             ((1, "Classify Early Blight, Late Blight or Healthy accurately"),
                              (2, "Small and fast enough for a low-cost phone"),
                              (3, "Treatment advice in the farmer's language"),
                              (4, "Validate honestly against standard CNNs"))], size=11.5, color=WHITE, spacing=5)
rect(s, 8.9, 4.65, 3.45, 0.01, fill=BLUE, line=None)
tb(s, 8.9, 4.75, 3.5, 0.45, "Benefits", size=17, color=WHITE, font=HEAD)
tb(s, 8.9, 5.22, 3.55, 1.5, [[("▪  ", {"color": SKY}), ("Early warning", {"bold": True}), " before Late Blight spreads"],
                             [("▪  ", {"color": SKY}), ("Targeted spraying", {"bold": True}), ", not blanket use"],
                             [("▪  ", {"color": SKY}), ("Low cost", {"bold": True}), ": any phone or browser"]], size=11.5, color=WHITE, spacing=4)

# 5 ── Methodology
s = page("Methodology", "Project methodology", 5)
steps = [("01", "Data", "PlantVillage potato leaves\n2,152 images, 3 classes\nStratified 70/15/15 split"),
         ("02", "Preprocess", "Resize to 128 × 128\nFlip, rotate, zoom, shift\nBalanced class weights"),
         ("03", "Model", "MobileNetV2 (ImageNet)\nTwo-stage fine-tuning\n3 seeds, early stopping"),
         ("04", "Deploy", "Streamlit & Gradio apps\n4-language advisory\nTFLite model (4.6 MB)")]
for i, (n, t, d) in enumerate(steps):
    x = 0.7 + i * 3.1; dark = i == 2
    rect(s, x, 1.75, 2.65, 2.05, fill=NAVY if dark else CARD, line=None if dark else LINE)
    tb(s, x + 0.22, 1.85, 0.8, 0.45, n, size=20, color=SKY if dark else BLUE, font=HEAD)
    tb(s, x + 0.95, 1.9, 1.6, 0.4, t, size=16, color=WHITE if dark else NAVY, font=HEAD, bold=True)
    tb(s, x + 0.22, 2.45, 2.35, 1.3, d.split("\n"), size=11.5, color=PALE if dark else INK, spacing=3)
    if i < 3:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.72), Inches(2.65), Inches(0.33), Inches(0.3))
        a.fill.solid(); a.fill.fore_color.rgb = SKY; a.line.fill.background()
card(s, 0.7, 4.05, 3.85, 2.25, "Model architecture",
     ["Input 128×128 → augmentation → MobileNetV2 → global avg pool → Dense 128 + Dropout 0.3 → Softmax (3)",
      f"{FT['params_m']:.2f} M parameters · {FT['size_mb']:.1f} MB"], bsize=11)
card(s, 4.75, 4.05, 3.85, 2.25, "Two-stage fine-tuning",
     ["Stage 1: backbone frozen, train head (Adam, lr 5e-4)",
      "Stage 2: unfreeze last 30 layers, lr 1e-5, BatchNorm frozen",
      f"Lifts accuracy {SUM['MobileNetV2 (proposed)']['acc_mean']*100:.1f}% → {acc}"], bsize=11)
card(s, 8.8, 4.05, 3.85, 2.25, "Why results can be trusted",
     ["323-image test set never used for training or tuning",
      "All 6 models: same split, augmentation and budget",
      "3 seeds, mean ± std; full metrics reported"], bsize=11)
x = 0.7
for t in ["Python", "TensorFlow / Keras", "scikit-learn", "NumPy · Pillow", "Matplotlib", "Streamlit", "Gradio", "Google Colab", "TFLite"]:
    w = 0.22 + len(t) * 0.085
    r = rect(s, x, 6.45, w, 0.38, fill=PALE, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE); r.adjustments[0] = 0.5
    tb(s, x, 6.46, w, 0.36, t, size=10.5, color=NAVY, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    x += w + 0.15

# 6 ── Results
s = page("Results", "Results & validation", 6)
R = SUM["ResNet50"]
for i, (v, l, sub) in enumerate(((acc, "Test accuracy", f"± {FT['acc_std']*100:.2f} · mean of 3 seeds"),
                                 (f"{FT['f1_mean']:.3f}", "Macro F1-score", "balanced over 3 classes"),
                                 (f"{FT['auc']:.4f}", "ROC-AUC", "one-vs-rest"),
                                 (f"{FT['size_mb']:.1f} MB", "Model size", f"{S['tflite_fp16_mb']:.1f} MB as TFLite"),
                                 (f"{FT['cpu_ms']:.1f} ms", "Per image (CPU)", f"{S['tflite_ms']:.1f} ms with TFLite"))):
    stat(s, 0.7 + i * 2.43, 1.7, 2.25, 1.6, v, l, sub, dark=i == 0)
tb(s, 0.7, 3.5, 7.7, 0.3, "COMPARISON · 6 MODELS, SAME SPLIT AND BUDGET", size=10, color=BLUE, bold=True)
pic(s, os.path.join(FIG, "benchmark.png"), 0.7, 3.8, w=7.7)
tb(s, 0.7, 6.0, 7.7, 0.95, [[("▪  ", {"color": BLUE}), ("Most accurate: ", {"bold": True, "color": NAVY}), f"{acc} vs ResNet50 {R['acc_mean']*100:.1f}%, EfficientNetB0, VGG16, custom CNN"],
                            [("▪  ", {"color": BLUE}), (f"{R['size_mb']/FT['size_mb']:.0f}× smaller and {R['cpu_ms']/FT['cpu_ms']:.0f}× faster than ResNet50", {"bold": True, "color": NAVY}),
                             f" ({FT['size_mb']:.1f} vs {R['size_mb']:.1f} MB)"]], size=11, spacing=3)
tb(s, 8.75, 3.5, 3.9, 0.3, "CONFUSION MATRIX · TEST SET", size=10, color=BLUE, bold=True)
pic(s, os.path.join(FIG, "confusion_matrix.png"), 8.75, 3.8, h=2.6)
tb(s, 8.75, 6.42, 3.9, 0.55, "Main error: 6 Late Blight leaves predicted Healthy (only 23 Healthy test images).",
   size=10, color=GREY, italic=True)

# 7 ── Working system (web app screenshots)
s = page("Working System", "Implementation & live demo", 7, "Streamlit web app running the fine-tuned model: scan a leaf, get the disease and a treatment plan")
for i, (f, cap) in enumerate((("app_english.png", "English: Early Blight detected, with risk level and treatment plan"),
                              ("app_hindi.png", "हिंदी: the same app gives Late Blight advice in Hindi"))):
    x = 0.7 + i * 6.1
    rect(s, x, 2.15, 5.85, 3.95, fill=NAVY, line=None)
    pic(s, os.path.join(AST, f), x + 0.06, 2.21, w=5.73, h=3.83)
    tb(s, x, 6.18, 5.85, 0.35, cap, size=11.5, color=INK)
tb(s, 0.7, 6.55, 11.95, 0.4, [[("Inputs  ", {"bold": True, "color": NAVY}), "live camera · image upload · dataset sample   |   ",
                               ("Languages  ", {"bold": True, "color": NAVY}), "English · Hindi · Punjabi · Marathi   |   ",
                               ("Also  ", {"bold": True, "color": NAVY}), "Gradio demo (Colab) · TFLite export"]], size=11, color=GREY)

# 8 ── Conclusion & Thank you
s = page("Conclusion", "Outcomes · limitations · future scope", 8)
cols = [("Key Outcomes", NAVY, [f"{acc} held-out accuracy, stable over 3 seeds", "Beats 5 measured baselines; small & fast",
                                 "Working app with advice in 4 languages"]),
        ("Limitations", BLUE, ["Lab images; field accuracy may be lower", "Small Healthy class (152 images)",
                               "Potato only; no 'not a leaf' class yet"]),
        ("Future Scope", SKY, ["Test on real field photos", "Offline Android app (TFLite)", "More crops, voice advice"])]
for i, (t, col, pts) in enumerate(cols):
    x = 0.7 + i * 4.05
    rect(s, x, 1.75, 3.85, 2.85); rect(s, x, 1.75, 3.85, 0.55, fill=col, line=None)
    tb(s, x + 0.25, 1.8, 3.4, 0.45, t, size=15, color=WHITE if i < 2 else NAVY, font=HEAD, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    tb(s, x + 0.25, 2.5, 3.4, 2.0, [[("▪  ", {"color": BLUE}), p] for p in pts], size=12.5, spacing=8)
rect(s, 0.7, 4.85, 11.95, 1.95, fill=NAVY, line=None)
tb(s, 1.1, 5.0, 6.0, 1.0, "Thank You", size=46, color=WHITE, font=HEAD)
tb(s, 1.1, 6.0, 6.0, 0.5, "Questions are welcome.", size=16, color=SKY)
tb(s, 7.3, 5.25, 5.1, 1.3, [[("Daksh Dedha", {"bold": True, "font": HEAD, "size": 16}), ("   ·   ", {"color": SKY}),
                             ("Gaurav Negi", {"bold": True, "font": HEAD, "size": 16})],
                            [("B.Tech CSE (AI & ML) · School of Engineering", {"color": PALE})],
                            [("Manav Rachna University", {"color": PALE})]], size=12, color=WHITE, align=PP_ALIGN.RIGHT, spacing=4)

out = os.path.join(ROOT, "ppt2", "Crop_Disease_Management_Final.pptx")
prs.save(out); print("saved", out, len(prs.slides.__iter__.__self__._sldIdLst))
