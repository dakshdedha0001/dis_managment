"""Builds ppt2/Crop_Disease_Management_Showcase.pptx: white / navy theme, every number from measured results."""
import os, json
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "ppt2", "figures"); AST = os.path.join(ROOT, "ppt2", "assets")
S = json.load(open(os.path.join(ROOT, "experiments", "results", "summary.json")))
SUM = {r["model"]: r for r in S["summary"]}
FT = SUM["MobileNetV2 fine-tuned (proposed)"]; B = S["best"]

NAVY = RGBColor(0x0B, 0x2A, 0x5B); BLUE = RGBColor(0x1F, 0x4E, 0x9E); SKY = RGBColor(0x8F, 0xB3, 0xE8)
INK = RGBColor(0x1F, 0x29, 0x37); GREY = RGBColor(0x6B, 0x72, 0x80); CARD = RGBColor(0xF4, 0xF7, 0xFC)
LINE = RGBColor(0xDC, 0xE5, 0xF2); WHITE = RGBColor(0xFF, 0xFF, 0xFF); PALE = RGBColor(0xE8, 0xEF, 0xFA)
HEAD, BODY = "Georgia", "Calibri"

prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
W = 13.333


def tb(slide, x, y, w, h, text="", size=14, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
       anchor=MSO_ANCHOR.TOP, italic=False, spacing=None):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.02); tf.margin_top = tf.margin_bottom = Inches(0.02)
    lines = text if isinstance(text, list) else [text]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing: p.space_after = Pt(spacing)
        runs = ln if isinstance(ln, list) else [(ln, {})] if isinstance(ln, str) else [ln]
        for r in runs:
            t, o = (r, {}) if isinstance(r, str) else r
            run = p.add_run(); run.text = t
            f = run.font; f.name = o.get("font", font); f.size = Pt(o.get("size", size)); f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic); f.color.rgb = o.get("color", color)
    return box


def rect(slide, x, y, w, h, fill=CARD, line=LINE, shape=MSO_SHAPE.RECTANGLE, lw=0.75):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None: s.fill.background()
    else: s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None: s.line.fill.background()
    else: s.line.color.rgb = line; s.line.width = Pt(lw)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE: s.adjustments[0] = 0.06
    return s


def card(slide, x, y, w, h, title, body, tsize=13, bsize=11.5, accent=NAVY):
    rect(slide, x, y, w, h)
    rect(slide, x, y, w, 0.05, fill=accent, line=None)
    tb(slide, x + 0.2, y + 0.18, w - 0.4, 0.4, title, size=tsize, color=NAVY, font=HEAD, bold=True)
    tb(slide, x + 0.2, y + 0.58, w - 0.4, h - 0.7, body, size=bsize, color=INK, spacing=4)


def stat(slide, x, y, w, h, value, label, sub=None, dark=False):
    rect(slide, x, y, w, h, fill=NAVY if dark else CARD, line=None if dark else LINE)
    tb(slide, x, y + 0.18, w, 0.7, value, size=30, color=WHITE if dark else NAVY, font=HEAD, bold=True, align=PP_ALIGN.CENTER)
    tb(slide, x + 0.1, y + 0.9, w - 0.2, 0.35, label.upper(), size=10, color=SKY if dark else BLUE, bold=True, align=PP_ALIGN.CENTER)
    if sub: tb(slide, x + 0.1, y + 1.22, w - 0.2, 0.4, sub, size=9.5, color=PALE if dark else GREY, align=PP_ALIGN.CENTER)


def bullets(slide, x, y, w, h, items, size=13, gap=7):
    lines = []
    for it in items:
        if isinstance(it, tuple):
            lines.append([("▪  ", {"color": BLUE, "size": size}), (it[0] + "  ", {"bold": True, "color": NAVY}), it[1]])
        else:
            lines.append([("▪  ", {"color": BLUE, "size": size}), it])
    return tb(slide, x, y, w, h, lines, size=size, spacing=gap)


def pic(slide, path, x, y, w=None, h=None):
    im = Image.open(path); ar = im.width / im.height
    if w and h:
        if w / h > ar: w = h * ar
        else: h = w / ar
    elif w: h = w / ar
    else: w = h * ar
    return slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h)), w, h


def page(title, kicker, n, subtitle=None):
    s = prs.slides.add_slide(BLANK)
    tb(s, 0.7, 0.42, 9, 0.3, kicker.upper(), size=10, color=BLUE, bold=True)
    tb(s, 0.7, 0.68, 11.5, 0.75, title, size=30, color=NAVY, font=HEAD)
    rect(s, 0.72, 1.43, 0.7, 0.05, fill=BLUE, line=None)
    if subtitle: tb(s, 0.7, 1.58, 11.8, 0.4, subtitle, size=13, color=GREY, italic=True)
    rect(s, 0.7, 7.0, W - 1.4, 0.01, fill=LINE, line=None)
    tb(s, 0.7, 7.05, 8, 0.3, "Crop Disease Management  ·  Capstone ID 33  ·  Capstone Project 2026-27  ·  Manav Rachna University", size=9, color=GREY)
    tb(s, W - 1.7, 7.05, 1.0, 0.3, f"{n:02d}", size=9, color=GREY, align=PP_ALIGN.RIGHT)
    return s


pc = lambda v: f"{v * 100:.1f}%"
acc = f"{FT['acc_mean'] * 100:.1f}%"

# 1 ── Title
s = prs.slides.add_slide(BLANK)
pic(s, os.path.join(AST, "leaf_title.png"), W - 4.85, 0, h=7.5)
tb(s, 0.8, 0.9, 7, 0.3, "CAPSTONE PROJECT  ·  CAPSTONE ID 33  ·  ACADEMIC YEAR 2026-27", size=11, color=BLUE, bold=True)
tb(s, 0.8, 1.45, 7.6, 2.2, ["Crop Disease", "Management"], size=54, color=NAVY, font=HEAD)
rect(s, 0.82, 3.55, 1.0, 0.06, fill=BLUE, line=None)
tb(s, 0.8, 3.8, 7.2, 0.9, "AI-powered potato leaf disease detection with multilingual farmer advisory",
   size=18, color=BLUE)
for i, (v, l) in enumerate(((acc, "test accuracy"), (f"{FT['size_mb']:.1f} MB", "model size"), (f"{FT['cpu_ms']:.1f} ms", "per image (CPU)"), ("4", "languages"))):
    x = 0.8 + i * 1.78
    tb(s, x, 4.95, 1.7, 0.5, v, size=20, color=NAVY, font=HEAD, bold=True)
    tb(s, x, 5.42, 1.7, 0.3, l.upper(), size=8.5, color=GREY, bold=True)
rect(s, 0.8, 6.0, 7.0, 0.01, fill=LINE, line=None)
tb(s, 0.8, 6.12, 7.4, 0.8, [[("B.Tech CSE (AI & ML)", {"bold": True, "color": NAVY}), "  ·  School of Engineering"],
                           "Department of Computer Science & Technology  ·  Manav Rachna University"], size=11.5, color=GREY, spacing=2)

# 2 ── Team
s = page("Our Team", "Team", 2, "Two members, clearly divided roles, shared ownership of the full pipeline")
team = [("Daksh Dedha", "Team Lead  ·  ML Engineering",
         ["Dataset preparation and stratified split", "Model design, training and fine-tuning", "Benchmarking and evaluation metrics", "Testing and project documentation"]),
        ("Gaurav Negi", "Application  ·  Advisory",
         ["Streamlit and Gradio applications", "Multilingual treatment advisory", "User interface and live demo"])]
ROLL = {"Daksh Dedha": "2K23CSUN01201", "Gaurav Negi": "2K23CSUN01206"}
for i, (name, role, tasks) in enumerate(team):
    x = 0.7 + i * 6.1
    rect(s, x, 2.25, 5.85, 4.45); rect(s, x, 2.25, 5.85, 0.06, fill=NAVY, line=None)
    o = rect(s, x + 0.4, 2.7, 1.7, 1.7, fill=NAVY, line=None, shape=MSO_SHAPE.OVAL)
    tb(s, x + 0.4, 3.22, 1.7, 0.7, "".join(w[0] for w in name.split()), size=34, color=WHITE, font=HEAD, align=PP_ALIGN.CENTER)
    tb(s, x + 2.35, 2.75, 3.4, 0.5, name, size=24, color=NAVY, font=HEAD)
    tb(s, x + 2.35, 3.3, 3.4, 0.35, role, size=11.5, color=BLUE, bold=True)
    tb(s, x + 2.35, 3.72, 3.4, 0.8, [[("Roll No.  ", {"color": GREY}), (ROLL[name], {"bold": True})],
                                     [("Class  ", {"color": GREY}), ("B.Tech CSE (AI & ML)", {"bold": True})],
                                     [("School  ", {"color": GREY}), ("School of Engineering", {"bold": True})]], size=11.5, spacing=2)
    rect(s, x + 0.4, 4.85, 5.05, 0.01, fill=LINE, line=None)
    tb(s, x + 0.4, 4.98, 3, 0.3, "CONTRIBUTION", size=9.5, color=BLUE, bold=True)
    bullets(s, x + 0.4, 5.25, 5.1, 1.4, tasks, size=11.5, gap=2)

# 3 ── Faculty mentor
s = page("Faculty Mentor", "Guidance", 3)
rect(s, 3.37, 2.2, 6.6, 3.6); rect(s, 3.37, 2.2, 0.07, 3.6, fill=NAVY, line=None)
for i, (lab, val) in enumerate((("NAME", "Dr. Urmila"), ("DESIGNATION", "Associate Professor"), ("DEPARTMENT", "Computer Science & Technology (CST)"))):
    y = 2.45 + i * 1.1
    tb(s, 3.77, y, 5.5, 0.3, lab, size=10, color=BLUE, bold=True)
    tb(s, 3.77, y + 0.3, 5.9, 0.5, val, size=20, color=NAVY, font=HEAD)
    if i < 2: rect(s, 3.77, y + 0.92, 5.8, 0.01, fill=LINE, line=None)
tb(s, 3.37, 6.05, 6.6, 0.4, "School of Engineering  ·  Manav Rachna University", size=11, color=GREY)

# 4 ── Application
s = page("Application", "Where & how it is used", 4, "From a leaf photo to an actionable decision, in the farmer's own language")
rows = [("Target users", "Smallholder potato farmers, agri-extension officers, Krishi Vigyan Kendras, agri-tech start-ups"),
        ("How it works", "Photograph a leaf with a phone or web app → disease, confidence score and treatment plan in seconds"),
        ("Languages", "English, हिंदी Hindi, ਪੰਜਾਬੀ Punjabi, मराठी Marathi"),
        ("Industries", "Precision agriculture, crop-insurance assessment, agrochemical advisory, agri-extension services")]
for i, (k, v) in enumerate(rows):
    y = 2.2 + i * 1.08
    tb(s, 0.7, y, 2.1, 0.5, k, size=14, color=NAVY, font=HEAD, bold=True)
    tb(s, 2.85, y, 5.2, 0.9, v, size=12.5, color=INK)
    rect(s, 0.7, y + 0.88, 7.35, 0.01, fill=LINE, line=None)
rect(s, 8.6, 2.15, 4.05, 4.5, fill=NAVY, line=None)
tb(s, 8.95, 2.4, 3.5, 0.5, "Benefits", size=20, color=WHITE, font=HEAD)
rect(s, 8.97, 2.95, 0.6, 0.04, fill=SKY, line=None)
tb(s, 8.95, 3.15, 3.45, 3.4, [[("▪  ", {"color": SKY}), ("Early warning", {"bold": True}), " inside the 48-72 h window in which Late Blight spreads"],
                              [("▪  ", {"color": SKY}), ("Targeted spraying", {"bold": True}), " instead of blanket fungicide use"],
                              [("▪  ", {"color": SKY}), ("No expert visit", {"bold": True}), " needed for a first diagnosis"],
                              [("▪  ", {"color": SKY}), ("Low cost", {"bold": True}), ": runs on an existing phone or browser"]],
   size=12.5, color=WHITE, spacing=9)

# 5 ── Problem
s = page("Project Statement: The Problem", "Problem definition", 5)
tb(s, 0.7, 1.85, 7.3, 1.6, "Early Blight and Late Blight look alike in early stages. Late Blight can destroy a field within days, "
   "yet expert diagnosis is slow to reach villages, so farmers either act too late or spray blindly.", size=17, color=INK, font=HEAD, italic=True)
for i, (v, l, sub) in enumerate((("2nd", "largest producer", "India's global rank in potato production"),
                                 ("Days", "to lose a field", "Late Blight (Phytophthora infestans) spreads rapidly in cool, humid weather"),
                                 ("Similar", "early symptoms", "Early Blight (Alternaria solani) vs Late Blight lesions"))):
    stat(s, 0.7 + i * 2.5, 3.75, 2.3, 2.1, v, l, sub)
rect(s, 8.55, 1.9, 4.1, 4.8); rect(s, 8.55, 1.9, 4.1, 0.06, fill=NAVY, line=None)
tb(s, 8.85, 2.1, 3.6, 0.45, "Objectives", size=18, color=NAVY, font=HEAD)
tb(s, 8.85, 2.65, 3.6, 4.0, [[("1  ", {"color": BLUE, "bold": True, "font": HEAD}), "Classify a leaf as Early Blight, Late Blight or Healthy with high, reproducible accuracy"],
                             [("2  ", {"color": BLUE, "bold": True, "font": HEAD}), "Keep the model small and fast enough for a low-cost phone"],
                             [("3  ", {"color": BLUE, "bold": True, "font": HEAD}), "Give treatment advice in the farmer's language"],
                             [("4  ", {"color": BLUE, "bold": True, "font": HEAD}), "Validate honestly against standard CNN baselines"]], size=12.5, spacing=10)

# 6 ── Methodology overview
s = page("Methodology Overview", "Project methodology", 6, "A four-stage, fully reproducible pipeline")
steps = [("01", "Data", "PlantVillage potato leaves\n2,152 images, 3 classes\nStratified 70/15/15 split"),
         ("02", "Preprocess", "Resize to 128 × 128\nFlip, rotate, zoom, shift\nBalanced class weights"),
         ("03", "Model", "MobileNetV2 + ImageNet\nTwo-stage fine-tuning\n3 seeds, early stopping"),
         ("04", "Deploy", "Streamlit & Gradio apps\n4-language advisory\nTFLite model (4.6 MB)")]
for i, (n, t, d) in enumerate(steps):
    x = 0.7 + i * 3.1
    dark = i == 2
    rect(s, x, 2.35, 2.65, 3.0, fill=NAVY if dark else CARD, line=None if dark else LINE)
    tb(s, x + 0.25, 2.5, 1, 0.5, n, size=26, color=SKY if dark else BLUE, font=HEAD)
    tb(s, x + 0.25, 3.1, 2.3, 0.45, t, size=18, color=WHITE if dark else NAVY, font=HEAD, bold=True)
    tb(s, x + 0.25, 3.65, 2.3, 1.6, d.split("\n"), size=12, color=PALE if dark else INK, spacing=5)
    if i < 3:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + 2.72), Inches(3.7), Inches(0.33), Inches(0.3))
        a.fill.solid(); a.fill.fore_color.rgb = SKY; a.line.fill.background()
tb(s, 0.7, 5.75, 2, 0.3, "TOOLS USED", size=10, color=BLUE, bold=True)
tools = ["Python", "TensorFlow / Keras", "scikit-learn", "NumPy · Pillow", "Matplotlib", "Streamlit", "Gradio", "Google Colab", "TFLite"]
x = 0.7
for t in tools:
    w = 0.22 + len(t) * 0.085
    r = rect(s, x, 6.08, w, 0.4, fill=PALE, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE); r.adjustments[0] = 0.5
    tb(s, x, 6.1, w, 0.36, t, size=10.5, color=NAVY, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    x += w + 0.15

# 7 ── Dataset
s = page("Dataset & Preprocessing", "Methodology · data", 7)
rect(s, 0.7, 1.85, 6.6, 4.9, fill=WHITE)
pic(s, os.path.join(FIG, "dataset_split.png"), 0.85, 2.0, w=6.3, h=4.6)
sc = S["split_counts"]
card(s, 7.6, 1.85, 5.05, 1.5, "PlantVillage potato subset",
     "Early Blight 1,000  ·  Late Blight 1,000  ·  Healthy 152. Public, expert-labelled benchmark, so results are comparable and reproducible.", bsize=11.5)
card(s, 7.6, 3.5, 5.05, 1.5, "Stratified 70 / 15 / 15 split",
     f"{sum(sc['train'].values()):,} train  ·  {sum(sc['val'].values())} validation  ·  {sum(sc['test'].values())} test (150 / 150 / 23). "
     "The test set is never used for training or model selection.", bsize=11.5)
card(s, 7.6, 5.15, 5.05, 1.6, "Augmentation & class balance",
     "Random flip, ±20° rotation, 15% zoom and shift mimic real phone photos. Balanced class weights (Healthy ≈ 4.7×) stop the small class being ignored.", bsize=11.5)

# 8 ── Architecture
s = page("Model Architecture", "Methodology · model", 8, "MobileNetV2 transfer learning with a light classification head")
blocks = [("Input", "128×128×3\nleaf image"), ("Augment", "flip · rotate\nzoom · shift"), ("MobileNetV2", "ImageNet weights\ninverted residuals"),
          ("Global Avg Pool", "4×4×1280 →\n1280 vector"), ("Dense 128", "ReLU +\nDropout 0.3"), ("Softmax", "3 class\nprobabilities")]
bw = 1.75
for i, (t, d) in enumerate(blocks):
    x = 0.7 + i * (bw + 0.29); dark = i == 2
    rect(s, x, 2.25, bw, 1.55, fill=NAVY if dark else CARD, line=None if dark else LINE)
    tb(s, x, 2.38, bw, 0.4, t, size=13.5, color=WHITE if dark else NAVY, font=HEAD, bold=True, align=PP_ALIGN.CENTER)
    tb(s, x, 2.85, bw, 0.8, d.split("\n"), size=10.5, color=PALE if dark else GREY, align=PP_ALIGN.CENTER)
    if i < 5:
        a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + bw + 0.05), Inches(2.9), Inches(0.19), Inches(0.22))
        a.fill.solid(); a.fill.fore_color.rgb = SKY; a.line.fill.background()
card(s, 0.7, 4.2, 3.9, 2.55, "Why MobileNetV2",
     ["Depthwise-separable convolutions need ≈ 8-9× less computation than standard 3×3 convolutions",
      f"{FT['params_m']:.2f} M parameters  ·  {FT['size_mb']:.1f} MB  ·  {S['tflite_fp16_mb']:.1f} MB as TFLite"], bsize=11.5)
card(s, 4.72, 4.2, 3.9, 2.55, "Two-stage fine-tuning",
     ["Stage 1: backbone frozen, train head (Adam, lr 5e-4)",
      "Stage 2: unfreeze last 30 layers, lr 1e-5; BatchNorm stays frozen",
      f"Lifts accuracy from {SUM['MobileNetV2 (proposed)']['acc_mean']*100:.1f}% to {acc}"], bsize=11.5)
card(s, 8.74, 4.2, 3.9, 2.55, "Training setup",
     ["Sparse categorical cross-entropy loss", "Batch 32, early stopping on validation loss (best weights restored)",
      "Global pooling + dropout keep the head small and limit overfitting"], bsize=11.5)

# 9 ── Protocol
s = page("Experimental Protocol", "Validation", 9, "Why these results can be trusted")
items = [("Untouched test set", "Final metrics come from 323 images that were never used for training, tuning or choosing a checkpoint."),
         ("Identical conditions", "Every model gets the same split, augmentation, head, optimiser and epoch budget."),
         ("Repeated runs", "The proposed model is trained with 3 random seeds (42, 7, 123); we report mean ± std, not the best run."),
         ("Complete metrics", "Accuracy, macro F1, per-class precision & recall, ROC-AUC and the full confusion matrix."),
         ("Fair timing", "Latency = median of 200 single-image CPU runs (Apple M4), measured one model at a time."),
         ("Reproducible", "Fixed seed and saved file list (splits.csv); scripts re-create every number and chart in this deck.")]
for i, (t, d) in enumerate(items):
    x = 0.7 + (i % 3) * 4.1; y = 2.2 + (i // 3) * 2.35
    card(s, x, y, 3.85, 2.1, t, d, bsize=12)

# 10 ── Results headline
s = page("Results", "Results & validation", 10, "Fine-tuned MobileNetV2 on the 323-image held-out test set")
stat(s, 0.7, 2.15, 2.9, 1.7, acc, "Test accuracy", f"± {FT['acc_std']*100:.2f}  ·  mean of 3 seeds", dark=True)
stat(s, 3.75, 2.15, 2.9, 1.7, f"{FT['f1_mean']:.3f}", "Macro F1-score", "balanced across all 3 classes")
stat(s, 6.8, 2.15, 2.9, 1.7, f"{FT['auc']:.4f}", "ROC-AUC", "one-vs-rest, mean of 3 seeds")
stat(s, 9.85, 2.15, 2.8, 1.7, "97.3%", "Late Blight recall", "mean of 3 seeds")
stat(s, 0.7, 4.05, 2.9, 1.55, f"{FT['size_mb']:.1f} MB", "Model size", f"{S['tflite_fp16_mb']:.1f} MB as TFLite FP16")
stat(s, 3.75, 4.05, 2.9, 1.55, f"{FT['cpu_ms']:.1f} ms", "Per image (CPU)", f"{S['tflite_ms']:.1f} ms with TFLite")
tb(s, 0.7, 5.85, 6.0, 0.9, [[("Seed-wise accuracy  ", {"bold": True, "color": NAVY}), "97.21%  ·  98.76%  ·  98.45%"],
                            "Small spread shows the result is stable, not a lucky run."], size=11.5, color=GREY, spacing=3)
# per-class table (seed-42 saved model)
tb(s, 6.8, 4.05, 5.9, 0.3, "PER-CLASS  ·  SAVED SEED-42 MODEL (97.2%)", size=10, color=BLUE, bold=True)
pcp, pcr = B["per_class_precision"], B["per_class_recall"]
keys = [("Early Blight", "Potato___Early_blight"), ("Late Blight", "Potato___Late_blight"), ("Healthy", "Potato___healthy")]
rows = [["Class", "Precision", "Recall", "F1"]] + [[n, pc(pcp[k]), pc(pcr[k]), f"{2*pcp[k]*pcr[k]/(pcp[k]+pcr[k]):.3f}"] for n, k in keys]
t = s.shapes.add_table(4, 4, Inches(6.8), Inches(4.4), Inches(5.85), Inches(1.6)).table
for r, row in enumerate(rows):
    for c, v in enumerate(row):
        cell = t.cell(r, c); cell.text = v
        cell.fill.solid(); cell.fill.fore_color.rgb = NAVY if r == 0 else (CARD if r % 2 else WHITE)
        p = cell.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
        f = p.runs[0].font; f.size = Pt(11.5); f.name = BODY; f.bold = r == 0 or c == 0
        f.color.rgb = WHITE if r == 0 else NAVY
tb(s, 6.8, 6.1, 5.9, 0.6, "Main error: 6 Late Blight leaves predicted Healthy, which lowers Healthy precision (only 23 Healthy test images).",
   size=10.5, color=GREY, italic=True)

# 11 ── Visual diagnostics
s = page("Results: Visual Diagnostics", "Results & validation", 11)
for i, (f, cap) in enumerate((("confusion_matrix.png", f"314 of 323 correct. No Early Blight leaf is ever called Healthy; most errors are Late Blight → Healthy."),
                              ("roc_curves.png", "Every class has AUC > 0.99: the model ranks the correct class first for almost every leaf."))):
    x = 0.7 + i * 6.1
    rect(s, x, 1.8, 5.85, 4.45, fill=WHITE)
    pic(s, os.path.join(FIG, f), x + 0.15, 1.9, w=5.55, h=4.25)
    tb(s, x, 6.33, 5.85, 0.6, cap, size=11.5, color=INK)

# 12 ── Training behaviour
s = page("Training Behaviour", "Results & validation", 12, "Seed-42 run: head training, then fine-tuning from epoch 11")
rect(s, 0.7, 2.05, 11.95, 3.55, fill=WHITE)
pic(s, os.path.join(FIG, "training_curves.png"), 0.85, 2.1, w=11.65, h=3.45)
for i, (t, d) in enumerate((("Converges quickly", "Training accuracy passes 93% within 3 epochs thanks to ImageNet features."),
                            ("Fine-tuning helps", "After unfreezing the last 30 layers, validation loss falls to its lowest point (~0.06)."),
                            ("Overfitting controlled", "Early stopping restores the best epoch; the final-epoch spike is never used."))):
    card(s, 0.7 + i * 4.05, 5.72, 3.85, 1.15, t, d, tsize=12, bsize=10.5)

# 13 ── Comparison
s = page("Comparative Analysis", "Results · benchmark", 13, "Six models trained by us on the same split, same augmentation and same budget")
rect(s, 0.7, 2.0, 11.95, 3.55, fill=WHITE)
pic(s, os.path.join(FIG, "benchmark.png"), 0.8, 2.08, w=11.75, h=3.4)
R = SUM["ResNet50"]
for i, (t, d) in enumerate(((f"Best accuracy: {acc}", f"Higher than ResNet50 ({R['acc_mean']*100:.1f}%), EfficientNetB0, VGG16 and a scratch CNN."),
                            (f"{R['size_mb']/FT['size_mb']:.0f}× smaller than ResNet50", f"{FT['size_mb']:.1f} MB vs {R['size_mb']:.1f} MB; VGG16 is {SUM['VGG16']['size_mb']:.1f} MB."),
                            (f"{R['cpu_ms']/FT['cpu_ms']:.0f}× faster than ResNet50", f"{FT['cpu_ms']:.1f} ms vs {R['cpu_ms']:.1f} ms per image; the tiny CNN is faster but {SUM['Custom CNN (scratch)']['acc_mean']*100:.1f}% accurate."))):
    card(s, 0.7 + i * 4.05, 5.7, 3.85, 1.2, t, d, tsize=12, bsize=10.5)

# 14 ── Working system
s = page("Working System", "Implementation & demo", 14, "Streamlit farmer app (app.py) and Gradio demo (gradio_app.py, also runs in Colab)")
bullets(s, 0.7, 2.2, 5.6, 4.4, [("Input", "live camera capture, image upload or dataset sample"),
                                ("Output", "disease name, confidence score, class probabilities, inference time"),
                                ("Advisory", "treatment plan in English, Hindi, Punjabi or Marathi"),
                                ("Insight tabs", "dataset explorer, training lab and evaluation reports"),
                                ("Portable", "same model exported to TFLite for an offline Android app")], size=13, gap=12)
tb(s, 6.75, 2.15, 5.9, 0.3, "ADVICE SHOWN TO THE FARMER", size=10, color=BLUE, bold=True)
adv = [("Early Blight", "Remove infected lower leaves; protective fungicide such as Mancozeb or copper oxychloride; avoid overhead watering"),
       ("Late Blight", "Isolate / destroy infected plants quickly; systemic fungicide such as Metalaxyl + Mancozeb; alert neighbouring fields"),
       ("Healthy", "Continue weekly scouting and balanced nutrition")]
for i, (k, v) in enumerate(adv):
    y = 2.5 + i * 1.35
    rect(s, 6.75, y, 5.9, 1.2); rect(s, 6.75, y, 0.07, 1.2, fill=NAVY if i < 2 else SKY, line=None)
    tb(s, 7.0, y + 0.12, 5.5, 0.35, k, size=13, color=NAVY, font=HEAD, bold=True)
    tb(s, 7.0, y + 0.48, 5.5, 0.7, v, size=11, color=INK)
tb(s, 6.75, 6.55, 5.9, 0.35, "Dosage to be confirmed with the local Krishi Vigyan Kendra.", size=10, color=GREY, italic=True)

# 15 ── Impact
s = page("Impact & Sustainability", "Society · SDGs · environment", 15)
for i, (t, d) in enumerate((("SDG 2  Zero Hunger", "Earlier detection protects yield and farmer income."),
                            ("SDG 12  Responsible Consumption", "Spray only when, where and what is needed."),
                            ("SDG 13 & 15  Climate & Land", "Fewer unnecessary sprays mean less chemical run-off into soil and water."),
                            ("Digital inclusion", "Advice in regional languages reaches farmers who do not read English."))):
    card(s, 0.7 + (i % 2) * 6.05, 2.1 + (i // 2) * 1.85, 5.8, 1.6, t, d, tsize=16, bsize=13.5)
rect(s, 0.7, 5.95, 11.95, 0.85, fill=PALE, line=None)
tb(s, 0.95, 6.05, 11.5, 0.7, [[("Feasibility  ", {"bold": True, "color": NAVY}),
                               "Runs on existing smartphones or any browser; no special hardware, no per-scan fees; the same pipeline retrains for tomato, maize or wheat by swapping the dataset."]],
   size=12, anchor=MSO_ANCHOR.MIDDLE)

# 16 ── Conclusion
s = page("Conclusion", "Outcomes · limitations · roadmap", 16)
cols = [("Key Outcomes", NAVY, [f"{acc} held-out accuracy, stable over 3 seeds", f"{FT['size_mb']:.1f} MB model, {FT['cpu_ms']:.1f} ms per image; beats 5 measured baselines",
                                 "Working multilingual farmer app in 4 languages"]),
        ("Limitations", BLUE, ["PlantVillage images are clean lab photos; field accuracy may be lower",
                               "Healthy class is small (152 images), so its metrics are less certain",
                               "Only potato, 3 classes; no 'unknown / not a leaf' class yet"]),
        ("Future Scope", SKY, ["Validate on real field photos with farmers", "Offline Android app using the TFLite model",
                               "More crops and voice advice in regional languages"])]
for i, (t, col, pts) in enumerate(cols):
    x = 0.7 + i * 4.05
    rect(s, x, 1.95, 3.85, 4.3); rect(s, x, 1.95, 3.85, 0.65, fill=col, line=None)
    tb(s, x + 0.25, 2.05, 3.4, 0.45, t, size=17, color=WHITE if i < 2 else NAVY, font=HEAD, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    tb(s, x + 0.25, 2.9, 3.4, 3.3, [[("▪  ", {"color": BLUE}), p] for p in pts], size=14, spacing=16)

# 17 ── Thank you
s = prs.slides.add_slide(BLANK)
pic(s, os.path.join(AST, "leaf_end.png"), W - 4.6, 0, h=7.5)
tb(s, 0.8, 2.0, 7.5, 1.3, "Thank You", size=60, color=NAVY, font=HEAD)
rect(s, 0.82, 3.35, 1.0, 0.06, fill=BLUE, line=None)
tb(s, 0.8, 3.6, 7, 0.5, "Questions are welcome.", size=20, color=BLUE)
tb(s, 0.8, 5.3, 7.5, 0.9, [[("Daksh Dedha", {"bold": True, "color": NAVY, "font": HEAD, "size": 16}), ("   ·   ", {"color": SKY}),
                            ("Gaurav Negi", {"bold": True, "color": NAVY, "font": HEAD, "size": 16})],
                           "B.Tech CSE (AI & ML)  ·  School of Engineering  ·  Manav Rachna University"], size=11.5, color=GREY, spacing=4)

out = os.path.join(ROOT, "ppt2", "Crop_Disease_Management_Showcase.pptx")
prs.save(out); print("saved", out)
