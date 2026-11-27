# 🌿 Crop Disease Management

**AI-powered potato leaf disease detection with multilingual farmer advisory**
Capstone Project 2026-27 · Capstone ID 33 · B.Tech CSE (AI & ML), School of Engineering, Manav Rachna University

| Team | Roll No. | Role |
|---|---|---|
| Daksh Dedha | 2K23CSUN01201 | ML engineering, evaluation, testing & documentation |
| Gaurav Negi | 2K23CSUN01206 | Streamlit / Gradio apps, multilingual advisory, UI & demo |

**Faculty Mentor:** Dr. Urmila, Associate Professor, Department of Computer Science & Technology (CST)

---

## What it does

Take or upload a photo of a potato leaf → the app predicts **Early Blight**, **Late Blight** or **Healthy**, shows the
confidence and class probabilities, and gives a treatment plan in **English, Hindi, Punjabi or Marathi**.

![Home](screenshots/app_home.png)

| English diagnosis | Hindi advisory |
|---|---|
| ![English](screenshots/app_english.png) | ![Hindi](screenshots/app_hindi.png) |

![Late Blight diagnosis](screenshots/app_late_blight.png)

---

## Results (held-out test set, never used for training or model selection)

| Metric | Fine-tuned MobileNetV2 (ours) |
|---|---|
| **Test accuracy** | **98.14% ± 0.67** (mean of 3 seeds: 97.21 · 98.76 · 98.45) |
| Macro F1-score | 0.956 |
| ROC-AUC (one-vs-rest) | 0.9986 |
| Late Blight recall | 97.3% |
| Parameters | 2.42 M |
| Model size | 9.8 MB (Keras) · 4.6 MB (TFLite FP16) |
| CPU time per image | 3.3 ms (Keras) · 1.1 ms (TFLite) |

### Benchmark: 6 models, same split, same augmentation, same training budget

| Model | Test accuracy | Size | CPU time / image |
|---|---|---|---|
| Custom CNN (scratch) | 94.1% | 0.5 MB | 1.2 ms |
| VGG16 | 94.4% | 56.5 MB | 32.1 ms |
| EfficientNetB0 | 95.7% | 16.8 MB | 6.1 ms |
| MobileNetV2 (frozen) | 96.0% | 11.0 MB | 3.3 ms |
| ResNet50 | 97.5% | 91.6 MB | 16.1 ms |
| **MobileNetV2 fine-tuned (ours)** | **98.1%** | **9.8 MB** | **3.3 ms** |

![Benchmark](figures/benchmark.png)

| Confusion matrix (seed 42, n = 323) | ROC curves |
|---|---|
| ![Confusion matrix](figures/confusion_matrix.png) | ![ROC](figures/roc_curves.png) |

![Training curves](figures/training_curves.png)

**Known weakness:** 6 Late Blight leaves were predicted as Healthy in the seed-42 run, so Healthy precision is 78.6%
(the Healthy class has only 23 test images). Images are PlantVillage lab photos, so field accuracy may be lower.

---

## Method

- **Data:** PlantVillage potato subset, 2,152 images (Early Blight 1,000 · Late Blight 1,000 · Healthy 152),
  stratified 70 / 15 / 15 split (1,506 / 323 / 323), saved in `experiments/results/splits.csv`.
- **Preprocessing:** resize to 128×128; random flip, ±20° rotation, 15% zoom and shift; balanced class weights.
- **Model:** MobileNetV2 (ImageNet) → global average pooling → Dense 128 (ReLU) → Dropout 0.3 → Softmax (3).
- **Training:** stage 1 trains the head with the backbone frozen (Adam, lr 5e-4); stage 2 unfreezes the last 30 layers
  (lr 1e-5, BatchNorm kept frozen); early stopping restores the best validation epoch. Repeated with seeds 42, 7, 123.
- **Latency:** median of 200 single-image runs on CPU (Apple M4), one model at a time.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py          # farmer web app
python gradio_app.py          # Gradio demo (also works in Colab)
```

Reproduce every number and chart:

```bash
python experiments/defensible_benchmark.py   # 5 baselines on the fixed split
python experiments/finetune_mobilenetv2.py   # fine-tuned model, 3 seeds, TFLite export
python experiments/measure_latency.py        # CPU timing
python experiments/make_figures.py           # charts in figures/ and summary.json
```

## Project structure

```
app.py                  Streamlit app (4 languages, camera / upload / dataset sample)
gradio_app.py           Gradio demo
potato_model.keras      Fine-tuned MobileNetV2 used by both apps
potato_dataset/         PlantVillage potato images
experiments/            Training, benchmark, latency and figure scripts + results JSON
figures/                Measured charts
screenshots/            App screenshots
```

## Tools

Python · TensorFlow / Keras · scikit-learn · NumPy · Pillow · Matplotlib · Streamlit · Gradio · Google Colab · TFLite
