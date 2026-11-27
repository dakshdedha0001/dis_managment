"""Clean, sequential CPU latency for every architecture (nothing else running).
Latency does not depend on weight values, so each architecture is rebuilt and timed in turn.
Also times the FP16 TFLite model. Writes experiments/results/latency.json.
"""
import os, sys, json, time
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from defensible_benchmark import build, OUT, IMG

x = tf.constant(np.random.randint(0, 255, (1, IMG, IMG, 3)).astype("float32"))
res = {}


def bench(fn, n=200):
    for _ in range(20): fn()
    t = []
    for _ in range(n):
        s = time.perf_counter(); fn(); t.append((time.perf_counter() - s) * 1000)
    return float(np.median(t)), float(np.percentile(t, 95))


for name in ("Custom CNN (scratch)", "VGG16", "ResNet50", "EfficientNetB0", "MobileNetV2 (proposed)"):
    tf.keras.backend.clear_session()
    m = build(name)
    f = tf.function(lambda inp: m(inp, training=False))
    res[name] = bench(lambda: f(x))
    print(name, res[name])
res["MobileNetV2 fine-tuned (proposed)"] = res["MobileNetV2 (proposed)"]  # identical architecture

interp = tf.lite.Interpreter(model_path=os.path.join(OUT, "mobilenetv2_finetuned_fp16.tflite"), num_threads=4)
interp.allocate_tensors()
i, o = interp.get_input_details()[0]["index"], interp.get_output_details()[0]["index"]
xi = x.numpy()
def run():
    interp.set_tensor(i, xi); interp.invoke(); interp.get_tensor(o)
res["TFLite FP16 MobileNetV2"] = bench(run)
print("tflite", res["TFLite FP16 MobileNetV2"])
json.dump({k: {"median_ms": v[0], "p95_ms": v[1]} for k, v in res.items()},
          open(os.path.join(OUT, "latency.json"), "w"), indent=1)
