#!/usr/bin/env python3
# =========================================================
# Model  205: Training Needs Identifier
# Domain : Education & HR
# File   : training_needs_identifier.onnx
# Output : training_need_score
# =========================================================
# Identifies employees with high training and upskilling needs from performance and skill gap signals.
#
# Input features (shape [1, 5]):
#   [0] skill_gap_score                — Skills gap vs role requirements 0–1
#   [1] error_rate                     — Recent work error rate 0–1
#   [2] self_assessed_confidence_inv   — 1 - self confidence score
#   [3] peer_feedback_inv              — 1 - peer feedback rating
#   [4] last_training_norm             — Months since last training / 24
#
# Score < 0.5 → MINIMAL NEEDS ✅
# Score ≥ 0.5 → HIGH TRAINING NEED 📚
#
# Run : py run_training_needs_identifier.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_needs_identifier.onnx")

print(f"\nLoading training_needs_identifier.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "HIGH TRAINING NEED 📚" if score >= 0.5 else "MINIMAL NEEDS ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Training Needs Identifier — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "Up-to-date expert", "values": [0.0, 0.0, 0.1, 0.1, 0.0], "expected": "MINIMAL NEEDS"},
    {"label": "Outdated struggling", "values": [0.9, 0.8, 0.8, 0.7, 0.9], "expected": "HIGH TRAINING NEED"},
    {"label": "Moderate gap", "values": [0.5, 0.4, 0.5, 0.4, 0.5], "expected": "HIGH TRAINING NEED"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: skill_gap_score, error_rate, self_assessed_confidence_inv, peer_feedback_inv, last_training_norm\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
