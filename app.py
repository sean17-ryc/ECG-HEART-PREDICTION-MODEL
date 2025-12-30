import os
import numpy as np
import cv2
import gradio as gr
from tensorflow.keras.models import load_model

# Load your trained CNN model
MODEL_PATH = "ecg_model.keras"
model = load_model(MODEL_PATH)

# Class mapping (your meanings)
IDX_TO_LABEL = {
    0: "HB",      # High blood pressure
    1: "MI",      # Current heart attack
    2: "Normal",  # Normal ECG
    3: "PMI"      # Previous MI / history of heart attack
}

LABEL_MEANING = {
    "Normal": "Normal ECG pattern.",
    "HB": "High blood pressure pattern (risk factor).",
    "PMI": "Previous heart attack / history (higher future risk).",
    "MI": "Heart attack pattern (urgent risk)."
}

def preprocess_image(img_rgb: np.ndarray) -> np.ndarray:
    if img_rgb is None:
        raise ValueError("No image received. Please upload an ECG scan image.")

    img_rgb = img_rgb.astype(np.uint8)
    img_rgb = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    img_rgb = img_rgb.astype("float32") / 255.0
    img_rgb = np.expand_dims(img_rgb, axis=0)  # (1, 224, 224, 3)
    return img_rgb

def risk_badge(r: float) -> str:
    if r < 0.33:
        return "🟢 LOW RISK"
    elif r < 0.66:
        return "🟠 MEDIUM RISK"
    return "🔴 HIGH RISK"

def compute_heart_attack_risk(probs: np.ndarray) -> float:
    """
    probs order: [HB, MI, Normal, PMI]
    Weighted risk indicator (0..1).

    - MI contributes most (urgent)
    - PMI contributes high (history increases future risk)
    - HB contributes moderate (risk factor)
    - Normal reduces risk
    """
    p_hb     = float(probs[0])
    p_mi     = float(probs[1])
    p_normal = float(probs[2])
    p_pmi    = float(probs[3])

    risk = (1.00 * p_mi) + (0.70 * p_pmi) + (0.40 * p_hb) - (0.20 * p_normal)
    return float(np.clip(risk, 0.0, 1.0))

def predict_ecg(img_rgb: np.ndarray):
    x = preprocess_image(img_rgb)

    probs = model.predict(x, verbose=0)[0]  # shape (4,)
    class_probs = {IDX_TO_LABEL[i]: float(probs[i]) for i in range(len(probs))}

    predicted_idx = int(np.argmax(probs))
    predicted_label = IDX_TO_LABEL[predicted_idx]

    # NEW: risk indicator using HB + PMI + MI (and Normal reduces)
    risk_prob = compute_heart_attack_risk(probs)
    badge = risk_badge(risk_prob)

    note = (
        f"Predicted class: {predicted_label}\n"
        f"Meaning: {LABEL_MEANING[predicted_label]}\n\n"
        f"Heart-attack likelihood (risk indicator): {risk_prob:.4f}  →  {badge}\n\n"
        "⚠️ Educational use only — not a medical diagnosis."
    )

    return note, risk_prob, badge, class_probs


demo = gr.Interface(
    fn=predict_ecg,
    inputs=gr.Image(type="numpy", label="Upload ECG Scan Image"),
    outputs=[
        gr.Textbox(label="Result", lines=8),
        gr.Number(label="Heart-Attack Likelihood (Risk Indicator)", precision=4),
        gr.Textbox(label="Risk Level (Badge)"),
        gr.Label(label="Class Probabilities (HB / MI / Normal / PMI)")
    ],
    title="MYHEART — ECG Heart Attack Risk Predictor (Explainable AI)",
    description=(
        "Upload an ECG scan image. The model predicts the ECG class and produces a heart-attack risk indicator "
        "computed from MI/PMI/HB probabilities (Normal reduces risk)."
    )
)

demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
