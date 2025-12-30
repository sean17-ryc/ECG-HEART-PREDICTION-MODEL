import os
import numpy as np
import cv2
import gradio as gr
from tensorflow.keras.models import load_model

# Load your trained CNN model
MODEL_PATH = "ecg_model.keras"
model = load_model(MODEL_PATH)

# Class mapping from your notebook
IDX_TO_LABEL = {
    0: "HB",
    1: "MI",
    2: "Normal",
    3: "PMI"
}

def preprocess_image(img_rgb: np.ndarray) -> np.ndarray:
    """
    Gradio gives an RGB image as numpy array (H,W,3).
    We resize to 224x224, normalize, and add batch dimension.
    """
    if img_rgb is None:
        raise ValueError("No image received. Please upload an ECG scan image.")

    # Ensure uint8
    img_rgb = img_rgb.astype(np.uint8)

    # Resize to model input
    img_rgb = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)

    # Normalize
    img_rgb = img_rgb.astype("float32") / 255.0

    # Add batch
    img_rgb = np.expand_dims(img_rgb, axis=0)  # (1, 224, 224, 3)
    return img_rgb

def predict_ecg(img_rgb: np.ndarray):
    x = preprocess_image(img_rgb)

    # Predict probabilities (softmax output assumed)
    probs = model.predict(x, verbose=0)[0]  # shape (4,)

    # Build readable outputs
    class_probs = {IDX_TO_LABEL[i]: float(probs[i]) for i in range(len(probs))}
    predicted_idx = int(np.argmax(probs))
    predicted_label = IDX_TO_LABEL[predicted_idx]

    # Define risk as MI + PMI
    risk_prob = float(class_probs.get("MI", 0.0) + class_probs.get("PMI", 0.0))

    # A friendly interpretation
    note = (
        f"Predicted class: {predicted_label}\n"
        f"Heart-attack risk probability (MI+PMI): {risk_prob:.4f}\n\n"
        "Note: This is a model prediction for educational use — not a medical diagnosis."
    )

    return note, risk_prob, class_probs


demo = gr.Interface(
    fn=predict_ecg,
    inputs=gr.Image(type="numpy", label="Upload ECG Scan Image"),
    outputs=[
        gr.Textbox(label="Result"),
        gr.Number(label="Risk Probability (MI + PMI)", precision=4),
        gr.Label(label="Class Probabilities (HB / MI / Normal / PMI)")
    ],
    title="ECG Heart Attack Risk Predictor",
    description="Upload an ECG scan image and get the predicted class + probability of MI/PMI risk."
)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        share=True  # helps in environments where localhost isn't accessible
    )
