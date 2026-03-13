"""
DeepFake Detection — Gradio UI with Grad-CAM XAI
=================================================
Run inside python-lab container:
    python app.py

Then open the URL shown in terminal (usually http://0.0.0.0:7860)
and access from your browser at http://localhost:7860
"""

import os
import numpy as np
import cv2
import gradio as gr
import tensorflow as tf
from PIL import Image

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH = "/tmp/deepfake_efficientnetb1_best.keras"
if not os.path.exists(MODEL_PATH):
    MODEL_PATH = "/tmp/deepfake_efficientnetb1_final.h5"
IMG_H, IMG_W = 240, 240
# ─────────────────────────────────────────────────────────────────────────────

print(f"Loading model from {MODEL_PATH} ...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded.")

# Find the last convolutional layer for Grad-CAM
# EfficientNetB1's last conv layer is 'top_conv'
GRADCAM_LAYER = None
for layer in reversed(model.layers):
    if isinstance(layer, tf.keras.layers.Conv2D):
        GRADCAM_LAYER = layer.name
        break
print(f"Grad-CAM target layer: {GRADCAM_LAYER}")


def preprocess_image(pil_img):
    """Resize and convert PIL image to model input tensor."""
    img = pil_img.convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
    arr = np.array(img, dtype=np.float32)          # [0,255] — EfficientNet normalizes internally
    return np.expand_dims(arr, axis=0)              # (1, 240, 240, 3)


def compute_gradcam(img_tensor):
    """
    Compute Grad-CAM heatmap for the predicted class.
    Returns a heatmap array in [0,1] range, same spatial size as input.
    """
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(GRADCAM_LAYER).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor, training=False)
        # predictions shape: (1, 1) — sigmoid output
        pred_class = predictions[:, 0]

    # Gradients of the prediction w.r.t. the conv layer output
    grads = tape.gradient(pred_class, conv_outputs)          # (1, h, w, c)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))     # (c,)

    conv_outputs = conv_outputs[0]                           # (h, w, c)
    # Weight each channel by its gradient importance
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]   # (h, w, 1)
    heatmap = tf.squeeze(heatmap)                            # (h, w)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def overlay_heatmap(original_pil, heatmap):
    """Overlay a Grad-CAM heatmap on the original image."""
    orig = np.array(original_pil.convert("RGB").resize((IMG_W, IMG_H)))

    # Resize heatmap to image size
    heatmap_resized = cv2.resize(heatmap, (IMG_W, IMG_H))
    heatmap_color   = cv2.applyColorMap(
        np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET
    )
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

    # Blend: 60% original + 40% heatmap
    overlay = (0.6 * orig + 0.4 * heatmap_color).astype(np.uint8)
    return Image.fromarray(overlay)


def predict(pil_image):
    """Main prediction function called by Gradio."""
    if pil_image is None:
        return "Please upload an image.", None, None

    # Preprocess
    img_tensor = preprocess_image(pil_image)

    # Predict
    score = float(model.predict(img_tensor, verbose=0)[0][0])
    is_fake = score > 0.5
    label   = "🔴 FAKE" if is_fake else "🟢 REAL"
    confidence = score if is_fake else (1.0 - score)

    result_text = (
        f"**Prediction: {label}**\n\n"
        f"Confidence: **{confidence * 100:.1f}%**\n\n"
        f"Fake probability: {score * 100:.1f}%\n"
        f"Real probability: {(1 - score) * 100:.1f}%"
    )

    # Grad-CAM heatmap
    heatmap         = compute_gradcam(img_tensor)
    overlay_image   = overlay_heatmap(pil_image, heatmap)

    # Pure heatmap (for display)
    heatmap_resized = cv2.resize(heatmap, (IMG_W, IMG_H))
    heatmap_color   = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    heatmap_pil     = Image.fromarray(cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB))

    return result_text, overlay_image, heatmap_pil


# ── Gradio UI ─────────────────────────────────────────────────────────────────
with gr.Blocks(
    title="DeepFake Image Detector",
    theme=gr.themes.Soft(primary_hue="red"),
    css="""
        .result-box { font-size: 1.2em; padding: 12px; border-radius: 8px; }
        .fake-result { background: #ffe5e5; border-left: 5px solid #e53e3e; }
        .real-result { background: #e5ffe8; border-left: 5px solid #38a169; }
        footer { display: none !important; }
    """
) as demo:

    gr.Markdown("""
    # 🎭 DeepFake Image Detection
    ### Powered by EfficientNetB1 + Grad-CAM Explainable AI
    Upload an image to detect if it's **Real** or **Fake (AI-generated)**.
    The **Grad-CAM heatmap** shows which regions influenced the decision — red = high importance.
    """)

    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(
                type="pil",
                label="📁 Upload Image",
                height=300,
            )
            submit_btn = gr.Button("🔍 Analyze Image", variant="primary", size="lg")

        with gr.Column(scale=2):
            result_text = gr.Markdown(label="Prediction Result")

            with gr.Row():
                overlay_out = gr.Image(
                    label="🔥 Grad-CAM Overlay (Why this prediction?)",
                    height=240,
                )
                heatmap_out = gr.Image(
                    label="🗺️ Attention Heatmap",
                    height=240,
                )

    submit_btn.click(
        fn=predict,
        inputs=[input_image],
        outputs=[result_text, overlay_out, heatmap_out],
    )

    gr.Markdown("""
    ---
    **How to read the heatmap:**
    🔴 **Red regions** = Model focused here most to make its decision
    🟡 **Yellow regions** = Medium importance
    🔵 **Blue regions** = Low importance

    *This XAI visualization uses Gradient-weighted Class Activation Mapping (Grad-CAM)*
    """)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",    # accessible from outside container
        server_port=7860,
        share=False,              # set True to get a public URL
        show_error=True,
    )
