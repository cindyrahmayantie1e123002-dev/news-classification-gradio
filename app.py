import gradio as gr
import numpy as np
import re
import pickle

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# =====================
# LOAD MODEL
# =====================
model_lstm = load_model("model_lstm.keras")
model_gru = load_model("model_gru.keras")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

MAX_LEN = 120

# =====================
# CLEAN TEXT
# =====================
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

# =====================
# PREDICT
# =====================
def predict(text):
    text = clean_text(text)
    seq = tokenizer.texts_to_sequences([text])
    pad = pad_sequences(seq, maxlen=MAX_LEN)

    pred_lstm = model_lstm.predict(pad)
    pred_gru = model_gru.predict(pad)

    pred_final = (pred_lstm + pred_gru) / 2

    idx = np.argmax(pred_final)
    label = le.inverse_transform([idx])[0]
    confidence = float(np.max(pred_final)) * 100

    # warna kategori
    color_map = {
        "sport": "🟢 SPORT",
        "food": "🟠 FOOD",
        "health": "🔵 HEALTH",
        "oto": "🟣 OTO"
    }

    label_display = color_map.get(label, label.upper())

    return label_display, f"{confidence:.2f}%"

# =====================
# CLEAR
# =====================
def clear():
    return "", "", ""

# =====================
# CUSTOM CSS
# =====================
custom_css = """
body {
    background: linear-gradient(to right, #eef2ff, #e0f2fe);
}

.gradio-container {
    font-family: 'Segoe UI', sans-serif;
}

.card {
    background: white;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.1);
}
"""

# =====================
# UI
# =====================
with gr.Blocks(css=custom_css) as app:

    gr.Markdown("""
    # 📰 Klasifikasi Berita Indonesia
  
    """)

    with gr.Row():

        with gr.Column():
            with gr.Group(elem_classes="card"):

                text_input = gr.Textbox(
                    label="Masukkan Teks Berita",
                    placeholder="Contoh: Timnas Indonesia menang 2-0...",
                    lines=6
                )

                btn_predict = gr.Button("🔍 Prediksi", variant="primary")
                btn_clear = gr.Button("🗑️ Reset")

        with gr.Column():
            with gr.Group(elem_classes="card"):

                gr.Markdown("## 📊 Hasil Klasifikasi")

                label_output = gr.Textbox(label="Kategori")
                conf_output = gr.Textbox(label="Confidence")

    # ACTION
    btn_predict.click(fn=predict, inputs=text_input, outputs=[label_output, conf_output])
    btn_clear.click(fn=clear, outputs=[text_input, label_output, conf_output])

# RUN
app.launch()