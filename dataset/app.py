
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

st.set_page_config(
    page_title="Identifikasi Daun Sirih",
    page_icon="🌿"
)

st.title("Identifikasi Kelas Daun Sirih")
st.write(
    "Unggah gambar daun sirih untuk mendapatkan "
    "prediksi kelas berdasarkan model CNN."
)

model_path = Path("model/model_daun_sirih.keras")

if not model_path.exists():
    st.error(
        "Model belum ditemukan. Jalankan train.py "
        "terlebih dahulu."
    )
    st.stop()

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(model_path)

model = load_model()

# Urutan kelas harus sama dengan train_ds.class_names
class_names = [
    "Hijau_Antraknos",
    "Hijau_Karat",
    "Hijau_Sehat",
    "Merah_Sehat"
]

uploaded_file = st.file_uploader(
    "Pilih gambar daun sirih",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Gambar yang diunggah",
             use_container_width=True)

    image = image.resize((224, 224))
    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)[0]
    predicted_index = int(np.argmax(predictions))

    st.subheader("Hasil Prediksi")
    st.write("Kelas:", class_names[predicted_index])
    st.write(
        f"Skor prediksi: "
        f"{predictions[predicted_index] * 100:.2f}%"
    )
    st.caption(
        "Skor prediksi bukan kepastian diagnosis penyakit."
    )
