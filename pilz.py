import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# Titel
st.title("🍄 Pilz Klassifikation KI")
st.write("Lade ein Bild hoch und die KI sagt dir, ob es ein Fliegenpilz oder Pfifferling ist.")

# Modell laden
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("keras_model.h5")
    return model

model = load_model()

# Bildvorverarbeitung
def preprocess_image(image):
    image = image.resize((224, 224))  # gleiche Größe wie beim Training
    image = np.array(image)
    image = image / 255.0  # Normalisieren
    image = np.expand_dims(image, axis=0)
    return image

# Datei-Upload
uploaded_file = st.file_uploader("Bild hochladen...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Hochgeladenes Bild", use_column_width=True)

    processed_image = preprocess_image(image)

    # Vorhersage
    prediction = model.predict(processed_image)
    confidence = float(np.max(prediction))

    class_names = ["Fliegenpilz", "Pfifferling"]
    predicted_class = class_names[np.argmax(prediction)]

    st.subheader("🔎 Ergebnis:")
    st.write(f"**Vorhersage:** {predicted_class}")
    st.write(f"**Sicherheit:** {confidence:.2%}")

    # Warnhinweis
    st.warning("⚠️ Diese KI ersetzt keine professionelle Pilzberatung!")
