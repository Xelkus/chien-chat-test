import json
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

TAILLE_IMAGE = (128, 128)

st.set_page_config(page_title="Classification Chat / Chien", page_icon="🐾")
st.title("🐱🐶 Classification d'images : Chat ou Chien ?")
st.write("Téléversez une image et le modèle prédit s'il s'agit d'un chat ou d'un chien.")

@st.cache_resource
def charger_modele():
    modele = tf.keras.models.load_model("modele_chat_chien.keras")
    with open("mapage_classes.json") as f:
        mapage = json.load(f)
    # inverse le mapage {'chat':0,'chien':1} -> {0:'chat', 1:'chien'}
    mapage_inverse = {v: k for k, v in mapage.items()}
    return modele, mapage_inverse

modele, mapage_inverse = charger_modele()

fichier_televerse = st.file_uploader("Choisissez une image", type=["jpg", "jpeg", "png"])

if fichier_televerse is not None:
    image = Image.open(fichier_televerse).convert("RGB")
    st.image(image, caption="Image téléversée", use_column_width=True)

    image_pretraitee = image.resize(TAILLE_IMAGE)
    tableau_image = np.array(image_pretraitee) / 255.0
    tableau_image = np.expand_dims(tableau_image, axis=0)

    probabilite = float(modele.predict(tableau_image).ravel()[0])
    classe_predite = 1 if probabilite >= 0.5 else 0
    etiquette = mapage_inverse[classe_predite]
    confiance = probabilite if classe_predite == 1 else 1 - probabilite

    st.subheader(f"Prédiction : **{etiquette.upper()}**")
    st.write(f"Confiance du modèle : {confiance * 100:.1f} %")
