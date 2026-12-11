import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]      # racine du projet
sys.path.insert(0, str(ROOT))                   # pour pouvoir faire "from src.data import ..."

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from src.data import DEFAULT_ROOT, load_activity_labels, load_feature_names, load_split

st.set_page_config(page_title="SmartMove", page_icon="🏃", layout="wide")

LABELS = load_activity_labels()                 # {1: "WALKING", 2: "WALKING_UPSTAIRS", ...}
FR = {"WALKING": "Marche", "WALKING_UPSTAIRS": "Monte un escalier",
      "WALKING_DOWNSTAIRS": "Descend un escalier",
      "SITTING": "Assis", "STANDING": "Debout", "LAYING": "Allongé"}
FEATURES = load_feature_names()                 # les 561 noms de colonnes attendus


# ---------- Fonctions utilitaires ----------
@st.cache_resource                              # chargé une seule fois, pas à chaque clic
def get_model():
    return joblib.load(ROOT / "models" / "logreg.joblib")   # standardisation + régression logistique

@st.cache_data
def get_test():
    return load_split("test")                   # X_test, y_test, subject_test

def read_signal(name, row):
    """Lit la ligne `row` d'un fichier Inertial Signals (128 valeurs = une fenêtre)."""
    f = DEFAULT_ROOT / "test" / "Inertial Signals" / f"{name}_test.txt"
    with open(f) as fh:
        for i, line in enumerate(fh):
            if i == row:
                return np.array(line.split(), dtype=float)

def check_schema(df):
    """Contrôle le nombre, les noms et l'ordre des colonnes. Retourne (ok, message)."""
    if df.shape[1] != 561:
        return False, f"{df.shape[1]} colonnes reçues, 561 attendues."
    if list(df.columns) != FEATURES:
        missing = [c for c in FEATURES if c not in df.columns]
        if missing:
            return False, f"Noms de colonnes incompatibles (ex. manquant : {missing[:3]})."
        return False, "Les 561 colonnes sont présentes mais dans un ordre différent."
    if df.isna().any().any():
        return False, "Le fichier contient des valeurs manquantes."
    if not np.issubdtype(df.values.dtype, np.number):
        return False, "Toutes les colonnes doivent être numériques."
    return True, "Schéma conforme."

def show_prediction(model, X, titles):
    pred = model.predict(X)
    proba = model.predict_proba(X)
    out = pd.DataFrame({
        "observation": titles,
        "activité prédite": [FR[LABELS[p]] for p in pred],
        "confiance du modèle": proba.max(1).round(3),
    })
    st.dataframe(out, width="stretch")
    return pred, proba, list(model.classes_)


# ---------- Page ----------
st.title("SmartMove : reconnaissance d'activités à partir d'un smartphone")
st.caption("Modèle : régression logistique (C = 0,01) avec standardisation, entraînée sur 21 personnes. "
           "Entrée : les 561 caractéristiques précalculées du jeu UCI HAR.")

model = get_model()
mode = st.sidebar.radio("Source des observations", ["Observation du jeu de test", "Importer un CSV"])

if mode == "Observation du jeu de test":
    Xte, yte, gte = get_test()
    subject = st.sidebar.selectbox("Participant", sorted(gte.unique()))
    idx = np.where(gte.values == subject)[0]                 # lignes de ce participant
    pos = st.sidebar.slider("Fenêtre n°", 0, len(idx) - 1, 0)
    row = int(idx[pos])
    X = Xte.iloc[[row]]                                       # double crochets : reste un DataFrame

    pred, proba, classes = show_prediction(model, X, [f"test, ligne {row}, participant {subject}"])
    vrai = LABELS[int(yte.iloc[row])]
    predit = LABELS[int(pred[0])]
    msg = f"Activité prédite : {FR[predit]} | activité réelle : {FR[vrai]}"
    (st.success if predit == vrai else st.error)(msg)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Probabilités par classe")
        st.bar_chart(pd.Series(proba[0], index=[FR[LABELS[c]] for c in classes]))
        st.warning("Ces valeurs viennent du softmax de la régression logistique. Elles ne sont pas "
                   "garanties d'être calibrées : 0,8 ne veut pas dire que le modèle a raison 80 % du temps.")
    with c2:
        st.subheader("Signal d'accélération du corps (2,56 s)")
        sig = pd.DataFrame({ax: read_signal(f"body_acc_{ax}", row) for ax in "xyz"})
        sig.index = np.arange(128) / 50                       # temps en secondes (50 Hz)
        st.line_chart(sig)

    st.subheader("Variables d'orientation (gravité)")
    cols = ["tGravityAcc-mean()-X", "tGravityAcc-mean()-Y", "tGravityAcc-mean()-Z"]
    st.dataframe(X[cols].T.rename(columns={X.index[0]: "valeur"}))

else:
    up = st.sidebar.file_uploader("CSV de 561 colonnes (avec en-tête)", type="csv")
    st.info("Le fichier doit contenir exactement les 561 colonnes du jeu UCI HAR, "
            "avec les mêmes noms et le même ordre.")
    sample = get_test()[0].head(5)
    st.download_button("Télécharger un CSV d'exemple", sample.to_csv(index=False), "exemple_smartmove.csv")

    if up is not None:
        df = pd.read_csv(up)
        ok, msg = check_schema(df)
        if not ok:
            st.error(f"Fichier incompatible : {msg}")
        else:
            st.success(msg)
            pred, proba, classes = show_prediction(model, df, [f"ligne {i}" for i in range(len(df))])
            st.subheader("Répartition des activités prédites")
            st.bar_chart(pd.Series([FR[LABELS[p]] for p in pred]).value_counts())
            st.warning("Les probabilités ne sont pas garanties d'être calibrées.")