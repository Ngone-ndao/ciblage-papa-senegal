"""Utilitaires : chargement des artefacts."""
import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# ⚠️ IMPORTANT : import avant joblib.load
import transformations  # noqa: F401

ROOT = Path(__file__).parent
APP = ROOT / "ciblage_app"


@st.cache_resource
def load_model():
    return joblib.load(APP / "modele_ciblage.pkl")


@st.cache_data
def load_vars():
    return joblib.load(APP / "vars_retenues.pkl")


@st.cache_data
def load_meta():
    return json.load(open(APP / "meta.json"))


@st.cache_data
def load_data_full():
    return pd.read_csv(APP / "data_full.csv")


@st.cache_data
def load_scores():
    return pd.read_csv(APP / "score_ciblage.csv")


@st.cache_data
def load_test_set():
    return pd.read_csv(APP / "test_set.csv")


@st.cache_data
def load_evaluation():
    return joblib.load(APP / "evaluation_model.pkl")


# 👇 LA FONCTION QUI MANQUAIT 👇
@st.cache_data
def load_clusters():
    chemin = APP / "clusters.csv"
    if chemin.exists():
        return pd.read_csv(chemin)
    return None


@st.cache_resource
def get_shap_explainer(_model, _background, _cols):
    """Crée un explainer SHAP robuste pour le pipeline complet."""
    import shap
    import numpy as np

    def predict_proba_df(data):
        if isinstance(data, np.ndarray):
            data = pd.DataFrame(data, columns=_cols)
        return _model.predict_proba(data)[:, 1]

    return shap.KernelExplainer(predict_proba_df, _background)