import sys, io
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import transformations  # noqa: F401

from utils import load_model, load_vars, load_meta, load_data_full

from styles import CUSTOM_CSS
from components import hero, divider, section_title

st.set_page_config(page_title="Ciblage de masse", page_icon="📁", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Puis un hero


st.title("📁 Ciblage de masse")

model = load_model()
vars_retenues = load_vars()
meta = load_meta()
seuil = meta["seuil"]
seuil_p = meta["seuil_prioritaire"]

st.markdown("Chargez un fichier CSV de ménages → scores de ciblage triés par probabilité.")

uploaded = st.file_uploader("Fichier CSV", type=["csv"])

if st.button("🎲 Démo : 500 ménages de la base"):
    demo = load_data_full().sample(500, random_state=42)
    cols_keep = [c for c in vars_retenues if c in demo.columns]
    cols_meta = [c for c in ["key", "regions", "departements"] if c in demo.columns]
    demo = demo[cols_meta + cols_keep]
    uploaded = io.BytesIO(demo.to_csv(index=False).encode())

if uploaded is not None:
    df_in = pd.read_csv(uploaded)
    st.success(f"✅ {len(df_in):,} lignes chargées")

    # Garde défensive
    cols_derivees = ["score_ciblage", "rang_ciblage", "prioritaire"]
    df_in = df_in.drop(columns=[c for c in cols_derivees if c in df_in.columns],
                       errors="ignore")

    for c in vars_retenues:
        if c not in df_in.columns:
            df_in[c] = np.nan
    X = df_in[vars_retenues]

    with st.spinner("Calcul des probabilités..."):
        probas = model.predict_proba(X)[:, 1]

    df_out = df_in.copy()
    df_out["score_ciblage"] = probas.round(4)
    df_out["decision"] = np.where(probas >= seuil, "Bénéficiaire", "Non-bénéficiaire")
    df_out["prioritaire"] = (probas >= seuil_p).astype(int)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ménages", f"{len(df_out):,}")
    c2.metric("Prédits bénéficiaires", f"{(probas>=seuil).sum():,}")
    c3.metric("Prioritaires", f"{df_out['prioritaire'].sum():,}")
    c4.metric("Seuil", f"{seuil}")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(probas, bins=30, color="#2E86AB", edgecolor="white")
    ax.axvline(seuil, color="red", ls="--", label=f"Seuil {seuil}")
    ax.axvline(seuil_p, color="green", ls="--", label="Top 30 %")
    ax.legend()
    st.pyplot(fig); plt.close()

    st.subheader("🏆 Top ménages prioritaires")
    n = st.slider("Afficher N", 10, min(500, len(df_out)), 50)
    cols_show = [c for c in ["key","regions","departements",
                             "score_ciblage","decision","prioritaire"] if c in df_out]
    st.dataframe(
        df_out.sort_values("score_ciblage", ascending=False).head(n)[cols_show],
        use_container_width=True, hide_index=True
    )

    st.markdown("---")
    st.download_button(
        "⬇️ Toutes les prédictions",
        df_out.to_csv(index=False).encode("utf-8-sig"),
        file_name="predictions_papa.csv", mime="text/csv"
    )
    n_benef = int((probas>=seuil).sum())
    if n_benef > 0:
        st.download_button(
            f"⬇️ {n_benef:,} bénéficiaires prédits",
            df_out[probas>=seuil].to_csv(index=False).encode("utf-8-sig"),
            file_name="beneficiaires_predits.csv", mime="text/csv"
        )