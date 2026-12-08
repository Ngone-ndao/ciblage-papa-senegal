import sys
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

st.set_page_config(page_title="Prédiction", page_icon="🎯", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Puis un hero

st.title("🎯 Prédiction individuelle")

model = load_model()
vars_retenues = load_vars()
meta = load_meta()
df = load_data_full()
seuil = meta["seuil"]


# ============================================================
# Cache : background + explainer SHAP
# ============================================================
@st.cache_resource
def get_background(_df, _vars):
    return _df[_vars].sample(min(100, len(_df)), random_state=42)


@st.cache_resource
def get_explainer(_model, _background, _cols):
    import shap

    def predict_proba_df(data):
        if isinstance(data, np.ndarray):
            data = pd.DataFrame(data, columns=_cols)
        return _model.predict_proba(data)[:, 1]

    return shap.KernelExplainer(predict_proba_df, _background)


# ============================================================
# Réinitialisation
# ============================================================
if st.button("🔄 Nouvelle prédiction"):
    for key in ["has_prediction", "proba", "decision", "X_input"]:
        st.session_state.pop(key, None)
    st.rerun()


# ============================================================
# Formulaire de saisie
# ============================================================
with st.form("form"):
    st.subheader("Caractéristiques du ménage")
    inputs = {}
    cols = st.columns(3)
    for i, col in enumerate(vars_retenues):
        with cols[i % 3]:
            s = df[col]
            if pd.api.types.is_numeric_dtype(s):
                default = float(s.median())
                inputs[col] = st.number_input(
                    col,
                    value=default,
                    min_value=float(s.min()),
                    max_value=float(s.max()),
                    key=f"input_{col}",
                )
            else:
                opts = sorted(s.dropna().astype(str).unique().tolist())
                inputs[col] = st.selectbox(col, opts, key=f"input_{col}")
    submitted = st.form_submit_button("🔮 Prédire", use_container_width=True)


# ============================================================
# Calcul de la prédiction → stockage en session_state
# ============================================================
if submitted:
    X = pd.DataFrame([inputs])[vars_retenues]
    proba = float(model.predict_proba(X)[0, 1])
    decision = "Bénéficiaire" if proba >= seuil else "Non-bénéficiaire"

    st.session_state["proba"] = proba
    st.session_state["decision"] = decision
    st.session_state["X_input"] = X
    st.session_state["has_prediction"] = True


# ============================================================
# Affichage persistant (hors du formulaire)
# ============================================================
if st.session_state.get("has_prediction", False):
    proba = st.session_state["proba"]
    decision = st.session_state["decision"]
    X = st.session_state["X_input"]

    st.markdown("---")
    c1, c2, c3 = st.columns(3)
    c1.metric("Probabilité", f"{proba:.1%}")
    c2.metric("Seuil appliqué", f"{seuil:.2f}")
    c3.metric("Décision", decision)
    st.progress(min(proba, 1.0))

    if proba >= seuil:
        st.success(f"✅ Prédit **bénéficiaire** ({proba:.1%} ≥ {seuil})")
    else:
        st.info(f"ℹ️ Prédit **non-bénéficiaire** ({proba:.1%} < {seuil})")

    # ============================================================
    # SHAP
    # ============================================================
    st.markdown("---")
    st.subheader("🔍 Pourquoi cette prédiction ?")
    st.caption("Contributions SHAP calculées sur le pipeline complet.")

    with st.spinner("Calcul des contributions SHAP (10–30 s)..."):
        try:
            background = get_background(df, vars_retenues)
            explainer = get_explainer(model, background, vars_retenues)
            shap_values = explainer.shap_values(X, nsamples=100)

            contrib = pd.Series(np.array(shap_values).ravel(), index=vars_retenues)
            top = contrib.reindex(
                contrib.abs().sort_values(ascending=False).index
            ).head(12)

            fig, ax = plt.subplots(figsize=(9, 5))
            colors = ["#2E86AB" if v > 0 else "#D1495B" for v in top.values[::-1]]
            ax.barh(top.index[::-1], top.values[::-1], color=colors)
            ax.axvline(0, color="black", lw=0.8)
            ax.set_xlabel("Contribution SHAP (impact sur la probabilité)")
            ax.set_title(f"Top 12 contributions — Prédiction : {proba:.3f}")
            st.pyplot(fig)
            plt.close()

            with st.expander("Voir le détail des contributions"):
                table = pd.DataFrame({
                    "Variable": top.index,
                    "Contribution": top.values.round(4),
                    "Sens": [
                        "↑ pousse vers bénéficiaire" if v > 0
                        else "↓ pousse vers non-bénéficiaire"
                        for v in top.values
                    ],
                })
                st.dataframe(table, use_container_width=True, hide_index=True)

        except Exception as e:
            st.warning(f"SHAP indisponible : {e}")

    # ============================================================
    # Simulation d'un autre seuil (réactive)
    # ============================================================
    st.markdown("---")
    st.subheader("🔧 Simuler un autre seuil")
    st.caption("Déplacez le slider pour voir l'impact du seuil sur la décision.")

    seuil_alt = st.slider(
        "Seuil alternatif",
        min_value=0.0,
        max_value=1.0,
        value=float(seuil),
        step=0.01,
        key="seuil_alt",
    )

    decision_alt = "Bénéficiaire" if proba >= seuil_alt else "Non-bénéficiaire"

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Probabilité", f"{proba:.1%}")
    col2.metric("Seuil simulé", f"{seuil_alt:.2f}")
    col3.metric("Décision simulée", decision_alt)
    col4.metric("Marge (proba − seuil)", f"{(proba - seuil_alt):+.3f}")

    if decision_alt == "Bénéficiaire":
        st.success(f"✅ Avec un seuil de **{seuil_alt:.2f}** : **{decision_alt}**")
    else:
        st.warning(f"⚠️ Avec un seuil de **{seuil_alt:.2f}** : **{decision_alt}**")

    st.caption(
        f"La probabilité ({proba:.1%}) est "
        f"{'supérieure ou égale' if proba >= seuil_alt else 'inférieure'} "
        f"au seuil simulé ({seuil_alt:.2f})."
    )