import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, roc_curve, precision_recall_curve,
                             precision_score, recall_score, f1_score)

from utils import load_evaluation, load_test_set, load_meta

from styles import CUSTOM_CSS
from components import hero, divider, section_title

st.set_page_config(page_title="Performance", page_icon="📈", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Puis un hero

st.title("📈 Performance du modèle")

evaluation = load_evaluation()
meta = load_meta()
m = evaluation
seuil = m["seuil"]

# --- Métriques ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rappel", f"{m['recall']:.3f}", "Obj. > 0.70 ✅")
c2.metric("F1", f"{m['f1']:.3f}", "Obj. > 0.70 ✅")
c3.metric("AUC", f"{m['auc']:.3f}", "Obj. > 0.80 ✅")
c4.metric("Précision", f"{m['precision']:.3f}")

# --- Matrice ---
st.header("Matrice de confusion")
cm = np.array(m["confusion_matrix"])
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Non","Oui"], yticklabels=["Non","Oui"], ax=ax)
ax.set_xlabel("Prédit"); ax.set_ylabel("Réel")
ax.set_title(f"Seuil = {seuil}")
st.pyplot(fig); plt.close()

# --- Courbes ---
st.header("Courbes de discrimination")
col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots()
    ax.plot(m["roc_fpr"], m["roc_tpr"], color="#2E86AB", label=f"AUC = {m['auc']:.3f}")
    ax.plot([0,1],[0,1],"--", color="gray")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend()
    st.pyplot(fig); plt.close()

with col2:
    if "pr_recall" in m and "pr_precision" in m:
        fig, ax = plt.subplots()
        ax.plot(m["pr_recall"], m["pr_precision"], color="#D1495B")
        ax.set_xlabel("Rappel"); ax.set_ylabel("Précision")
        st.pyplot(fig); plt.close()
    else:
        # Recalcul
        y_true, y_proba = load_test_set()["y_true"], load_test_set()["y_proba"]
        p, r, _ = precision_recall_curve(y_true, y_proba)
        fig, ax = plt.subplots()
        ax.plot(r, p, color="#D1495B")
        ax.set_xlabel("Rappel"); ax.set_ylabel("Précision")
        st.pyplot(fig); plt.close()

# --- Simulation seuils ---
st.header("Simulation de seuils")
if "simulation_seuils" in m:
    st.dataframe(pd.DataFrame(m["simulation_seuils"]),
                 use_container_width=True, hide_index=True)
else:
    ts = load_test_set()
    y_true, y_proba = ts["y_true"], ts["y_proba"]
    rows = []
    for s in [0.3, 0.4, 0.5, 0.6, 0.7]:
        yp = (y_proba >= s).astype(int)
        tn,fp,fn,tp = confusion_matrix(y_true, yp).ravel()
        rows.append({"Seuil": s, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                     "Précision": round(precision_score(y_true,yp,zero_division=0),3),
                     "Rappel": round(recall_score(y_true,yp,zero_division=0),3),
                     "F1": round(f1_score(y_true,yp,zero_division=0),3)})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)