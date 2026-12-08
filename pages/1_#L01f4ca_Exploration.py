import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from utils import load_data_full, load_scores

from styles import CUSTOM_CSS
from components import hero, divider, section_title

st.set_page_config(page_title="Exploration", page_icon="📊", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Puis un hero


st.title("📊 Analyse exploratoire")



df = load_data_full()
scores = load_scores()
# Rappel du parcours
st.markdown(f"""
<div style="background: #F1F8E9; border-radius: 8px; padding: 16px;
            border-left: 4px solid #2E7D32; margin: 16px 0;">
<p style="color: #1B2E1B; margin: 0; font-size: 0.95rem;">
📌 <strong>Base analysée</strong> : {len(df):,} ménages × {df.shape[1]} variables
(sur les <strong>4 533 initiales</strong> — 3 observations supprimées pour superficie nulle).
</p>
</div>
""", unsafe_allow_html=True)

# Fusion scores + données
dfm = df.merge(scores, on="key", how="left")

# ============================================================
# NORMALISATION DE LA CIBLE (gère 0/1 et 'Oui'/'Non')
# ============================================================
ben = dfm["beneficiaire"]
if ben.dtype == bool:
    dfm["beneficiaire_norm"] = ben.map({True: "Oui", False: "Non"})
elif pd.api.types.is_numeric_dtype(ben):
    dfm["beneficiaire_norm"] = ben.map({1: "Oui", 0: "Non", 1.0: "Oui", 0.0: "Non"})
else:
    dfm["beneficiaire_norm"] = (
        ben.astype(str).str.strip().str.lower()
        .map({"oui": "Oui", "non": "Non", "1": "Oui", "0": "Non",
              "1.0": "Oui", "0.0": "Non", "true": "Oui", "false": "Non"})
    )

# --- 1. Distribution cible ---
st.header("1. Distribution de la variable cible")

counts = (
    dfm["beneficiaire_norm"]
    .value_counts()
    .reindex(["Non", "Oui"])
    .fillna(0)
    .astype(int)
)

col1, col2 = st.columns([1, 1])
with col1:
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Non", "Oui"], counts.values, color=["#D1495B", "#2E86AB"])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width()/2, v + max(30, len(dfm)*0.01),
                f"{v}\n({v/len(dfm)*100:.1f}%)", ha="center", fontsize=10)
    ax.set_ylabel("Effectifs")
    ax.set_xlabel("Bénéficiaire")
    st.pyplot(fig); plt.close()

with col2:
    st.markdown(f"""
    **Effectifs :**
    - Bénéficiaires : **{counts['Oui']:,}**
    - Non-bénéficiaires : **{counts['Non']:,}**
    - Total : **{len(dfm):,}**
    """)

# --- 2. Disparités régionales ---
st.header("2. Disparités géographiques")

region_stats = (
    dfm.assign(ben=(dfm["beneficiaire_norm"] == "Oui").astype(int))
    .groupby("regions")
    .agg(n=("ben", "size"), taux=("ben", "mean"))
    .sort_values("taux", ascending=False)
    .reset_index()
)
region_stats["taux_pct"] = (region_stats["taux"] * 100).round(1)

fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(data=region_stats, x="taux_pct", y="regions", ax=ax, palette="viridis")
ax.set_xlabel("Taux de bénéficiaires (%)")
ax.set_ylabel("")
ax.axvline(
    x=(dfm["beneficiaire_norm"] == "Oui").mean() * 100,
    color="red", linestyle="--", label="Moyenne nationale"
)
ax.legend()
st.pyplot(fig); plt.close()

# --- 3. Variables numériques ---
st.header("3. Comparaison variables numériques")

num_cols = dfm.select_dtypes("number").columns.tolist()
num_cols = [c for c in num_cols
            if c not in ["score_ciblage", "rang_ciblage", "prioritaire"]]

if num_cols:
    var = st.selectbox("Variable à comparer", num_cols)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=dfm, x="beneficiaire_norm", y=var, ax=ax, palette="Set2")
    st.pyplot(fig); plt.close()

# --- 4. Variable catégorielle croisée ---
st.header("4. Variables catégorielles croisées")

cat_cols = [
    c for c in dfm.select_dtypes("object").columns
    if c not in ["key", "beneficiaire", "beneficiaire_norm",
                 "type_subvention", "regions", "departements"]
]

if cat_cols:
    var = st.selectbox("Variable catégorielle", cat_cols)
    cross = pd.crosstab(dfm[var], dfm["beneficiaire_norm"], normalize="index") * 100
    st.dataframe(cross.round(1), use_container_width=True)

# --- 5. Scores de ciblage ---
st.header("5. Distribution des scores de ciblage")

fig, ax = plt.subplots(figsize=(9, 4))
ax.hist(dfm["score_ciblage"], bins=40, color="#2E86AB", edgecolor="white")
ax.axvline(0.4, color="red", linestyle="--", label="Seuil (0.4)")
ax.axvline(0.645, color="green", linestyle="--", label="Priorité (0.645)")
ax.set_xlabel("Score de ciblage")
ax.set_ylabel("Nombre de ménages")
ax.legend()
st.pyplot(fig); plt.close()