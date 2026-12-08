def dashboard_page():
    """Dashboard national interactif : indicateurs, performance et ciblage."""
    hero(
        "Tableau de bord décisionnel national",
        "Suivi des bénéficiaires observés et analyse des scores de ciblage des exploitations agricoles au Sénégal — PAPA 2022",
        emoji="📊",
    )

    # Le score estime la proximité avec les profils de bénéficiaires observés.
    st.markdown("""
    <div style="background:#EAF3ED;border:1px solid #D5E5D9;border-left:5px solid #26734D;
                border-radius:12px;padding:14px 18px;margin:12px 0 20px 0;">
      <strong style="color:#174B35;">Note de lecture</strong>
      <div style="color:#40564A;font-size:.93rem;margin-top:5px;">
        Le modèle estime la probabilité qu'une exploitation présente un profil similaire
        à celui des bénéficiaires observés dans les données de 2022. Le score ne mesure
        pas directement la vulnérabilité et ne constitue pas, à lui seul, une décision
        d'éligibilité à une subvention.
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Préparer les colonnes indispensables sans modifier les données sources.
    data = dfm.copy()
    if "score_ciblage" not in data.columns or "regions" not in data.columns:
        st.error("Le Dashboard nécessite les colonnes 'score_ciblage' et 'regions'.")
        return
    data["score_ciblage"] = pd.to_numeric(data["score_ciblage"], errors="coerce")
    data = data.dropna(subset=["regions", "beneficiaire_norm", "score_ciblage"])
    if "prioritaire" not in data.columns:
        data["prioritaire"] = (data["score_ciblage"] >= SEUIL_PRIO).astype(int)
    data["prioritaire"] = pd.to_numeric(data["prioritaire"], errors="coerce").fillna(0).astype(int)

    # ---------------- Filtres interactifs ----------------
    section_title("Filtres d'analyse", "Les indicateurs et graphiques se recalculent selon votre sélection.", "⚙️")
    with st.container(border=True):
        f1, f2, f3 = st.columns([1.4, 1, 1])
        regions = sorted(data["regions"].dropna().astype(str).unique().tolist())
        with f1:
            selected_regions = st.multiselect(
                "Région(s)", options=regions, default=regions,
                help="Toutes les régions du Sénégal sont sélectionnées par défaut."
            )
        with f2:
            selected_status = st.selectbox(
                "Statut observé", ["Tous", "Bénéficiaires", "Non-bénéficiaires"]
            )
        with f3:
            selected_priority = st.selectbox(
                "Niveau de priorité", ["Tous", "Au-dessus du seuil", "Sous le seuil"]
            )
        score_range = st.slider(
            "Plage du score de ciblage", 0.0, 1.0, (0.0, 1.0), 0.01,
            help="Le score est compris entre 0 et 1."
        )

    current = data[data["regions"].astype(str).isin(selected_regions)].copy()
    if selected_status == "Bénéficiaires":
        current = current[current["beneficiaire_norm"] == "Oui"]
    elif selected_status == "Non-bénéficiaires":
        current = current[current["beneficiaire_norm"] == "Non"]
    if selected_priority == "Au-dessus du seuil":
        current = current[current["score_ciblage"] >= SEUIL_PRIO]
    elif selected_priority == "Sous le seuil":
        current = current[current["score_ciblage"] < SEUIL_PRIO]
    current = current[current["score_ciblage"].between(*score_range, inclusive="both")]

    n_scope = len(current)
    n_base = len(data)
    n_obs_benef = int((current["beneficiaire_norm"] == "Oui").sum())
    n_obs_prior = int(current["prioritaire"].sum())
    rate_benef = n_obs_benef / n_scope * 100 if n_scope else 0.0
    rate_prior = n_obs_prior / n_scope * 100 if n_scope else 0.0
    mean_score = current["score_ciblage"].mean() if n_scope else np.nan
    st.caption(
        f"Périmètre affiché : **{n_scope:,}** observations sur **{n_base:,}** "
        f"({n_scope / n_base * 100:.1f}% de la base nationale)."
    )

    # ---------------- KPI recalculés ----------------
    section_title("Indicateurs clés", "Valeurs calculées sur le périmètre filtré.", "📌")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Exploitations analysées", f"{n_scope:,}")
    k2.metric("Bénéficiaires observés", f"{n_obs_benef:,}", f"{rate_benef:.1f}% du périmètre")
    k3.metric("Au-dessus du seuil de priorité", f"{n_obs_prior:,}", f"{rate_prior:.1f}% du périmètre")
    k4.metric("Score moyen", f"{mean_score:.3f}" if pd.notna(mean_score) else "—")
    divider()

    # ---------------- Performance modèle : indépendante des filtres ----------------
    section_title("Performance du modèle", "Évaluation sur le jeu de test ; ces résultats restent fixes lorsque les filtres changent.", "🎯")
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("Rappel", f"{m['recall']:.3f}", "Objectif : > 0,80")
    p2.metric("F1-score", f"{m['f1']:.3f}", "Objectif : > 0,75")
    p3.metric("AUC-ROC", f"{m['auc']:.3f}", "Objectif : > 0,80")
    p4.metric("Exactitude", f"{m['accuracy']:.3f}")

    cm = np.asarray(evaluation.get("confusion_matrix", []), dtype=int)
    if cm.shape == (2, 2):
        cmat, cmnote = st.columns([1.15, 1])
        with cmat:
            st.markdown(f"**Matrice de confusion — seuil opérationnel {SEUIL_OP:.2f}**")
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.imshow(cm, cmap="Greens")
            for i in range(2):
                for j in range(2):
                    color = "white" if cm[i, j] > cm.max() * .52 else "#174B35"
                    ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                            color=color, fontsize=15, fontweight="bold")
            ax.set_xticks([0, 1]); ax.set_xticklabels(["Non", "Oui"])
            ax.set_yticks([0, 1]); ax.set_yticklabels(["Non", "Oui"])
            ax.set_xlabel("Statut prédit"); ax.set_ylabel("Statut observé")
            fig.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)
        with cmnote:
            st.markdown("**Détail de la classification**")
            st.markdown(
                f"- Vrais négatifs : **{cm[0,0]:,}**\n"
                f"- Faux positifs : **{cm[0,1]:,}**\n"
                f"- Faux négatifs : **{cm[1,0]:,}**\n"
                f"- Vrais positifs : **{cm[1,1]:,}**"
            )
            st.info("Un faux négatif est un bénéficiaire observé que le modèle n'a pas identifié comme tel. Cela ne prouve pas à lui seul une vulnérabilité ou une exclusion injustifiée.")
    else:
        st.warning("La matrice de confusion enregistrée n'est pas disponible au format attendu.")
    divider()

    # ---------------- Statut observé ----------------
    section_title("Répartition du statut observé", "Effectifs des bénéficiaires et non-bénéficiaires dans la sélection courante.", "👥")
    if n_scope:
        left, right = st.columns([1.25, 1])
        counts = current["beneficiaire_norm"].value_counts().reindex(["Non", "Oui"], fill_value=0)
        with left:
            fig, ax = plt.subplots(figsize=(7, 4))
            bars = ax.bar(["Non-bénéficiaires", "Bénéficiaires"], counts.values,
                          color=["#B9C9BF", "#26734D"], width=.58)
            for bar, value in zip(bars, counts.values):
                pct = value / n_scope * 100
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(1,n_scope*.01),
                        f"{value:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=10)
            ax.set_ylabel("Nombre d'exploitations")
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_ylim(0, max(counts.values)*1.2 if max(counts.values) else 1)
            fig.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)
        with right:
            st.metric("Taux observé de bénéficiaires", f"{rate_benef:.1f}%")
            st.metric("Taux observé de non-bénéficiaires", f"{100-rate_benef:.1f}%")
            st.caption("Ces taux décrivent les statuts présents dans les données, pas la couverture des besoins en subventions.")
    else:
        st.info("Aucune observation ne correspond aux filtres sélectionnés.")
    divider()

    # ---------------- Comparaison nationale par région ----------------
    section_title("Analyse régionale", "Comparaison des régions du Sénégal selon le statut observé.", "🗺️")
    if n_scope:
        reg = current.assign(_benef=(current["beneficiaire_norm"] == "Oui").astype(int)).groupby("regions", as_index=False).agg(
            effectif=("_benef", "size"), beneficiaires=("_benef", "sum"),
            taux=("_benef", "mean"), score_moyen=("score_ciblage", "mean"),
            prioritaires=("prioritaire", "sum")
        )
        reg["taux_pct"] = reg["taux"] * 100
        reg = reg.sort_values("taux_pct", ascending=True)
        rc, rt = st.columns([1.3, 1])
        with rc:
            fig, ax = plt.subplots(figsize=(8, max(4, .38*len(reg))))
            bars = ax.barh(reg["regions"], reg["taux_pct"], color="#26734D")
            for bar, value in zip(bars, reg["taux_pct"]):
                ax.text(value+.7, bar.get_y()+bar.get_height()/2, f"{value:.1f}%", va="center", fontsize=9)
            ax.axvline(rate_benef, color="#D6A642", linestyle="--", linewidth=1.8,
                       label=f"Moyenne du périmètre : {rate_benef:.1f}%")
            ax.set_xlabel("Bénéficiaires observés (%)")
            ax.set_xlim(0, min(110, max(10, reg["taux_pct"].max()*1.18)))
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.grid(axis="x", alpha=.15); ax.legend(frameon=False)
            fig.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)
        with rt:
            st.markdown("**Détail par région**")
            show_reg = reg.sort_values("taux_pct", ascending=False).copy()
            show_reg["Taux bénéficiaires"] = show_reg["taux_pct"].map(lambda x: f"{x:.1f}%")
            show_reg["Score moyen"] = show_reg["score_moyen"].map(lambda x: f"{x:.3f}")
            show_reg = show_reg.rename(columns={"regions":"Région", "effectif":"Effectif", "beneficiaires":"Bénéficiaires", "prioritaires":"Au-dessus du seuil"})
            st.dataframe(show_reg[["Région", "Effectif", "Bénéficiaires", "Taux bénéficiaires", "Au-dessus du seuil", "Score moyen"]], use_container_width=True, hide_index=True)
    else:
        st.info("Aucune donnée régionale à afficher avec ces filtres.")
    divider()

    # ---------------- Distribution des scores ----------------
    section_title("Distribution des scores de ciblage", "Positionnement des scores par rapport aux trois seuils utilisés.", "📈")
    if n_scope:
        hc, hs = st.columns([1.5, 1])
        with hc:
            fig, ax = plt.subplots(figsize=(8, 4.2))
            ax.hist(current["score_ciblage"], bins=np.linspace(0, 1, 26), color="#26734D", edgecolor="white")
            ax.axvline(SEUIL_MODELE, color="#718078", linestyle=":", label=f"Standard : {SEUIL_MODELE:.2f}")
            ax.axvline(SEUIL_OP, color="#B94A48", linestyle="--", label=f"Opérationnel : {SEUIL_OP:.2f}")
            ax.axvline(SEUIL_PRIO, color="#D6A642", linestyle="-.", label=f"Priorité : {SEUIL_PRIO:.3f}")
            ax.set_xlim(0, 1); ax.set_xlabel("Score de ciblage"); ax.set_ylabel("Effectif")
            ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close(fig)
        with hs:
            st.markdown("**Statistiques descriptives**")
            desc = current["score_ciblage"].describe()
            for label, value in [("Moyenne", desc["mean"]), ("Médiane", desc["50%"]), ("Écart-type", desc["std"]), ("Minimum", desc["min"]), ("Maximum", desc["max"])]:
                st.markdown(f"<div style='display:flex;justify-content:space-between;padding:9px 0;border-bottom:1px solid #E1E9E2;'><span style='color:#718078;font-weight:600'>{label}</span><strong style='color:#174B35'>{value:.3f}</strong></div>", unsafe_allow_html=True)
    else:
        st.info("Aucun score à représenter pour les filtres actuels.")
    divider()

    # ---------------- Export ----------------
    section_title("Exporter la sélection", "Télécharger les observations correspondant aux filtres appliqués.", "⬇️")
    if n_scope:
        export_cols = [c for c in ["key", "regions", "departements", "beneficiaire_norm", "score_ciblage", "rang_ciblage", "prioritaire"] if c in current.columns]
        export_df = current[export_cols].rename(columns={"key":"Identifiant", "regions":"Région", "departements":"Département", "beneficiaire_norm":"Statut observé", "score_ciblage":"Score de ciblage", "rang_ciblage":"Rang de ciblage", "prioritaire":"Au-dessus du seuil de priorité"})
        st.download_button("Télécharger la sélection (CSV)", export_df.to_csv(index=False).encode("utf-8-sig"), file_name="selection_dashboard_papa_2022.csv", mime="text/csv")
    else:
        st.caption("Aucune observation à exporter avec les filtres actuels.")

    with st.expander("Comprendre les seuils et les indicateurs"):
        st.markdown(
            f"- **Seuil standard :** {SEUIL_MODELE:.2f}.\n"
            f"- **Seuil opérationnel :** {SEUIL_OP:.2f}, utilisé pour les métriques affichées sur le jeu de test.\n"
            f"- **Seuil de priorité :** {SEUIL_PRIO:.3f}. Les observations dont le score atteint ce seuil sont marquées prioritaires.\n"
            "- **Rappel :** proportion des bénéficiaires observés correctement identifiés.\n"
            "- **Précision :** proportion des prédictions positives correspondant à des bénéficiaires observés."
        )

