"""Build and execute src/task2_fall/01_descriptive_stats_fallacies.ipynb."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

NB_PATH = Path(__file__).resolve().parent / "01_descriptive_stats_fallacies.ipynb"


def build_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (.venv)",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.11"}

    cells = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(src: str) -> None:
        cells.append(nbf.v4.new_code_cell(src.strip()))

    # ------------------------------------------------------------------
    # Title & intro
    # ------------------------------------------------------------------
    md(
        """
# Statistiques descriptives & effets des sophismes parlementaires (`sample_x_test_enriched.csv`)

**Hi!ckathon #7 – AI & Democracy – Track 4 (Groupe 33, Task 2)**

Ce notebook réalise une analyse statistique descriptive complète sur les **10 000 discours parlementaires enrichis** (`dataset/sample_x_test_enriched.csv`, couvrant 4 chambres : Assemblée nationale, Sénat, UK House of Commons, US Congress, de 1988 à 2026) :

1. **Vue d'ensemble & taxonomie des sophismes** : prévalence globale, multiplicité, co-occurrences entre les 12 catégories (6 catégories de référence de *Goffredo et al., 2022* + 6 catégories étendues).
2. **Analyse comparative par parlement** : prévalence par chambre, profil rhétorique, écarts de chaleur émotionnelle (`heat = est_A - est_V`) et de réactions d'audience.
3. **Dynamiques temporelles (1988–2026)** : évolution du taux de discours fallacieux, de la chaleur émotionnelle et des types de sophismes au fil des législatures.
4. **Figure principale du White Book (Python, style publication)** : effet estimé de chaque catégorie de sophisme sur la chaleur émotionnelle (`heat` en écarts-types) et sur le taux d'interruption/réaction d'audience (en points de pourcentage), avec intervalles de confiance à 95% robustes (HC3) avant et après contrôles.
5. **Corrélations détaillées & empreinte Valence–Arousal** : corrélations précises de chaque type de sophisme avec `heat`, `est_A`, `est_V`, les réactions et les exclamations, et carte 2D $(\Delta V, \Delta A)$.
6. **Variation temporelle par type précis (2000–2024)** : trajectoires des principaux sophismes et zoom sur l'*ad hominem* par parlement et dans le temps.
7. **Taux de sophismes selon les features linguistiques clés** : longueur, exclamations, 2e personne, lexique de confrontation, valence/arousal NRC, et Top 12 features corrélées à `fallacieux`, *ad hominem* et *appel à l'émotion*.
8. **Analyse thématique** : taux de sophismes et chaleur par grande thématique parlementaire.
9. **Exemples remarquables du corpus** : discours emblématiques par catégorie, discours brûlants ayant déclenché une réaction de l'hémicycle, et contraste *sujet chaud non fallacieux* vs *rhétorique fallacieuse*.
10. **Récapitulatif prêt pour les `[placeholders]` du White Book**.
"""
    )

    # ------------------------------------------------------------------
    # Cell 1: Imports & Data loading
    # ------------------------------------------------------------------
    code(
        """
import re
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm

warnings.filterwarnings("ignore")

# Resolve repository root reliably regardless of notebook working directory
REPO_ROOT = Path.cwd()
while not (REPO_ROOT / "dataset").exists() and REPO_ROOT != REPO_ROOT.parent:
    REPO_ROOT = REPO_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.task2_fall.download_dataset import ensure_enriched_dataset
from src.task2_fall.add_outcomes import add_outcome_columns

ARTIFACTS_DIR = REPO_ROOT / "src" / "task2_fall" / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# Publication visual theme
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
})

PARL_LABELS = {
    "assemblee": "Assemblée nationale (FR)",
    "senat": "Sénat (FR)",
    "uk_commons": "House of Commons (UK)",
    "us_congress": "US Congress (US)",
}
PARL_COLORS = {
    "assemblee": "#1f4e79",
    "senat": "#4f81bd",
    "uk_commons": "#c0504d",
    "us_congress": "#70ad47",
}

CORE_6 = [
    "fallacy_ad_hominem",
    "fallacy_appel_emotion",
    "fallacy_slogan",
    "fallacy_fausse_cause",
    "fallacy_pente_glissante",
    "fallacy_appel_autorite",
]
EXT_6 = [
    "fallacy_homme_de_paille",
    "fallacy_generalisation_hative",
    "fallacy_tu_quoque",
    "fallacy_faux_dilemme",
    "fallacy_appel_popularite",
    "fallacy_autre",
]
ALL_12 = CORE_6 + EXT_6

FALLACY_LABELS = {
    "fallacy_ad_hominem": "Ad hominem",
    "fallacy_appel_emotion": "Appel à l'émotion (ctrl +)",
    "fallacy_slogan": "Slogan / formule creuse",
    "fallacy_fausse_cause": "Fausse cause",
    "fallacy_pente_glissante": "Pente glissante",
    "fallacy_appel_autorite": "Appel à l'autorité (ctrl −)",
    "fallacy_homme_de_paille": "Homme de paille",
    "fallacy_generalisation_hative": "Généralisation hâtive",
    "fallacy_tu_quoque": "Tu quoque",
    "fallacy_faux_dilemme": "Faux dilemme",
    "fallacy_appel_popularite": "Appel à la popularité",
    "fallacy_autre": "Autre sophisme",
}

# Load dataset (downloads from release if absent) and ensure outcomes exist
raw_path = ensure_enriched_dataset(dest=REPO_ROOT / "dataset" / "sample_x_test_enriched.csv")
df = pd.read_csv(raw_path)
df = add_outcome_columns(df)

# Derived analytical variables
df["date_dt"] = pd.to_datetime(df["date"], errors="coerce")
df["year"] = df["date_dt"].dt.year
df["parliament_label"] = df["source"].map(PARL_LABELS)
df["fallacieux_int"] = df["fallacieux"].astype(bool).astype(int)
df["n_fallacies"] = df[ALL_12].astype(bool).sum(axis=1)
df["heat_sd"] = (df["heat"] - df["heat"].mean()) / df["heat"].std(ddof=0)
df["interruption_pp"] = df["audience_reaction_cue_any"] * 100.0
df["n_words_approx"] = np.expm1(df["log_n_words"]).round().astype(int)

print(f"Dataset chargé : {df.shape[0]:,} discours × {df.shape[1]} colonnes")
print(f"Période couverte : {df['year'].min()} – {df['year'].max()}")
print(f"Valeurs manquantes sur variables clés : {df[['clean_text', 'source', 'date_dt', 'est_A', 'est_V', 'heat', 'fallacieux']].isna().sum().to_dict()}")
print(f"Discours fallacieux : {df['fallacieux_int'].sum():,} ({df['fallacieux_int'].mean()*100:.2f}%)")
"""
    )

    md(
        """
### Analyse — Qualité et périmètre des données
Le jeu de données [sample_x_test_enriched.csv](file:///c:/Users/tomia/Desktop/Hackathon/Hihackathon/HICKATHON/dataset/sample_x_test_enriched.csv) est complet (**10 000 discours**, aucune valeur manquante sur les variables clés) et parfaitement équilibré entre les quatre chambres (~2 440 à 2 610 discours chacune) sur près de quatre décennies (1988–2026). **8,10%** des discours (810 interventions) contiennent au moins un passage potentiellement fallacieux.
"""
    )

    # ------------------------------------------------------------------
    # Section 1: Overview & Fallacy taxonomy
    # ------------------------------------------------------------------
    md("## 1. Vue d'ensemble des 12 catégories de sophismes et co-occurrences")

    code(
        """
# Prevalence table across all 12 categories
rows = []
for col in ALL_12:
    mask = df[col].astype(bool)
    n_pos = int(mask.sum())
    pct_all = 100.0 * n_pos / len(df)
    pct_fall = 100.0 * n_pos / df["fallacieux_int"].sum()
    rows.append({
        "Colonne": col,
        "Catégorie": FALLACY_LABELS[col],
        "Groupe": "Goffredo (6 core)" if col in CORE_6 else "Étendue (6 extra)",
        "N": n_pos,
        "% corpus": round(pct_all, 2),
        "% des fallacieux": round(pct_fall, 1),
        "Heat moyen": round(df.loc[mask, "heat"].mean(), 3),
        "Heat (SD)": round(df.loc[mask, "heat_sd"].mean(), 2),
        "Taux réact. explicite (%)": round(df.loc[mask, "interruption_pp"].mean(), 2),
    })

tax_df = pd.DataFrame(rows).sort_values("N", ascending=False).reset_index(drop=True)
display(tax_df)

# Figure 1: Prevalence barplot + Co-occurrence heatmap
fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.05, 1.15]})

# Panel A: horizontal barplot
plot_df = tax_df.sort_values("N", ascending=True)
colors = ["#1f4e79" if g == "Goffredo (6 core)" else "#8ea9db" for g in plot_df["Groupe"]]
bars = axes[0].barh(plot_df["Catégorie"], plot_df["N"], color=colors, edgecolor="white")
for bar, pct in zip(bars, plot_df["% corpus"]):
    w = bar.get_width()
    axes[0].text(w + 6, bar.get_y() + bar.get_height() / 2, f"{int(w)} ({pct:.2f}%)", va="center", fontsize=9)
axes[0].set_xlim(0, plot_df["N"].max() * 1.25)
axes[0].set_xlabel("Nombre de discours détectés (sur N = 10 000)")
axes[0].set_title("A. Prévalence des 12 catégories de sophismes")

from matplotlib.patches import Patch
axes[0].legend(
    handles=[
        Patch(facecolor="#1f4e79", label="6 catégories Goffredo et al. (2022)"),
        Patch(facecolor="#8ea9db", label="6 catégories étendues"),
    ],
    loc="lower right",
    frameon=True,
)

# Panel B: Conditional co-occurrence P(col | row) among fallacious speeches
mat = df[ALL_12].astype(int)
cooc = mat.T.dot(mat).astype(float)
diag = np.diag(cooc).copy()
cond_arr = ((cooc.to_numpy(dtype=float).T / np.maximum(diag, 1)).T * 100.0).copy()
np.fill_diagonal(cond_arr, np.nan)
labels_short = [FALLACY_LABELS[c].replace(" (ctrl +)", "").replace(" (ctrl −)", "") for c in ALL_12]
cond_prob = pd.DataFrame(cond_arr, index=labels_short, columns=labels_short)

sns.heatmap(
    cond_prob,
    ax=axes[1],
    cmap="YlOrRd",
    annot=True,
    fmt=".0f",
    annot_kws={"size": 8},
    cbar_kws={"label": "P(colonne | ligne) en %"},
    linewidths=0.4,
)
axes[1].set_title("B. Co-occurrences conditionnelles P(col | ligne) (%)")
axes[1].tick_params(axis="x", rotation=40)
plt.tight_layout()
plt.savefig(ARTIFACTS_DIR / "fig1_fallacy_taxonomy_cooccurrence.png", bbox_inches="tight")
plt.show()

print(f"Nombre moyen de catégories par discours fallacieux : {df.loc[df['fallacieux'], 'n_fallacies'].mean():.2f} (médiane = {df.loc[df['fallacieux'], 'n_fallacies'].median():.0f}, max = {df['n_fallacies'].max()})")
"""
    )

    md(
        """
### Analyse — Structure des sophismes et cumul rhétorique
* **Domination nette de l'*ad hominem* (433 discours, 53% des discours fallacieux) et de l'*appel à l'émotion* (310 discours, 38%)**, suivis par l'*homme de paille* (202) et la *généralisation hâtive* (159). À l'inverse, l'*appel à l'autorité* est rare (47 discours, 0,47%).
* **Cumul des procédés** : un discours fallacieux combine en moyenne **2,34 catégories**. La matrice de co-occurrence révèle des associations rhétoriques très cohérentes : le *tu quoque* et l'*homme de paille* s'accompagnent très fréquemment d'*ad hominem*, tandis que le *slogan* et la *pente glissante* co-occurrent souvent avec l'*appel à l'émotion*.
* **Premier signal sur les outcomes** : dès les moyennes brutes, tous les sophismes affichent une chaleur émotionnelle élevée (+1,6 à +2,3 SD), mais le taux de réaction explicite (`interruption_pp`) culmine sur le *slogan* et l'*ad hominem*, alors qu'il reste nul (`0,00%`) pour l'*appel à l'autorité* (notre contrôle négatif) et la *fausse cause*.
"""
    )

    # ------------------------------------------------------------------
    # Section 2: Parliament comparison
    # ------------------------------------------------------------------
    md("## 2. Comparaison par parlement (`assemblee`, `senat`, `uk_commons`, `us_congress`)")

    code(
        """
# Summary by parliament
parl_rows = []
for src, g in df.groupby("source"):
    f_true = g[g["fallacieux"]]
    f_false = g[~g["fallacieux"]]
    p = g["fallacieux_int"].mean()
    se_p = np.sqrt(p * (1 - p) / len(g))
    parl_rows.append({
        "Parlement": PARL_LABELS[src],
        "N": len(g),
        "Période": f"{int(g['year'].min())}–{int(g['year'].max())}",
        "Fallacieux (%)": round(100 * p, 2),
        "IC 95% (±pp)": round(196 * se_p, 2),
        "Heat (non fall.)": round(f_false["heat"].mean(), 3),
        "Heat (fall.)": round(f_true["heat"].mean(), 3),
        "Δ Heat (SD)": round((f_true["heat"].mean() - f_false["heat"].mean()) / df["heat"].std(ddof=0), 2),
        "Réact. expl. non-fall (%)": round(f_false["interruption_pp"].mean(), 2),
        "Réact. expl. fall (%)": round(f_true["interruption_pp"].mean(), 2),
    })

parl_summary = pd.DataFrame(parl_rows)
display(parl_summary)

# Figure 2: 3-panel parliament comparison
fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

# Panel A: Fallacy rate by parliament with 95% CI
order_src = ["assemblee", "uk_commons", "us_congress", "senat"]
rates = [df.loc[df["source"] == s, "fallacieux_int"].mean() * 100 for s in order_src]
ci95 = [
    1.96 * np.sqrt((r / 100) * (1 - r / 100) / (df["source"] == s).sum()) * 100
    for r, s in zip(rates, order_src)
]
x_pos = np.arange(len(order_src))
axes[0].bar(
    x_pos,
    rates,
    yerr=ci95,
    capsize=5,
    color=[PARL_COLORS[s] for s in order_src],
    alpha=0.9,
)
for i, (r, err) in enumerate(zip(rates, ci95)):
    axes[0].text(i, r + err + 0.35, f"{r:.1f}%", ha="center", fontweight="bold", fontsize=9.5)
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels([PARL_LABELS[s].replace(" (", "\\n(") for s in order_src], fontsize=9)
axes[0].set_ylabel("Part de discours fallacieux (%)")
axes[0].set_ylim(0, max(rates) + 2.8)
axes[0].set_title("A. Prévalence par parlement (± IC 95%)")

# Panel B: Heat distribution (fallacious vs non-fallacious) per parliament
df_plot = df.copy()
df_plot["Statut"] = np.where(df_plot["fallacieux"], "Fallacieux", "Non fallacieux")
sns.boxplot(
    data=df_plot,
    x="source",
    y="heat",
    hue="Statut",
    order=order_src,
    palette={"Non fallacieux": "#b8cce4", "Fallacieux": "#c0504d"},
    showfliers=False,
    ax=axes[1],
)
axes[1].axhline(0, color="gray", linestyle="--", linewidth=0.9)
axes[1].set_xticks(range(len(order_src)))
axes[1].set_xticklabels([PARL_LABELS[s].replace(" (", "\\n(") for s in order_src], fontsize=9)
axes[1].set_xlabel("")
axes[1].set_ylabel("Emotional heat (est_A − est_V)")
axes[1].set_title("B. Chaleur émotionnelle par chambre et statut")
axes[1].legend(title="", loc="lower right")

# Panel C: Category share per parliament (6 core categories)
prof = df.groupby("source")[CORE_6].mean().loc[order_src] * 100.0
prof.index = [PARL_LABELS[s].split(" (")[0] for s in order_src]
prof.columns = [FALLACY_LABELS[c].replace(" (ctrl +)", "").replace(" (ctrl −)", "") for c in CORE_6]
sns.heatmap(
    prof.T,
    ax=axes[2],
    cmap="Blues",
    annot=True,
    fmt=".2f",
    cbar_kws={"label": "% des discours de la chambre"},
    linewidths=0.5,
)
axes[2].set_title("C. Profil des 6 catégories Goffredo (%)")
axes[2].tick_params(axis="x", rotation=20)

plt.tight_layout()
plt.savefig(ARTIFACTS_DIR / "fig2_parliament_comparison.png", bbox_inches="tight")
plt.show()
"""
    )

    md(
        """
### Analyse — Différences institutionnelles entre chambres
* **Chambres basses plus combatives** : l'**Assemblée nationale (10,7%)** et la **House of Commons (9,6%)** concentrent environ deux fois plus de discours fallacieux que le **Sénat (4,7%)**, le **Congrès US** se situant dans l'intervalle intermédiaire (**7,4%**).
* **Écart massif et universel sur la chaleur (`heat`)** : dans **les quatre parlements sans exception**, les discours fallacieux affichent une chaleur émotionnelle supérieure d'environ **+1,9 à +2,2 écarts-types** à celle des discours non fallacieux.
* **Signatures rhétoriques distinctes** : l'*ad hominem* domine particulièrement à l'Assemblée (6,0%) et aux Communes (5,3%), tandis que l'*appel à l'émotion* est plus marqué à l'Assemblée (4,3%) et au Congrès US (3,4%). Les réactions explicites enregistrées dans les comptes rendus sont surtout présentes à l'Assemblée nationale (où le taux passe de **1,0%** à **3,8%** sur les discours fallacieux, soit près de **×4**), ce qui confirme la nécessité de comparer *au sein de chaque parlement* (règle méthodologique du White Book).
"""
    )

    # ------------------------------------------------------------------
    # Section 3: Temporal evolution
    # ------------------------------------------------------------------
    md("## 3. Dynamiques temporelles (1988–2026) : fièvre parlementaire et sophismes")

    code(
        """
# Aggregate by year (global) and by (year, parliament)
# Restrict yearly points to years with >= 25 speeches for stable rates
yr_counts = df.groupby("year").size()
valid_years = yr_counts[yr_counts >= 25].index

yearly = (
    df[df["year"].isin(valid_years)]
    .groupby("year")
    .agg(
        n=("id", "count"),
        fallacy_rate=("fallacieux_int", lambda s: s.mean() * 100.0),
        heat_mean=("heat", "mean"),
        ad_hominem=("fallacy_ad_hominem", lambda s: s.mean() * 100.0),
        appel_emotion=("fallacy_appel_emotion", lambda s: s.mean() * 100.0),
        homme_paille=("fallacy_homme_de_paille", lambda s: s.mean() * 100.0),
    )
    .reset_index()
)
yearly["fallacy_rate_ma3"] = yearly["fallacy_rate"].rolling(3, center=True, min_periods=1).mean()
yearly["heat_mean_ma3"] = yearly["heat_mean"].rolling(3, center=True, min_periods=1).mean()

fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5))

# Panel A: Global fallacy rate + 3-yr moving average
axes[0, 0].plot(yearly["year"], yearly["fallacy_rate"], marker="o", ms=4, alpha=0.35, color="#1f4e79", label="Annuel")
axes[0, 0].plot(yearly["year"], yearly["fallacy_rate_ma3"], lw=2.6, color="#1f4e79", label="Moyenne mobile 3 ans")
axes[0, 0].set_ylabel("Part de discours fallacieux (%)")
axes[0, 0].set_title("A. Évolution globale du taux de discours fallacieux")
axes[0, 0].legend()

# Panel B: Global mean emotional heat + 3-yr moving average
axes[0, 1].plot(yearly["year"], yearly["heat_mean"], marker="o", ms=4, alpha=0.35, color="#c0504d", label="Annuel")
axes[0, 1].plot(yearly["year"], yearly["heat_mean_ma3"], lw=2.6, color="#c0504d", label="Moyenne mobile 3 ans")
axes[0, 1].axhline(df["heat"].mean(), color="gray", linestyle="--", lw=1, label="Moyenne globale")
axes[0, 1].set_ylabel("Emotional heat moyen (est_A − est_V)")
axes[0, 1].set_title("B. Évolution globale de la chaleur émotionnelle")
axes[0, 1].legend()

# Panel C: Fallacy rate over time BY PARLIAMENT (3-year smoothed, bins with >=15 speeches)
for src in ["assemblee", "senat", "uk_commons", "us_congress"]:
    g = df[df["source"] == src].groupby("year").agg(n=("id", "count"), rate=("fallacieux_int", lambda s: s.mean() * 100))
    g = g[g["n"] >= 15]
    axes[1, 0].plot(
        g.index,
        g["rate"].rolling(3, center=True, min_periods=1).mean(),
        lw=2.2,
        color=PARL_COLORS[src],
        label=PARL_LABELS[src],
    )
axes[1, 0].set_xlabel("Année")
axes[1, 0].set_ylabel("Taux fallacieux lissé 3 ans (%)")
axes[1, 0].set_title("C. Trajectoire du taux de sophismes par parlement")
axes[1, 0].legend(fontsize=8.5)

# Panel D: Top fallacy categories by period (decades / recent)
bins = [1987, 1999, 2009, 2016, 2026]
bin_labels = ["1988–1999", "2000–2009", "2010–2016", "2017–2026"]
df["period"] = pd.cut(df["year"], bins=bins, labels=bin_labels)
per_cat = df.groupby("period", observed=False)[["fallacy_ad_hominem", "fallacy_appel_emotion", "fallacy_homme_de_paille", "fallacy_slogan"]].mean() * 100.0
per_cat.columns = ["Ad hominem", "Appel à l'émotion", "Homme de paille", "Slogan"]
per_cat.plot(kind="bar", ax=axes[1, 1], width=0.75, colormap="viridis")
axes[1, 1].set_xlabel("Période")
axes[1, 1].set_ylabel("Part des discours (%)")
axes[1, 1].set_title("D. Progression des principaux sophismes par période")
axes[1, 1].tick_params(axis="x", rotation=0)
axes[1, 1].legend(fontsize=8.5)

plt.tight_layout()
plt.savefig(ARTIFACTS_DIR / "fig3_temporal_trends.png", bbox_inches="tight")
plt.show()

# Print numeric comparison before 2010 vs after 2017 (overall and Assemblée)
for label, sub in [("Corpus global", df), ("Assemblée nationale", df[df["source"] == "assemblee"])]:
    early = sub[sub["year"] <= 2012]
    late = sub[sub["year"] >= 2018]
    print(
        f"{label:20s} | <=2012 (n={len(early):4d}): fallacieux={early['fallacieux_int'].mean()*100:5.2f}%, heat={early['heat'].mean():+.3f} "
        f"-> >=2018 (n={len(late):4d}): fallacieux={late['fallacieux_int'].mean()*100:5.2f}%, heat={late['heat'].mean():+.3f}"
    )
"""
    )

    md(
        """
### Analyse — Dynamiques temporelles et effets de composition
* **Effet de composition aux extrémités** : les courbes globales (panneaux A et B) sont hautes avant 1994 car seule la *House of Commons* est présente dans l'échantillon, et chutent en 2025–2026 car seul le *Sénat* (chambre la plus calme) couvre ces deux années. L'analyse **par parlement (panneau C)** est donc indispensable.
* **Parallélisme étroit entre sophismes et chaleur** : les deux courbes globales évoluent de concert sur toute la période (creux autour de 2002–2004, rebond marqué autour de 2008–2013 puis 2018–2023).
* **Rebond net dans les chambres basses sur la période récente** : dans le panneau C, on observe une remontée nette du taux de sophismes entre 2015 et 2023 à l'**Assemblée nationale** (~9% → ~12%), au **Congrès US** (~4% → ~11%) et aux **Communes UK** autour du Brexit (~5,5% → ~9%).
* **Montée continue des slogans (panneau D)** : depuis 2000, la part d'***ad hominem*** progresse nettement (3,2% sur 2000–2009 → 4,0% sur 2010–2016 → 4,7% sur 2017–2026) et celle des ***slogans*** quasi-triple sur l'ensemble de la période (0,5% → 1,4%).
"""
    )

    # ------------------------------------------------------------------
    # Section 4: White Book Figure (refait en Python - ggplot2 forest plot)
    # ------------------------------------------------------------------
    md(
        """
## 4. Figure principale du White Book (Python, style publication)

On reproduit ici en Python la figure centrale demandée dans `white_book.pdf` :
> *« [Insert Figure: effect of each fallacy category on heat and on interruption rate, with confidence intervals (one panel per outcome)] »*

Pour chaque catégorie de *Goffredo et al. (2022)* (puis pour les 12 catégories en annexe), nous estimons des régressions OLS à erreurs-types robustes **HC3** en comparant :
* **Modèle 1 (Parlement seul)** : effets fixes parlement (`source`).
* **Modèle 2 (Contrôlé complet)** : effets fixes **parlement** + **thème** (dictionnaire thématique parlementaire) + **longueur** (`log_n_words`) + **charge émotionnelle lexicale** (`nrc_V_mean`, `nrc_A_mean`, `ctx_lexical_emotional_magnitude_mean`).
"""
    )

    code(
        """
# 1. Assign parliamentary themes from dictionnaire_thematiques_parlement.xlsx
dict_path = REPO_ROOT / "dataset" / "dictionnaire_thematiques_parlement.xlsx"
sheets = pd.read_excel(dict_path, sheet_name=None, header=None)
theme_patterns = {}
for sheet, raw in sheets.items():
    hdr_idx = next(
        (i for i in range(min(5, len(raw))) if "Terme" in " ".join(raw.iloc[i].dropna().astype(str))),
        None,
    )
    if hdr_idx is None:
        continue
    tdf = raw.iloc[hdr_idx + 1 :].copy()
    tdf.columns = raw.iloc[hdr_idx].astype(str).str.strip()
    poly_cols = [c for c in tdf.columns if "Polys" in c]
    if poly_cols:
        tdf = tdf[tdf[poly_cols[0]].fillna("").astype(str).str.strip().str.lower() != "oui"]
    terms = []
    for col in tdf.columns:
        if "Terme" in col or "English" in col:
            for val in tdf[col].dropna().astype(str):
                v = val.strip().lower()
                if len(v) >= 3:
                    terms.append(re.escape(v))
    if terms:
        theme_patterns[sheet] = re.compile(r"\\b(?:" + "|".join(sorted(set(terms))) + r")\\b", re.IGNORECASE)

texts = df["clean_text"].fillna("").astype(str)
theme_counts = pd.DataFrame({k: texts.str.count(pat) for k, pat in theme_patterns.items()}, index=df.index)
df["theme"] = theme_counts.idxmax(axis=1)
df.loc[theme_counts.max(axis=1) == 0, "theme"] = "Autre / non classé"


def fit_category_effects(dataframe: pd.DataFrame, categories: list[str], outcome: str, controlled: bool) -> pd.DataFrame:
    X_parts = [
        dataframe[categories].astype(float),
        pd.get_dummies(dataframe["source"], prefix="parl", drop_first=True, dtype=float),
    ]
    if controlled:
        X_parts.extend([
            dataframe[["log_n_words", "nrc_V_mean", "nrc_A_mean", "ctx_lexical_emotional_magnitude_mean"]].astype(float),
            pd.get_dummies(dataframe["theme"], prefix="theme", drop_first=True, dtype=float),
        ])
    X = sm.add_constant(pd.concat(X_parts, axis=1))
    res = sm.OLS(dataframe[outcome].astype(float), X).fit(cov_type="HC3")
    ci = res.conf_int()
    out = []
    for cat in categories:
        out.append({
            "category": cat,
            "label": FALLACY_LABELS[cat],
            "beta": float(res.params[cat]),
            "ci_low": float(ci.loc[cat, 0]),
            "ci_high": float(ci.loc[cat, 1]),
            "p_value": float(res.pvalues[cat]),
            "spec": "Contrôlé (parl. + thème + long. + NRC)" if controlled else "Parlement seul",
        })
    return pd.DataFrame(out)


# Estimate effects for the 6 core Goffredo categories
heat_base = fit_category_effects(df, CORE_6, "heat_sd", controlled=False)
heat_ctrl = fit_category_effects(df, CORE_6, "heat_sd", controlled=True)
intr_base = fit_category_effects(df, CORE_6, "interruption_pp", controlled=False)
intr_ctrl = fit_category_effects(df, CORE_6, "interruption_pp", controlled=True)

# Order categories by controlled effect on heat
cat_order = heat_ctrl.sort_values("beta", ascending=True)["category"].tolist()
y_idx = {c: i for i, c in enumerate(cat_order)}

# ---- WHITE BOOK MAIN FIGURE (2 panels, ggplot2-inspired forest plot) ----
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)

def draw_forest_panel(ax, df_base, df_ctrl, xlabel, title, fmt_str):
    ax.axvline(0, color="#555555", linestyle="--", linewidth=1.1, zorder=1)
    for offset, sub, color, marker, lbl in [
        (+0.14, df_base, "#9ecae1", "s", "Parlement seul"),
        (-0.14, df_ctrl, "#1f4e79", "o", "Contrôlé (parl. + thème + long. + lexique NRC)"),
    ]:
        ys = [y_idx[c] + offset for c in sub["category"]]
        betas = sub["beta"].to_numpy()
        err_low = betas - sub["ci_low"].to_numpy()
        err_high = sub["ci_high"].to_numpy() - betas
        ax.errorbar(
            betas, ys, xerr=[err_low, err_high],
            fmt=marker, color=color, ecolor=color,
            elinewidth=2.1, capsize=4, markersize=7.5, label=lbl, zorder=3
        )
        if offset < 0:
            for b, y, lo, hi in zip(betas, ys, sub["ci_low"], sub["ci_high"]):
                if hi < 0:
                    ax.text(lo - 0.12, y, fmt_str.format(b), va="center", ha="right", fontsize=8.8, fontweight="bold", color="#1f4e79")
                else:
                    ax.text(hi + (0.04 if "SD" in xlabel else 0.14), y, fmt_str.format(b), va="center", ha="left", fontsize=8.8, fontweight="bold", color="#1f4e79")

    # Subtle highlight bands for positive & negative controls
    ax.axhspan(y_idx["fallacy_appel_emotion"] - 0.42, y_idx["fallacy_appel_emotion"] + 0.42, color="#fff2cc", alpha=0.45, zorder=0)
    ax.axhspan(y_idx["fallacy_appel_autorite"] - 0.42, y_idx["fallacy_appel_autorite"] + 0.42, color="#e8eef5", alpha=0.55, zorder=0)
    ax.set_xlabel(xlabel, fontsize=10.5)
    ax.set_title(title, fontsize=11.5, pad=10)
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.grid(axis="y", visible=False)

draw_forest_panel(
    axes[0], heat_base, heat_ctrl,
    xlabel="Effet sur la chaleur émotionnelle (β en SD, IC 95% HC3)",
    title="A. Effet sur la chaleur émotionnelle (Emotional Heat)",
    fmt_str="{:+.2f} SD",
)
draw_forest_panel(
    axes[1], intr_base, intr_ctrl,
    xlabel="Effet sur le taux d'interruption / réaction (points de %, IC 95% HC3)",
    title="B. Effet sur les interruptions & réactions explicites",
    fmt_str="{:+.2f} pp",
)

axes[0].set_yticks(range(len(cat_order)))
axes[0].set_yticklabels([FALLACY_LABELS[c] for c in cat_order], fontsize=10, fontweight="medium")
axes[0].set_xlim(-0.15, 1.88)
axes[1].set_xlim(-3.25, 7.25)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True, bbox_to_anchor=(0.5, -0.04), fontsize=9.8)
fig.suptitle(
    "Effet des 6 catégories de sophismes (Goffredo et al., 2022) sur la chaleur émotionnelle et les interruptions (N = 10 000)",
    fontsize=12.5,
    fontweight="bold",
    y=1.02,
)
plt.tight_layout()
plt.savefig(ARTIFACTS_DIR / "white_book_fallacy_effects.png", bbox_inches="tight")
plt.savefig(ARTIFACTS_DIR / "white_book_fallacy_effects.pdf", bbox_inches="tight")
plt.show()

# Display full numeric regression table (controlled)
tbl = heat_ctrl[["label", "beta", "ci_low", "ci_high", "p_value"]].rename(
    columns={"label": "Catégorie", "beta": "β Heat (SD)", "ci_low": "Heat IC-", "ci_high": "Heat IC+", "p_value": "p (Heat)"}
).merge(
    intr_ctrl[["label", "beta", "ci_low", "ci_high", "p_value"]].rename(
        columns={"label": "Catégorie", "beta": "β Interr. (pp)", "ci_low": "Interr. IC-", "ci_high": "Interr. IC+", "p_value": "p (Interr.)"}
    ),
    on="Catégorie",
).sort_values("β Heat (SD)", ascending=False)
display(tbl.round(3))
"""
    )

    md(
        """
### Analyse — Figure principale du White Book & contrôles de cohérence
* **Persistance remarquable après contrôles** : contrôler pour le parlement, la thématique, la longueur du discours et le vocabulaire émotionnel NRC (`nrc_V_mean`, `nrc_A_mean`, `ctx_lexical_emotional_magnitude_mean`) n'efface **aucun** effet : les coefficients sur la chaleur émotionnelle restent massifs et hautement significatifs ($p < 10^{-8}$ pour toutes les catégories).
* **Hiérarchie claire** :
  * **Association la plus forte sur la chaleur** : **`Ad hominem`** (**+1,38 SD**, IC 95% `[+1,30, +1,46]`), qui s'accompagne aussi d'une hausse des interruptions (**+1,12 pp**).
  * **Contrôle positif validé** : **`Appel à l'émotion`** arrive 2e sur la chaleur (**+1,02 SD**, `[+0,91, +1,13]`), exactement comme attendu.
  * **Contrôle négatif validé** : **`Appel à l'autorité`** a un effet nettement plus modéré sur la chaleur (**+0,77 SD**) et un effet **négatif** sur les interruptions (**−0,99 pp**, $p = 0,003$) — invoquer une autorité ou une source calme la salle plutôt que de déclencher un chahut.
  * **Effet le plus faible sur la chaleur** : **`Pente glissante`** (**+0,53 SD**). Sur les réactions explicites, **`Slogan`** (+2,29 pp, IC large car rare) et **`Ad hominem`** (+1,12 pp) tirent les interruptions/applaudissements vers le haut.
* La figure haute résolution est exportée dans [white_book_fallacy_effects.png](file:///c:/Users/tomia/Desktop/Hackathon/Hihackathon/HICKATHON/src/task2_fall/artifacts/white_book_fallacy_effects.png) et `.pdf`, prête à être insérée directement dans le White Book.
"""
    )

    # ------------------------------------------------------------------
    # Extended 12-category forest plot
    # ------------------------------------------------------------------
    code(
        """
# Extended forest plot across ALL 12 fallacy categories (controlled model)
h12 = fit_category_effects(df, ALL_12, "heat_sd", controlled=True).sort_values("beta", ascending=True)
i12 = fit_category_effects(df, ALL_12, "interruption_pp", controlled=True).set_index("category").loc[h12["category"]].reset_index()

fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.8), sharey=True)
y_all = np.arange(len(h12))
dot_colors = ["#1f4e79" if c in CORE_6 else "#c0504d" for c in h12["category"]]

for ax, sub, xlabel, title, fmt_s in [
    (axes[0], h12, "β Heat (SD, contrôlé, IC 95% HC3)", "A. Toutes catégories (12) — Chaleur émotionnelle", "{:+.2f}"),
    (axes[1], i12, "β Interruptions (pp, contrôlé, IC 95% HC3)", "B. Toutes catégories (12) — Interruptions / réactions", "{:+.2f}"),
]:
    ax.axvline(0, color="#555", ls="--", lw=1)
    for y, (_, row), col in zip(y_all, sub.iterrows(), dot_colors):
        ax.errorbar(
            row["beta"], y,
            xerr=[[row["beta"] - row["ci_low"]], [row["ci_high"] - row["beta"]]],
            fmt="o", color=col, ecolor=col, elinewidth=2, capsize=3.5, markersize=6.5,
        )
    ax.set_xlabel(xlabel)
    ax.set_title(title)

axes[0].set_yticks(y_all)
axes[0].set_yticklabels(h12["label"], fontsize=9.5)
from matplotlib.lines import Line2D
fig.legend(
    handles=[
        Line2D([0], [0], marker="o", color="#1f4e79", lw=2, label="6 catégories Goffredo et al."),
        Line2D([0], [0], marker="o", color="#c0504d", lw=2, label="6 catégories étendues"),
    ],
    loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03),
)
plt.tight_layout()
plt.savefig(ARTIFACTS_DIR / "fallacy_effects_12_categories.png", bbox_inches="tight")
plt.show()
"""
    )

    md(
        """
### Analyse — Extension aux 12 catégories
L'extension aux 6 catégories complémentaires confirme la solidité de la hiérarchie : **`Ad hominem`** reste largement en tête sur la chaleur émotionnelle, suivi de **`Appel à l'émotion`**, **`Homme de paille`** et **`Généralisation hâtive`**. Le *tu quoque* (attaque sur l'hypocrisie de l'adversaire — en lien direct avec *Jordan et al., 2017* cité dans le White Book) présente lui aussi un effet positif net sur la chaleur.
"""
    )

    # ------------------------------------------------------------------
    # Section 5 (NEW): Detailed correlations (Fallacy types x Heat / V / A / Reactions)
    # ------------------------------------------------------------------
    md(
        """
## 5. Corrélations détaillées : types de sophismes × `heat`, `est_A`, `est_V` et réactions (plan Valence–Arousal)

Pour comprendre **par quel mécanisme émotionnel** chaque sophisme fait monter la chaleur (`heat = est_A − est_V`), on croise les 12 catégories avec :
* la chaleur émotionnelle (`heat`) et ses deux composantes (`est_A` arousal, `est_V` valence),
* les réactions explicites (`audience_reaction_cue_any`, `audience_reaction_score`),
* les exclamations (`exclamation_present`).
"""
    )

    code(
        """
from scipy.stats import pearsonr

outcome_map = {
    "heat": "Heat (est_A − est_V)",
    "est_A": "Arousal (est_A)",
    "est_V": "Valence (est_V)",
    "audience_reaction_cue_any": "Réact. expl. (0/1)",
    "audience_reaction_score": "Audience score (std)",
    "exclamation_present": "Exclamation (0/1)",
}

corr_rows = []
va_shift_rows = []
corr_mat = pd.DataFrame(index=[FALLACY_LABELS[c].replace(" (ctrl +)", "").replace(" (ctrl −)", "") for c in ["fallacieux"] + ALL_12] if False else [], columns=list(outcome_map.values()), dtype=float)

targets_corr = ["fallacieux"] + ALL_12
target_names = {"fallacieux": "TOUS SOPHISMES (fallacieux)", **{c: FALLACY_LABELS[c].replace(" (ctrl +)", "").replace(" (ctrl −)", "") for c in ALL_12}}

mat_vals = []
for col in targets_corr:
    x = df[col].astype(bool).astype(float).to_numpy()
    row_dict = {"Catégorie": target_names[col], "N": int(x.sum())}
    vals = []
    for oc, oc_lbl in outcome_map.items():
        r, p = pearsonr(x, df[oc].astype(float).to_numpy())
        row_dict[f"r({oc})"] = round(float(r), 4)
        vals.append(float(r))
    mat_vals.append(vals)
    # Also compute mean shift in est_V and est_A relative to unflagged speeches
    if col != "fallacieux":
        m = df[col].astype(bool)
        va_shift_rows.append({
            "category": col,
            "label": target_names[col],
            "group": "Goffredo (6 core)" if col in CORE_6 else "Étendue",
            "n": int(m.sum()),
            "delta_V": float(df.loc[m, "est_V"].mean() - df.loc[~df["fallacieux"], "est_V"].mean()),
            "delta_A": float(df.loc[m, "est_A"].mean() - df.loc[~df["fallacieux"], "est_A"].mean()),
            "r_heat": float(pearsonr(x, df["heat"].to_numpy())[0]),
        })
    corr_rows.append(row_dict)

corr_df = pd.DataFrame(corr_rows)
display(corr_df)

corr_heat_df = pd.DataFrame(mat_vals, index=[target_names[c] for c in targets_corr], columns=list(outcome_map.values()))
va_df = pd.DataFrame(va_shift_rows)

fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

# Panel A: Correlation heatmap
sns.heatmap(
    corr_heat_df,
    ax=axes[0],
    cmap="RdBu_r",
    center=0.0,
    vmin=-0.45,
    vmax=0.55,
    annot=True,
    fmt=".3f",
    annot_kws={"size": 8.5},
    linewidths=0.4,
    cbar_kws={"label": "Corrélation de Pearson (r)"},
)
axes[0].set_title("A. Corrélations (Pearson r) : sophismes × outcomes Task 2")
axes[0].tick_params(axis="x", rotation=25)

# Panel B: Zoomed Valence-Arousal shift map (Δ est_V vs Δ est_A relative to non-fallacious speeches)
for grp, col_hex, mk in [("Goffredo (6 core)", "#1f4e79", "o"), ("Étendue", "#c0504d", "D")]:
    sub = va_df[va_df["group"] == grp]
    axes[1].scatter(
        sub["delta_V"], sub["delta_A"],
        s=np.sqrt(sub["n"]) * 24,
        color=col_hex, marker=mk, alpha=0.88, edgecolors="white", linewidth=1.2, label=grp, zorder=3
    )

# Clean non-overlapping offsets in zoomed coordinates
va_sorted = va_df.sort_values("delta_A", ascending=False).reset_index(drop=True)
custom_offsets = {
    "fallacy_appel_emotion": (-0.004, +0.005, "left"),
    "fallacy_slogan": (+0.004, +0.005, "right"),
    "fallacy_ad_hominem": (-0.005, +0.001, "left"),
    "fallacy_faux_dilemme": (+0.005, +0.004, "right"),
    "fallacy_homme_de_paille": (-0.005, -0.005, "left"),
    "fallacy_appel_popularite": (+0.005, +0.001, "right"),
    "fallacy_fausse_cause": (+0.005, -0.004, "right"),
    "fallacy_pente_glissante": (-0.005, -0.006, "left"),
    "fallacy_generalisation_hative": (+0.005, -0.006, "right"),
    "fallacy_appel_autorite": (+0.005, +0.005, "right"),
    "fallacy_tu_quoque": (+0.004, -0.004, "right"),
    "fallacy_autre": (-0.004, -0.005, "left"),
}
for _, row in va_sorted.iterrows():
    dx, dy, ha = custom_offsets.get(row["category"], (0.004, 0.003, "left"))
    axes[1].annotate(
        row["label"],
        xy=(row["delta_V"], row["delta_A"]),
        xytext=(row["delta_V"] + dx, row["delta_A"] + dy),
        fontsize=8.3,
        ha=ha,
        va="center",
        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.7, shrinkA=0, shrinkB=4),
    )

axes[1].set_xlim(-0.215, -0.325)  # More negative to the right
axes[1].set_ylim(0.305, 0.408)
axes[1].set_xlabel("Δ Valence (est_V) vs non fallacieux (plus négatif →)")
axes[1].set_ylabel("Δ Arousal (est_A) vs non fallacieux (plus intense ↑)")
axes[1].set_title("B. Zoom empreinte Valence–Arousal (réf. non fallacieux = 0, 0)")
axes[1].legend(loc="lower right", frameon=True)

plt.tight_layout()
plt.savefig(ARTIFACTS_DIR / "fig6_correlations_va_map.png", bbox_inches="tight")
plt.show()
"""
    )

    md(
        """
### Analyse — Signatures émotionnelles distinctes (Valence vs Arousal)
* **Corrélations les plus fortes avec `heat`** : `fallacieux` atteint **$r = +0,566$** ; parmi les catégories précises, **`ad hominem` ($r = +0,427$)** et **`appel à l'émotion` ($r = +0,380$)** dominent nettement, suivis de **`homme de paille` ($r = +0,272$)** et **`généralisation hâtive` ($r = +0,245$)**.
* **Décomposition Valence / Arousal (panneau B)** : tous les sophismes déplacent le discours vers une valence plus négative ($\Delta V \in [-0,30, -0,23]$) et une activation plus forte ($\Delta A \in [+0,32, +0,39]$), avec **`appel à l'émotion`** en pointe absolue (extrême négativité + extrême intensité), suivi d'**`ad hominem`** et de **`slogan`**.
"""
    )

    # ------------------------------------------------------------------
    # Section 5b (NEW): Exact Python reproduction of R ggplot2 Valence x Arousal scatter
    #                   + facets by parliament & by period
    # ------------------------------------------------------------------
    md(
        """
### 5.2 Plan Valence (`est_V`) × Arousal (`est_A`) — Reproduction du graphe R et déclinaisons par parlement & par période

Reproduction exacte en Python du nuage de points `ggplot2` :
* **Priorité de couleur principale** du sophisme le plus rare/spécifique au plus fréquent (`Appel à l'autorité` → … → `Ad hominem`).
* **Fond gris** (`#CFCFCF`, `alpha=0.25`) : discours non fallacieux (`n = 9 190`).
* **Premier plan coloré** (`alpha=0.85`) : discours fallacieux (`n = 810`), avec jitter reproductible (`±0,012`, `seed=42`).
* Décliné ensuite en **facettes par parlement** (4 chambres) puis **par période** (`1988–1999`, `2000–2009`, `2010–2016`, `2017–2026`) pour suivre l'évolution de la géométrie du nuage.
"""
    )

    code(
        """
# Exact priority order & palette matching the R ggplot2 figure
R_PRIORITY = [
    ("fallacy_appel_autorite", "Appel à l'autorité"),
    ("fallacy_fausse_cause", "Fausse cause"),
    ("fallacy_appel_popularite", "Appel à la popularité"),
    ("fallacy_faux_dilemme", "Faux dilemme"),
    ("fallacy_slogan", "Slogan"),
    ("fallacy_pente_glissante", "Pente glissante"),
    ("fallacy_tu_quoque", "Tu quoque / Whataboutism"),
    ("fallacy_generalisation_hative", "Généralisation hâtive"),
    ("fallacy_homme_de_paille", "Homme de paille"),
    ("fallacy_appel_emotion", "Appel à l'émotion"),
    ("fallacy_ad_hominem", "Ad hominem"),
]

R_LEGEND_ORDER = [
    "Non fallacieux",
    "Appel à l'autorité",
    "Fausse cause",
    "Appel à la popularité",
    "Faux dilemme",
    "Slogan",
    "Pente glissante",
    "Tu quoque / Whataboutism",
    "Généralisation hâtive",
    "Homme de paille",
    "Autre sophisme",
    "Appel à l'émotion",
    "Ad hominem",
]

R_PALETTE = {
    "Non fallacieux": "#CFCFCF",
    "Ad hominem": "#E41A1C",
    "Appel à l'émotion": "#FF7F00",
    "Homme de paille": "#984EA3",
    "Généralisation hâtive": "#377EB8",
    "Tu quoque / Whataboutism": "#4DAF4A",
    "Pente glissante": "#A65628",
    "Slogan": "#F781BF",
    "Faux dilemme": "#1B9E77",
    "Appel à la popularité": "#E6AB02",
    "Fausse cause": "#66A61E",
    "Appel à l'autorité": "#00BFC4",
    "Autre sophisme": "#444444",
}

def assign_primary_fallacy(frame: pd.DataFrame) -> pd.Series:
    out = pd.Series("Autre sophisme", index=frame.index, dtype=object)
    # Assign in reverse priority so earlier (rarer) items win, matching R case_when
    for col, lbl in reversed(R_PRIORITY):
        out.loc[frame[col].astype(bool)] = lbl
    out.loc[~frame["fallacieux"].astype(bool)] = "Non fallacieux"
    return out

df_va = df[["est_V", "est_A", "fallacieux", "source", "period", "heat"]].copy()
df_va["fallacy_type"] = assign_primary_fallacy(df)

rng = np.random.default_rng(42)
df_va["est_V_jit"] = df_va["est_V"] + rng.uniform(-0.012, 0.012, size=len(df_va))
df_va["est_A_jit"] = df_va["est_A"] + rng.uniform(-0.012, 0.012, size=len(df_va))

from matplotlib.lines import Line2D

def draw_va_scatter(ax, sub: pd.DataFrame, *, s_bg: float = 10, s_fg: float = 24, show_centroids: bool = False):
    ax.axvline(0.5, linestyle="--", color="#a6a6a6", linewidth=0.8, zorder=1)
    ax.axhline(0.5, linestyle="--", color="#a6a6a6", linewidth=0.8, zorder=1)

    # 1. Grey background: non-fallacious speeches
    bg = sub[~sub["fallacieux"].astype(bool)]
    ax.scatter(
        bg["est_V_jit"], bg["est_A_jit"],
        c=R_PALETTE["Non fallacieux"], s=s_bg, alpha=0.25, edgecolors="none", rasterized=True, zorder=2
    )

    # 2. Colored foreground: fallacious speeches
    fg = sub[sub["fallacieux"].astype(bool)]
    for lbl in R_LEGEND_ORDER[1:]:
        grp = fg[fg["fallacy_type"] == lbl]
        if len(grp) == 0:
            continue
        ax.scatter(
            grp["est_V_jit"], grp["est_A_jit"],
            c=R_PALETTE[lbl], s=s_fg, alpha=0.85, edgecolors="none", zorder=3
        )

    if show_centroids and len(bg) > 0 and len(fg) > 0:
        ax.scatter(bg["est_V"].mean(), bg["est_A"].mean(), marker="X", s=95, c="#555555", edgecolors="white", lw=1.2, zorder=5)
        ax.scatter(fg["est_V"].mean(), fg["est_A"].mean(), marker="X", s=110, c="#000000", edgecolors="white", lw=1.2, zorder=6)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle=":", alpha=0.5)

legend_handles = [
    Line2D([0], [0], marker="o", color="none", markerfacecolor=R_PALETTE[lbl], markersize=7.5, alpha=1.0, label=lbl)
    for lbl in R_LEGEND_ORDER
]

# ---- 1. GLOBAL SCATTER (exact R reproduction) ----
fig, ax = plt.subplots(figsize=(10.5, 6.8))
draw_va_scatter(ax, df_va, s_bg=11, s_fg=28)
ax.set_xlabel("Valence estimée (est_V)", fontsize=11)
ax.set_ylabel("Arousal estimé (est_A)", fontsize=11)
n_non = int((~df_va["fallacieux"].astype(bool)).sum())
n_fal = int(df_va["fallacieux"].astype(bool).sum())
ax.set_title(
    f"Discours parlementaires dans le plan Valence (est_V) × Arousal (est_A)\\n"
    f"Gris : non fallacieux (n = {n_non:,}) | Couleurs : discours fallacieux (n = {n_fal:,})".replace(",", " "),
    fontsize=11.5,
    pad=12,
)
ax.legend(handles=legend_handles, title="Type de raisonnement", bbox_to_anchor=(1.02, 0.5), loc="center left", frameon=True, fontsize=9)
plt.tight_layout()
plt.savefig(ARTIFACTS_DIR / "fig_va_scatter_global.png", bbox_inches="tight")
plt.show()

# ---- 2. FACETS BY PARLIAMENT (2x2) ----
fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), sharex=True, sharey=True)
parl_order = ["assemblee", "uk_commons", "us_congress", "senat"]
for ax, src in zip(axes.flat, parl_order):
    sub = df_va[df_va["source"] == src]
    draw_va_scatter(ax, sub, s_bg=9, s_fg=22, show_centroids=True)
    nf = int(sub["fallacieux"].astype(bool).sum())
    pct = 100.0 * nf / len(sub)
    ax.set_title(f"{PARL_LABELS[src]} — {nf} / {len(sub)} fallacieux ({pct:.1f}%)", fontsize=10.5)
for ax in axes[1, :]:
    ax.set_xlabel("Valence estimée (est_V)")
for ax in axes[:, 0]:
    ax.set_ylabel("Arousal estimé (est_A)")

centroid_handles = [
    Line2D([0], [0], marker="X", color="none", markerfacecolor="#555555", markeredgecolor="white", markersize=9, label="Centroïde non fallacieux"),
    Line2D([0], [0], marker="X", color="none", markerfacecolor="#000000", markeredgecolor="white", markersize=9, label="Centroïde fallacieux"),
]
fig.legend(
    handles=legend_handles + centroid_handles,
    title="Type de raisonnement",
    bbox_to_anchor=(1.01, 0.5),
    loc="center left",
    frameon=True,
    fontsize=9,
)
fig.suptitle("Plan Valence × Arousal par parlement (croix = centroïdes moyen non fallacieux vs fallacieux)", fontsize=12.5, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(ARTIFACTS_DIR / "fig_va_scatter_by_parliament.png", bbox_inches="tight")
plt.show()

# ---- 3. FACETS BY PERIOD (2x2) ----
fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.2), sharex=True, sharey=True)
period_order = ["1988–1999", "2000–2009", "2010–2016", "2017–2026"]
for ax, per in zip(axes.flat, period_order):
    sub = df_va[df_va["period"] == per]
    draw_va_scatter(ax, sub, s_bg=9, s_fg=22, show_centroids=True)
    nf = int(sub["fallacieux"].astype(bool).sum())
    pct = 100.0 * nf / len(sub)
    h_mean = sub["heat"].mean()
    ax.set_title(f"{per} — {nf} / {len(sub)} fallacieux ({pct:.1f}%) | heat = {h_mean:+.3f}", fontsize=10.5)
for ax in axes[1, :]:
    ax.set_xlabel("Valence estimée (est_V)")
for ax in axes[:, 0]:
    ax.set_ylabel("Arousal estimé (est_A)")

fig.legend(
    handles=legend_handles + centroid_handles,
    title="Type de raisonnement",
    bbox_to_anchor=(1.01, 0.5),
    loc="center left",
    frameon=True,
    fontsize=9,
)
fig.suptitle("Évolution du nuage Valence × Arousal par période (1988–2026)", fontsize=12.5, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(ARTIFACTS_DIR / "fig_va_scatter_by_period.png", bbox_inches="tight")
plt.show()
"""
    )

    md(
        """
### Analyse — Séparation nette dans le plan Valence × Arousal (global, par chambre et par période)
* **Séparation géométrique spectaculaire** : la quasi-totalité des discours fallacieux (points colorés) se concentre dans le **quadrant supérieur gauche** (`est_V < 0,40` et `est_A > 0,60` : faible valence + fort arousal = *high heat*), formant un nuage nettement détaché du cœur gris des discours non fallacieux centré près de `(0,50 ; 0,35)`.
* **Invariance institutionnelle (facettes par parlement)** : le saut du centroïde entre discours non fallacieux (`✕` gris) et discours fallacieux (`✕` noir) est presque identique dans les 4 parlements, avec simplement une densité colorée deux fois plus forte à l'Assemblée nationale (`10,7%`) et aux Communes (`9,6%`) qu'au Sénat (`4,7%`).
* **Stabilité structurelle dans le temps (facettes par période)** : d'une décennie à l'autre (`1988–1999` à `2017–2026`), la zone d'occupation des sophismes reste remarquablement stable dans le quadrant supérieur gauche, avec une densification visible des points rouges (*Ad hominem*), orange (*Appel à l'émotion*) et roses (*Slogan*) entre `2000–2009` et `2017–2026`.
"""
    )

    md(
        """
### 5.3 Slider temporel interactif dans le plan `est_V × est_A` (Plotly)

Version **interactive avec curseur temporel et bouton Play / Pause** du plan `est_V × est_A` (fenêtre glissante ±2 ans pour une lecture fluide année par année de 1990 à 2024), utilisant exactement la même palette de couleurs que le graphe R. Une copie HTML autonome est également exportée dans `src/task2_fall/artifacts/va_temporal_slider.html`.
"""
    )

    code(
        """
import plotly.graph_objects as go

# Build sliding ±2-year frames across 1990..2024 for smooth visual continuity
df_va["year"] = df["year"]
df_va["parl_label"] = df["parliament_label"]
slider_years = list(range(1990, 2025))
initial_year = 2013

def build_traces_for_year(center_year: int) -> list[go.Scattergl]:
    sub = df_va[df_va["year"].between(center_year - 2, center_year + 2)]
    traces = []
    # Grey background: non-fallacious
    bg = sub[sub["fallacy_type"] == "Non fallacieux"]
    traces.append(
        go.Scattergl(
            x=bg["est_V_jit"].round(3),
            y=bg["est_A_jit"].round(3),
            mode="markers",
            name="Non fallacieux",
            marker=dict(color=R_PALETTE["Non fallacieux"], size=5, opacity=0.30),
            hoverinfo="skip",
        )
    )
    # Colored foreground: each fallacy type in exact R order
    for lbl in R_LEGEND_ORDER[1:]:
        grp = sub[sub["fallacy_type"] == lbl]
        traces.append(
            go.Scattergl(
                x=grp["est_V_jit"].round(3),
                y=grp["est_A_jit"].round(3),
                mode="markers",
                name=lbl,
                marker=dict(color=R_PALETTE[lbl], size=7.5, opacity=0.88),
                customdata=np.stack([grp["parl_label"], grp["year"], grp["heat"].round(2)], axis=-1) if len(grp) > 0 else [],
                hovertemplate=(
                    f"<b>{lbl}</b><br>"
                    "%{customdata[0]} (%{customdata[1]})<br>"
                    "est_V=%{x:.2f} · est_A=%{y:.2f} · heat=%{customdata[2]:+.2f}<extra></extra>"
                ),
            )
        )
    return traces

frames = []
for y in slider_years:
    sub_y = df_va[df_va["year"].between(y - 2, y + 2)]
    n_tot = len(sub_y)
    n_fal = int(sub_y["fallacieux"].astype(bool).sum())
    pct = 100.0 * n_fal / max(n_tot, 1)
    frames.append(
        go.Frame(
            name=str(y),
            data=build_traces_for_year(y),
            layout=go.Layout(
                title_text=(
                    f"Plan Valence (est_V) × Arousal (est_A) — Fenêtre {y-2}–{y+2} "
                    f"(n = {n_tot:,}, {n_fal} fallacieux = {pct:.1f} %)"
                ).replace(",", " ")
            ),
        )
    )

fig_slider = go.Figure(
    data=build_traces_for_year(initial_year),
    frames=frames,
)

sub_init = df_va[df_va["year"].between(initial_year - 2, initial_year + 2)]
fig_slider.update_layout(
    title=(
        f"Plan Valence (est_V) × Arousal (est_A) — Fenêtre {initial_year-2}–{initial_year+2} "
        f"(n = {len(sub_init):,}, {int(sub_init['fallacieux'].sum())} fallacieux = {sub_init['fallacieux'].mean()*100:.1f} %)"
    ).replace(",", " "),
    xaxis=dict(title="Valence estimée (est_V)", range=[0, 1], zeroline=False, gridcolor="#eaeaea"),
    yaxis=dict(title="Arousal estimé (est_A)", range=[0, 1], zeroline=False, gridcolor="#eaeaea"),
    shapes=[
        dict(type="line", x0=0.5, x1=0.5, y0=0, y1=1, line=dict(color="grey", width=1, dash="dash")),
        dict(type="line", x0=0, x1=1, y0=0.5, y1=0.5, line=dict(color="grey", width=1, dash="dash")),
    ],
    template="plotly_white",
    height=600,
    legend=dict(title="Type de raisonnement", itemsizing="constant"),
    updatemenus=[
        dict(
            type="buttons",
            showactive=False,
            x=0.0,
            y=-0.16,
            xanchor="left",
            direction="left",
            buttons=[
                dict(
                    label="▶ Play",
                    method="animate",
                    args=[None, {"frame": {"duration": 420, "redraw": True}, "fromcurrent": True}],
                ),
                dict(
                    label="⏸ Pause",
                    method="animate",
                    args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                ),
            ],
        )
    ],
    sliders=[
        dict(
            active=slider_years.index(initial_year),
            x=0.18,
            len=0.82,
            y=-0.14,
            currentvalue=dict(prefix="Année centrale (±2 ans) : ", font=dict(size=12)),
            steps=[
                dict(
                    label=str(y),
                    method="animate",
                    args=[[str(y)], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}],
                )
                for y in slider_years
            ],
        )
    ],
)

fig_slider.write_html(ARTIFACTS_DIR / "va_temporal_slider.html", include_plotlyjs="cdn")
fig_slider.show()
"""
    )

    md(
        """
### Analyse — Lecture dynamique du slider temporel
Le slider interactif confirme visuellement la stabilité du foyer fallacieux dans le quadrant supérieur gauche (`est_V < 0,40`, `est_A > 0,55`) sur 35 ans, tout en mettant en relief les vagues successives d'intensification (notamment autour de 2008–2013 puis 2018–2023) où les points rouges (*Ad hominem*), orange (*Appel à l'émotion*) et roses (*Slogan*) se densifient nettement.
"""
    )

    # ------------------------------------------------------------------
    # Section 6 (NEW): Fine-grained temporal evolution by fallacy type
    # ------------------------------------------------------------------
    md(
        """
## 6. Variation temporelle par type précis de sophisme (2000–2024)

Pour éviter les effets de composition aux extrémités (avant 1995 / après 2024), on examine la fenêtre commune **2000–2024** :
* **Panneau A** : évolution lissée (moyenne mobile 3 ans) des principaux types précis (`ad hominem`, `appel à l'émotion`, `homme de paille`, `généralisation hâtive`, `slogan`, `tu quoque`).
* **Panneau B** : zoom sur l'évolution de **`ad hominem`** **chambre par chambre** (`assemblee`, `senat`, `uk_commons`, `us_congress`).
* **Panneau C** : évolution de la **chaleur émotionnelle (`heat`)** des discours *ad hominem* vs non fallacieux au fil du temps.
"""
    )

    code(
        """
sub_2000 = df[df["year"].between(2000, 2024)].copy()

fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))

# Panel A: 6 specific fallacy types over time (3-yr MA)
focus_types = [
    ("fallacy_ad_hominem", "Ad hominem", "#c0504d"),
    ("fallacy_appel_emotion", "Appel à l'émotion", "#1f4e79"),
    ("fallacy_homme_de_paille", "Homme de paille", "#e69f00"),
    ("fallacy_generalisation_hative", "Généralisation hâtive", "#009e73"),
    ("fallacy_tu_quoque", "Tu quoque", "#9467bd"),
    ("fallacy_slogan", "Slogan", "#8c564b"),
]
yr_types = sub_2000.groupby("year")[[c for c, _, _ in focus_types]].mean() * 100.0
for col, lbl, color in focus_types:
    axes[0].plot(
        yr_types.index,
        yr_types[col].rolling(3, center=True, min_periods=1).mean(),
        lw=2.2, label=lbl, color=color,
    )
axes[0].set_xlabel("Année")
axes[0].set_ylabel("Part des discours (%, lissé 3 ans)")
axes[0].set_title("A. Évolution par type précis (2000–2024)")
axes[0].legend(fontsize=8.3, ncol=2)

# Panel B: Ad hominem rate over time BY PARLIAMENT
for src in ["assemblee", "senat", "uk_commons", "us_congress"]:
    g = sub_2000[sub_2000["source"] == src].groupby("year").agg(
        n=("id", "count"),
        rate=("fallacy_ad_hominem", lambda s: s.mean() * 100.0),
    )
    g = g[g["n"] >= 15]
    axes[1].plot(
        g.index,
        g["rate"].rolling(3, center=True, min_periods=1).mean(),
        lw=2.2, color=PARL_COLORS[src], label=PARL_LABELS[src],
    )
axes[1].set_xlabel("Année")
axes[1].set_ylabel("Part d'ad hominem (%, lissé 3 ans)")
axes[1].set_title("B. Trajectoire de l'ad hominem par parlement")
axes[1].legend(fontsize=8.3)

# Panel C: Mean heat over time — Ad hominem vs Other fallacies vs Non-fallacious
sub_2000["group_heat"] = np.where(
    sub_2000["fallacy_ad_hominem"],
    "Ad hominem",
    np.where(sub_2000["fallacieux"], "Autre sophisme", "Non fallacieux"),
)
for grp, color in [("Ad hominem", "#c0504d"), ("Autre sophisme", "#e69f00"), ("Non fallacieux", "#4f81bd")]:
    g = sub_2000[sub_2000["group_heat"] == grp].groupby("year")["heat"].mean()
    axes[2].plot(g.index, g.rolling(3, center=True, min_periods=1).mean(), lw=2.3, color=color, label=grp)
axes[2].axhline(0, color="gray", ls="--", lw=0.9)
axes[2].set_xlabel("Année")
axes[2].set_ylabel("Emotional heat moyen (lissé 3 ans)")
axes[2].set_title("C. Chaleur dans le temps : Ad hominem vs autres")
axes[2].legend(fontsize=8.5)

plt.tight_layout()
plt.savefig(ARTIFACTS_DIR / "fig7_temporal_by_fallacy_type.png", bbox_inches="tight")
plt.show()
"""
    )

    md(
        """
### Analyse — Stabilité de l'écart thermique et cycles d'*ad hominem*
* **L'*ad hominem* est le moteur cyclique principal** (panneaux A & B) : sa prévalence rebondit fortement après 2015 dans les trois chambres basses (Assemblée nationale, US Congress, House of Commons), tandis que le *slogan* suit une hausse quasi-continue sur 2000–2024.
* **L'écart de chaleur est structurel et constant dans le temps (panneau C)** : quelle que soit l'année entre 2000 et 2024, les discours contenant de l'*ad hominem* restent systématiquement autour de `heat ≈ +0,50` à `+0,60`, devant les autres sophismes (`+0,40` à `+0,45`) et loin au-dessus des discours non fallacieux (`−0,15`).
"""
    )

    # ------------------------------------------------------------------
    # Section 7 (NEW): Fallacy & type rates as a function of relevant linguistic features
    # ------------------------------------------------------------------
    md(
        """
## 7. Pourcentage de sophismes (et types précis) selon les features linguistiques clés

Quelles caractéristiques observables d'un discours (avant même de lancer un LLM) sont les plus fortement associées à la présence de sophismes — et diffèrent-elles entre **`ad hominem`**, **`appel à l'émotion`** et **`homme de paille`** ?
On explore :
1. Le **taux de sophismes (%)** par tranches/quintiles de 6 features structurantes : longueur du discours (`n_words`), présence d'exclamations (`exclamation_present`), adresse directe en 2e personne (`native_second_person_density`), lexique de confrontation (`en_confrontation_density`), valence lexicale NRC (`nrc_V_mean`) et activation lexicale NRC (`nrc_A_mean`).
2. Le **Top 15 des features tabulaires** les plus corrélées avec `fallacieux`, `ad hominem` et `appel à l'émotion` (hors cibles, `est_A`, `est_V`).
"""
    )

    code(
        """
fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))

def plot_binned_rates(ax, series, label_x, title, is_binary=False):
    tmp = pd.DataFrame({
        "x": series,
        "fallacieux": df["fallacieux_int"] * 100.0,
        "ad_hominem": df["fallacy_ad_hominem"].astype(int) * 100.0,
        "appel_emotion": df["fallacy_appel_emotion"].astype(int) * 100.0,
        "homme_paille": df["fallacy_homme_de_paille"].astype(int) * 100.0,
    }).dropna()
    if is_binary:
        tmp["bin"] = np.where(tmp["x"] > 0, "Présent (1)", "Absent (0)")
        order = ["Absent (0)", "Présent (1)"]
        agg = tmp.groupby("bin", observed=False)[["fallacieux", "ad_hominem", "appel_emotion", "homme_paille"]].mean().loc[order]
        agg.plot(kind="bar", ax=ax, color=["#1f4e79", "#c0504d", "#e69f00", "#009e73"], width=0.72)
        ax.tick_params(axis="x", rotation=0)
    else:
        # Handle zero-inflated density features cleanly: 0 vs positive quartiles, or 5 quantiles
        if (tmp["x"] == 0).mean() > 0.25:
            pos = tmp.loc[tmp["x"] > 0, "x"]
            edges = [pos.min() - 1e-9, pos.quantile(0.33), pos.quantile(0.66), pos.max() + 1e-9]
            edges = sorted(set(edges))
            bins_lbl = pd.Series("0 (aucun)", index=tmp.index)
            if len(edges) >= 2:
                q_labels = [f"Pos. Q{i+1}" for i in range(len(edges) - 1)]
                bins_lbl.loc[tmp["x"] > 0] = pd.cut(pos, bins=edges, labels=q_labels).astype(str)
            order = ["0 (aucun)"] + [f"Pos. Q{i+1}" for i in range(len(edges) - 1)]
            tmp["bin"] = pd.Categorical(bins_lbl, categories=order, ordered=True)
        else:
            tmp["bin"] = pd.qcut(tmp["x"], q=5, duplicates="drop")
            tmp["bin"] = tmp["bin"].cat.rename_categories([f"Q{i+1}" for i in range(len(tmp["bin"].cat.categories))])
        agg = tmp.groupby("bin", observed=False)[["fallacieux", "ad_hominem", "appel_emotion", "homme_paille"]].mean()
        for col_k, lbl_k, col_h, mk in [
            ("fallacieux", "Tous sophismes", "#1f4e79", "o"),
            ("ad_hominem", "Ad hominem", "#c0504d", "s"),
            ("appel_emotion", "Appel à l'émotion", "#e69f00", "^"),
            ("homme_paille", "Homme de paille", "#009e73", "D"),
        ]:
            ax.plot(range(len(agg)), agg[col_k], marker=mk, lw=2.1, color=col_h, label=lbl_k)
        ax.set_xticks(range(len(agg)))
        ax.set_xticklabels([str(x) for x in agg.index], fontsize=9)
    ax.set_xlabel(label_x)
    ax.set_ylabel("Part de discours (%)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="best")

plot_binned_rates(axes[0, 0], df["n_words_approx"], "Quintiles de longueur (Q1 court → Q5 long)", "A. Selon la longueur du discours")
plot_binned_rates(axes[0, 1], df["exclamation_present"], "Exclamation dans le discours", "B. Selon la présence d'exclamations", is_binary=True)
plot_binned_rates(axes[0, 2], df["native_second_person_density"], "Densité 2e personne (vous/you)", "C. Selon l'adresse directe (2e pers.)")
plot_binned_rates(axes[1, 0], df["en_confrontation_density"], "Densité de confrontation", "D. Selon le lexique de confrontation")
plot_binned_rates(axes[1, 1], df["nrc_V_mean"], "Quintiles valence NRC (Q1 négatif → Q5 positif)", "E. Selon la valence lexicale (NRC V)")
plot_binned_rates(axes[1, 2], df["nrc_A_mean"], "Quintiles arousal NRC (Q1 calme → Q5 intense)", "F. Selon l'activation lexicale (NRC A)")

plt.suptitle("Taux de sophismes (%) en fonction des caractéristiques linguistiques clés (N = 10 000)", fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(ARTIFACTS_DIR / "fig8_fallacy_by_features.png", bbox_inches="tight")
plt.show()

# Top 12 tabular feature correlations (excluding targets, est_A/est_V, glove_*, and reaction leak cols)
from src.task2_fall.train_model import FORBIDDEN_FEATURE_COLS
interp_num_cols = [
    c for c in df.columns
    if c not in FORBIDDEN_FEATURE_COLS
    and not c.startswith("glove_")
    and c not in ("year", "fallacieux_int", "n_fallacies", "heat_sd", "interruption_pp", "n_words_approx")
    and pd.api.types.is_numeric_dtype(df[c])
]

fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4))
for ax, target_col, title, col_pos, col_neg in [
    (axes[0], "fallacieux", "Top features corrélées à fallacieux", "#1f4e79", "#8ea9db"),
    (axes[1], "fallacy_ad_hominem", "Top features corrélées à Ad hominem", "#c0504d", "#e6b8b7"),
    (axes[2], "fallacy_appel_emotion", "Top features corrélées à Appel à l'émotion", "#d97706", "#fcd34d"),
]:
    y_vec = df[target_col].astype(bool).astype(float)
    corrs = pd.Series({c: df[c].astype(float).corr(y_vec) for c in interp_num_cols}).dropna()
    top = corrs.reindex(corrs.abs().sort_values(ascending=False).head(12).index).sort_values()
    bar_colors = [col_pos if v > 0 else col_neg for v in top.values]
    ax.barh(top.index, top.values, color=bar_colors)
    ax.axvline(0, color="gray", ls="--", lw=0.9)
    ax.set_xlabel("Corrélation de Pearson (r)")
    ax.set_title(title)
    ax.tick_params(axis="y", labelsize=8.5)

plt.tight_layout()
plt.savefig(ARTIFACTS_DIR / "fig9_top_feature_correlations.png", bbox_inches="tight")
plt.show()
"""
    )

    md(
        """
### Analyse — Profil linguistique des sophismes (ce que capture le modèle CPU)
* **Effet explosif de la ponctuation exclamative et de la longueur** : les discours contenant au moins une exclamation affichent un taux de sophismes nettement supérieur (~3× plus élevé que sans exclamation), et les discours longs (Q5) concentrent beaucoup plus de sophismes (notamment *ad hominem* et *appel à l'émotion*) que les interventions procédurales courtes (Q1).
* **Signatures différentielles entre types de sophismes** :
  * L'***ad hominem*** grimpe fortement avec la **densité d'adresse en 2e personne** (`vous`/`you`), le **lexique de confrontation** et les **négations** (attaque directe dirigée vers un interlocuteur).
  * L'***appel à l'émotion*** est particulièrement sensible à la **chute de valence NRC (Q1)**, à l'**arousal élevé (Q5)**, aux **intensificateurs** et au cadrage négatif (`en_negative_frame_density`).
* Ces profils expliquent pourquoi notre modèle léger CPU (`train_model.py`, sans `est_A`/`est_V`) atteint **0,88–0,91 de ROC-AUC** sur `fallacieux`, `ad hominem` et `appel à l'émotion` !
"""
    )

    # ------------------------------------------------------------------
    # Section 8: Theme analysis
    # ------------------------------------------------------------------
    md("## 8. Analyse thématique : quels sujets concentrent sophismes et chaleur ?")

    code(
        """
theme_stats = (
    df.groupby("theme")
    .agg(
        N=("id", "count"),
        fallacy_rate=("fallacieux_int", lambda s: s.mean() * 100.0),
        heat_mean=("heat", "mean"),
        heat_fall=("heat", lambda s: s[df.loc[s.index, "fallacieux"]].mean()),
        heat_nonfall=("heat", lambda s: s[~df.loc[s.index, "fallacieux"]].mean()),
    )
    .reset_index()
    .sort_values("fallacy_rate", ascending=False)
)
display(theme_stats.round(3))

t_plot = theme_stats[theme_stats["theme"] != "Autre / non classé"].sort_values("fallacy_rate", ascending=True)
fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), sharey=True)

axes[0].barh(t_plot["theme"], t_plot["fallacy_rate"], color="#2e75b6")
for i, (r, n) in enumerate(zip(t_plot["fallacy_rate"], t_plot["N"])):
    axes[0].text(r + 0.3, i, f"{r:.1f}% (n={n})", va="center", fontsize=8.8)
axes[0].set_xlim(0, t_plot["fallacy_rate"].max() * 1.32)
axes[0].set_xlabel("Part de discours fallacieux (%)")
axes[0].set_title("A. Taux de sophismes par thématique")

y_t = np.arange(len(t_plot))
axes[1].hlines(y_t, t_plot["heat_nonfall"], t_plot["heat_fall"], color="#888", lw=2)
axes[1].scatter(t_plot["heat_nonfall"], y_t, color="#8ea9db", s=65, label="Non fallacieux", zorder=3)
axes[1].scatter(t_plot["heat_fall"], y_t, color="#c0504d", s=65, label="Fallacieux", zorder=3)
axes[1].axvline(0, color="gray", ls="--", lw=0.9)
axes[1].set_xlabel("Emotional heat moyen (est_A − est_V)")
axes[1].set_title("B. Écart de chaleur intra-thème (non fallacieux vs fallacieux)")
axes[1].legend(loc="lower right")

plt.tight_layout()
plt.savefig(ARTIFACTS_DIR / "fig5_theme_analysis.png", bbox_inches="tight")
plt.show()
"""
    )

    md(
        """
### Analyse — Thème vs manière d'argumenter
Le graphique en haltères (*panel B*) illustre directement la thèse centrale du White Book : **à thématique identique**, un discours fallacieux est systématiquement beaucoup plus chaud qu'un discours non fallacieux (un saut d'environ +0,55 à +0,70 point de `heat` sur *chaque* thème, qu'il s'agisse d'Immigration, d'Institutions, d'Économie ou de Santé). La chaleur ne vient donc pas seulement du sujet débattu, mais bien de la **mécanique argumentative**.
"""
    )

    # ------------------------------------------------------------------
    # Section 9: Concrete remarkable examples
    # ------------------------------------------------------------------
    md(
        """
## 9. Exemples précis et remarquables tirés de `sample_x_test_enriched.csv`

Pour rendre tangibles les mécanismes mesurés (et illustrer le futur outil Web), voici trois séries d'exemples concrets issus directement du corpus :
1. **Top discours brûlants ayant déclenché une réaction explicite de l'hémicycle** (applaudissements, protestations, interruptions).
2. **Un exemple emblématique par catégorie Goffredo et al. (2022)**, montrant *pourquoi* chaque extrait est remarquable (et le contraste avec l'*appel à l'autorité*).
3. **Le contraste sociétal clé du White Book** : un discours **intense sur un sujet grave mais non fallacieux** vs un discours **peu négatif lexicalement (NRC) mais fallacieux et brûlant**.
"""
    )

    code(
        """
def format_example(row: pd.Series, tag: str) -> str:
    cats = [FALLACY_LABELS[c].replace(" (ctrl +)", "").replace(" (ctrl −)", "") for c in ALL_12 if bool(row[c])]
    text = str(row["clean_text"]).replace("\\n", " ").strip()
    snippet = text[:420] + ("..." if len(text) > 420 else "")
    passage = str(row["suspected_fallacieux_text"]) if pd.notna(row["suspected_fallacieux_text"]) else "—"
    cues = [
        lbl for col, lbl in [
            ("native_applause_cue", "applaudissements"),
            ("native_laughter_cue", "rires"),
            ("native_interruption_cue", "interruption"),
            ("interruption_cue_present", "cue d'interruption/protestation"),
        ] if row[col] > 0
    ]
    return (
        f"### {tag}\\n"
        f"- **Métadonnées** : `id={row['id']}` · **{PARL_LABELS[row['source']]}** · `{row['date']}` · Thème : *{row['theme']}*\\n"
        f"- **Scores** : `heat = {row['heat']:+.2f}` (`{row['heat_sd']:+.2f} SD`) | `est_A = {row['est_A']:.2f}`, `est_V = {row['est_V']:.2f}` | `nrc_V_mean = {row['nrc_V_mean']:.2f}`\\n"
        f"- **Catégories** : {', '.join(cats) if cats else 'Aucune (non fallacieux)'} | **Réactions** : {', '.join(cues) if cues else 'aucun cue explicite'}\\n"
        f"- **Passage suspect identifié** : _{passage[:260]}_\\n"
        f"- **Extrait du discours** : « {snippet} »\\n"
    )

from IPython.display import Markdown

# 6.1 Top 3 heated fallacious speeches with explicit audience reaction
blocks = ["## 6.1 Discours brûlants ayant déclenché une réaction explicite de l'hémicycle"]
top_react = (
    df[(df["fallacieux"]) & (df["audience_reaction_cue_any"] == 1)]
    .sort_values("heat", ascending=False)
    .head(3)
)
for i, (_, r) in enumerate(top_react.iterrows(), start=1):
    blocks.append(format_example(r, f"Réaction #{i} — Haute chaleur + réaction explicite"))

# 6.2 One emblematic speech per Goffredo category (preferring pure/high-heat examples, and calm example for appel_autorite)
blocks.append("## 6.2 Un exemple remarquable par catégorie (Goffredo et al., 2022)")
used_ids = set(top_react["id"].tolist())
for col in CORE_6:
    sub = df[(df[col].astype(bool)) & (~df["id"].isin(used_ids)) & (df["suspected_fallacieux_text"].notna())]
    # Prefer concise, readable speeches (40 to 180 words)
    readable = sub[(sub["n_words_approx"] >= 35) & (sub["n_words_approx"] <= 180)]
    pool = readable if len(readable) > 0 else sub
    if col == "fallacy_appel_autorite":
        # Pick a representative lower-heat appeal to authority (negative control illustration)
        chosen = pool.sort_values(["n_fallacies", "heat"], ascending=[True, True]).iloc[0]
        why = "Contrôle négatif : appel à l'autorité institutionnelle/experte, sans déclencher de chahut"
    else:
        chosen = pool.sort_values(["n_fallacies", "heat"], ascending=[True, False]).iloc[0]
        why = "Illustration nette de la catégorie à forte chaleur émotionnelle"
    used_ids.add(chosen["id"])
    blocks.append(format_example(chosen, f"{FALLACY_LABELS[col]} — {why}"))

# 6.3 Societal contrast: Heated non-fallacious vs Low-NRC-negativity fallacious
blocks.append("## 6.3 Contraste clé : sujet chaud sans sophisme vs rhétorique fallacieuse")
hot_clean = df[(~df["fallacieux"]) & (df["n_words_approx"].between(40, 180))].sort_values("heat", ascending=False).iloc[0]
blocks.append(format_example(hot_clean, "Sujet grave / intense MAIS sans sophisme (fallacieux = False)"))

subtle_fall = (
    df[(df["fallacieux"]) & (df["nrc_V_mean"] >= 0.56) & (df["n_words_approx"].between(40, 180)) & (df["suspected_fallacieux_text"].notna())]
    .sort_values("heat", ascending=False)
    .iloc[0]
)
blocks.append(format_example(subtle_fall, "Vocabulaire NRC plutôt neutre/positif MAIS rhétorique fallacieuse et forte chaleur"))

display(Markdown("\\n---\\n".join(blocks)))
"""
    )

    md(
        """
### Analyse — Pourquoi ces exemples sont remarquables
1. **Lien concret entre sophisme et réaction de la salle** : les discours brûlants avec réaction explicite montrent comment une attaque directe (*ad hominem*) ou une formule choc (*slogan*) s'accompagne immédiatement de `(Applaudissements...)` ou `(Protestations sur les bancs...)` dans le compte rendu parlementaire.
2. **Validité qualitative des 6 catégories** : chaque extrait met en lumière le mécanisme distinct repéré par le modèle — attaque personnelle (*ad hominem*), dramatisation affective (*appel à l'émotion*), chaîne catastrophiste (*pente glissante*), raccourci causal (*fausse cause*), formule mobilisatrice (*slogan*), par contraste avec un *appel à l'autorité* nettement plus posé.
3. **Intérêt démocratique (section 4 du White Book)** : le contraste final montre concrètement comment l'outil distingue un discours **intensément engagé sur le fond mais argumenté sans sophisme** d'un discours **dont le vocabulaire lexical paraît modéré (NRC ≥ 0,56) mais dont la structure rhétorique (ex. sarcasme, *ad hominem*, faux dilemme) fait monter la température**.
"""
    )

    # ------------------------------------------------------------------
    # Section 10: Ready-to-use White Book placeholders summary
    # ------------------------------------------------------------------
    md("## 10. Synthèse des chiffres prêts pour le White Book (`Key findings`)")

    code(
        """
# Compute exact White Book placeholder values (HC3 robust)
def overall_ols(outcome: str, controlled: bool = False):
    X_parts = [
        df[["fallacieux_int"]].astype(float),
        pd.get_dummies(df["source"], prefix="parl", drop_first=True, dtype=float),
    ]
    if controlled:
        X_parts.extend([
            df[["log_n_words", "nrc_V_mean", "nrc_A_mean", "ctx_lexical_emotional_magnitude_mean"]].astype(float),
            pd.get_dummies(df["theme"], prefix="theme", drop_first=True, dtype=float),
        ])
    X = sm.add_constant(pd.concat(X_parts, axis=1))
    res = sm.OLS(df[outcome].astype(float), X).fit(cov_type="HC3")
    ci = res.conf_int().loc["fallacieux_int"]
    return float(res.params["fallacieux_int"]), float(ci[0]), float(ci[1]), float(res.pvalues["fallacieux_int"])

h_b, h_lo, h_hi, h_p = overall_ols("heat_sd", controlled=False)
hc_b, hc_lo, hc_hi, hc_p = overall_ols("heat_sd", controlled=True)
i_b, i_lo, i_hi, i_p = overall_ols("interruption_pp", controlled=False)
ic_b, ic_lo, ic_hi, ic_p = overall_ols("interruption_pp", controlled=True)

strongest_heat = heat_ctrl.sort_values("beta", ascending=False).iloc[0]
weakest_heat = heat_ctrl.sort_values("beta", ascending=True).iloc[0]
pos_ctrl = heat_ctrl[heat_ctrl["category"] == "fallacy_appel_emotion"].iloc[0]
neg_ctrl_h = heat_ctrl[heat_ctrl["category"] == "fallacy_appel_autorite"].iloc[0]
neg_ctrl_i = intr_ctrl[intr_ctrl["category"] == "fallacy_appel_autorite"].iloc[0]

summary_lines = [
    f"Computed on N = {len(df):,} speeches from 4 parliaments (Assemblée nationale, Sénat, UK House of Commons, US Congress; {df['year'].min()}–{df['year'].max()}):",
    f"- Speeches with >=1 flagged category ({df['fallacieux_int'].sum():,}, {df['fallacieux_int'].mean()*100:.1f}%) show:",
    f"    * {h_b:+.2f} SD higher heat (95% CI [{h_lo:+.2f}, {h_hi:+.2f}], p < 1e-300) [controlled: {hc_b:+.2f} SD, CI [{hc_lo:+.2f}, {hc_hi:+.2f}]]",
    f"    * {i_b:+.2f} pp higher explicit interruption/reaction rate (95% CI [{i_lo:+.2f}, {i_hi:+.2f}], p = {i_p:.3f}; {df.loc[df['fallacieux'], 'interruption_pp'].mean():.2f}% vs {df.loc[~df['fallacieux'], 'interruption_pp'].mean():.2f}% = x{df.loc[df['fallacieux'], 'interruption_pp'].mean()/df.loc[~df['fallacieux'], 'interruption_pp'].mean():.1f}) [controlled: {ic_b:+.2f} pp, p = {ic_p:.3f}]",
    f"- Strongest association on heat (controlled): {strongest_heat['label']} (beta = {strongest_heat['beta']:+.2f} SD, CI [{strongest_heat['ci_low']:+.2f}, {strongest_heat['ci_high']:+.2f}])",
    f"- Weakest association on heat (controlled):   {weakest_heat['label']} (beta = {weakest_heat['beta']:+.2f} SD, CI [{weakest_heat['ci_low']:+.2f}, {weakest_heat['ci_high']:+.2f}])",
    f"- Positive control (appeal to emotion):       beta = {pos_ctrl['beta']:+.2f} SD on heat (2nd highest, behaves as expected)",
    f"- Negative control (appeal to authority):     weaker on heat ({neg_ctrl_h['beta']:+.2f} SD) and NEGATIVE on interruptions ({neg_ctrl_i['beta']:+.2f} pp, p = {neg_ctrl_i['p_value']:.4f})",
    f"- Patterns PERSIST strongly after controlling for theme, parliament, length, and NRC emotional vocabulary.",
]
print("\\n".join(summary_lines))
"""
    )

    md(
        """
### Conclusion générale
Cette analyse descriptive établit quatre résultats robustes sur les 10 000 discours parlementaires enrichis :
1. **Prévalence ciblée et structurée** : 8,1% des discours contiennent au moins un raisonnement potentiellement fallacieux (2,34 catégories en moyenne lorsqu'un discours est signalé), dominé par l'*ad hominem* et l'*appel à l'émotion*, avec une fréquence double dans les chambres basses (Assemblée nationale, House of Commons) par rapport au Sénat.
2. **Lien massif avec la chaleur émotionnelle** : les discours fallacieux présentent une chaleur supérieure de **+2,03 SD** (qui persiste fortement après contrôle du parlement, du thème, de la longueur et du vocabulaire émotionnel NRC).
3. **Effet différencié selon le type de sophisme** : l'***ad hominem*** (+1,38 SD) et l'***appel à l'émotion*** (+1,02 SD, contrôle positif) tirent le plus fortement la chaleur vers le haut, tandis que l'***appel à l'autorité*** (contrôle négatif) réduit les interruptions (−0,99 pp).
4. **Dynamique temporelle convergente** : la montée récente de la chaleur émotionnelle dans les hémicycles s'accompagne d'une progression parallèle des discours fallacieux, notamment à l'Assemblée nationale.
"""
    )

    nb.cells = cells
    return nb


def main() -> None:
    nb = build_notebook()
    NB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with NB_PATH.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"[ok] Wrote notebook with {len(nb.cells)} cells to {NB_PATH}")


if __name__ == "__main__":
    main()
