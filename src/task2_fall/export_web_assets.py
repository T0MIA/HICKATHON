"""Export compact browser-ready model weights and curated examples into demo/data/.

Produces two self-contained JSON files for the static web app in ``demo/``:
  1. ``demo/data/web_model.json``:
     A text-native LogisticRegression + Ridge multi-target model trained directly on
     ``sample_x_test_enriched_outcomes.csv`` (``clean_text`` + ``source`` + 12 lightweight
     linguistic features computable identically in JavaScript), enabling <5 ms live
     browser inference on ANY free-text parliamentary speech with zero backend server.
  2. ``demo/data/examples.json``:
     10 remarkable real speeches from ``sample_x_test_enriched_outcomes.csv`` enriched with
     exact predictions from the full 207-feature CPU model (``task2_model.joblib``),
     exact flagged passages (``suspected_fallacieux_text``), and handcrafted domain
     interpretations grounded in the White Book.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import statsmodels.api as sm

try:
    from .add_outcomes import DEFAULT_OUTPUT as DEFAULT_OUTCOMES_CSV, REPO_ROOT, add_outcome_columns
    from .download_dataset import DEFAULT_DEST as DEFAULT_ENRICHED_CSV, ensure_enriched_dataset
    from .train_model import (
        BINARY_TARGETS,
        CORE_FALLACY_TYPES,
        FALLACY_TYPE_TARGETS,
        REGRESSION_TARGETS,
        Task2MultiTargetModel,
        _tune_f1_threshold,
    )
except ImportError:
    from add_outcomes import DEFAULT_OUTPUT as DEFAULT_OUTCOMES_CSV, REPO_ROOT, add_outcome_columns
    from download_dataset import DEFAULT_DEST as DEFAULT_ENRICHED_CSV, ensure_enriched_dataset
    from train_model import (
        BINARY_TARGETS,
        CORE_FALLACY_TYPES,
        FALLACY_TYPE_TARGETS,
        REGRESSION_TARGETS,
        Task2MultiTargetModel,
        _tune_f1_threshold,
    )

warnings.filterwarnings("ignore")

DEMO_DATA_DIR = REPO_ROOT / "demo" / "data"
PARLIAMENTS = ["assemblee", "senat", "uk_commons", "us_congress"]

# Regexes intentionally simple & ASCII/Unicode-portable so JS replicates them identically
STAGE_RE = re.compile(r"[\(\[][^\(\)\[\]]{1,120}[\)\]]")
WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+")
SECOND_PERS_RE = re.compile(r"\b(you|your|yours|yourself|vous|votre|vos|tu|ton|ta|tes|toi)\b", re.IGNORECASE)
NEG_RE = re.compile(
    r"\b(not|never|no|none|nothing|neither|cannot|pas|jamais|aucun|aucune|rien|ni|non|ne)\b",
    re.IGNORECASE,
)
CONFRONT_RE = re.compile(
    r"\b(shame|disgrace|fail|failed|failure|lie|lies|hypocrisy|hypocrite|corrupt|disaster|"
    r"catastrophe|scandal|scandale|honte|mensonge|echec|faillite|inacceptable|irresponsable|"
    r"mepris|tromper|detruire|destroy|ruin|attack|blame|guilty|coupable|catastrophique)\b",
    re.IGNORECASE,
)
EMOT_RE = re.compile(
    r"\b(suffering|suffer|souffrance|souffrent|fear|peur|danger|crisis|crise|tragedy|tragedie|"
    r"victims|victimes|families|familles|children|enfants|lives|vies|death|mort|urgent|urgence|"
    r"dramatique|misere|pauvrete|poverty|despair|colere|anger|outrage|indignation)\b",
    re.IGNORECASE,
)
SLOGAN_RE = re.compile(
    r"\b(enough is enough|ca suffit|il faut|we must|wake up|reveillez|stop|arretez|"
    r"never again|plus jamais|time to act|unacceptable)\b",
    re.IGNORECASE,
)

LIGHT_FEATURE_NAMES = [
    "log_n_words",
    "log_n_chars",
    "excl_present",
    "excl_density",
    "quest_present",
    "quest_density",
    "upper_ratio",
    "second_person_density",
    "negation_density",
    "confrontation_density",
    "emotion_lex_density",
    "slogan_cue_density",
]


def strip_accents_simple(text: str) -> str:
    import unicodedata

    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )


def extract_light_features(texts: pd.Series) -> np.ndarray:
    """Compute 12 lightweight linguistic features mirrored 1-for-1 in demo/app.js."""
    rows = []
    for raw in texts.fillna("").astype(str):
        cleaned = STAGE_RE.sub(" ", raw)
        ascii_low = strip_accents_simple(cleaned).lower()
        words = WORD_RE.findall(cleaned)
        n_w = max(len(words), 1)
        n_c = max(len(cleaned), 1)
        excl = cleaned.count("!")
        quest = cleaned.count("?")
        upper = sum(1 for w in words if len(w) > 1 and w.isupper())
        rows.append(
            [
                float(np.log1p(n_w)),
                float(np.log1p(n_c)),
                1.0 if excl > 0 else 0.0,
                100.0 * excl / n_w,
                1.0 if quest > 0 else 0.0,
                100.0 * quest / n_w,
                upper / n_w,
                len(SECOND_PERS_RE.findall(ascii_low)) / n_w,
                len(NEG_RE.findall(ascii_low)) / n_w,
                len(CONFRONT_RE.findall(ascii_low)) / n_w,
                len(EMOT_RE.findall(ascii_low)) / n_w,
                len(SLOGAN_RE.findall(ascii_low)) / n_w,
            ]
        )
    return np.asarray(rows, dtype=np.float32)


def _round_list(arr: np.ndarray, ndigits: int = 4) -> list[float]:
    return [round(float(x), ndigits) for x in arr]


def _sparse_weights_dict(arr: np.ndarray, ndigits: int = 4, eps: float = 5e-4) -> dict[str, float]:
    """Store non-trivial weights sparsely by index string to keep web_model.json tiny."""
    out: dict[str, float] = {}
    for i, val in enumerate(arr):
        if abs(float(val)) >= eps:
            out[str(i)] = round(float(val), ndigits)
    return out


def compute_white_book_effects(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute HC3 controlled OLS effects of the 6 Goffredo categories for the web dashboard."""
    heat_sd = (df["heat"] - df["heat"].mean()) / df["heat"].std(ddof=0)
    interr_pp = df["audience_reaction_cue_any"] * 100.0

    controls = pd.concat(
        [
            df[["log_n_words", "nrc_V_mean", "nrc_A_mean", "ctx_lexical_emotional_magnitude_mean"]].astype(float),
            pd.get_dummies(df["source"], prefix="parl", drop_first=True, dtype=float),
        ],
        axis=1,
    )
    X = sm.add_constant(pd.concat([df[list(CORE_FALLACY_TYPES)].astype(float), controls], axis=1))
    res_h = sm.OLS(heat_sd.astype(float), X).fit(cov_type="HC3")
    res_i = sm.OLS(interr_pp.astype(float), X).fit(cov_type="HC3")
    ci_h = res_h.conf_int()
    ci_i = res_i.conf_int()

    labels = {
        "fallacy_ad_hominem": "Ad hominem",
        "fallacy_appel_emotion": "Appel à l'émotion",
        "fallacy_slogan": "Slogan",
        "fallacy_fausse_cause": "Fausse cause",
        "fallacy_pente_glissante": "Pente glissante",
        "fallacy_appel_autorite": "Appel à l'autorité",
    }
    roles = {
        "fallacy_appel_emotion": "positive_control",
        "fallacy_appel_autorite": "negative_control",
    }

    effects = []
    for col in CORE_FALLACY_TYPES:
        effects.append(
            {
                "key": col,
                "label": labels[col],
                "role": roles.get(col, "category"),
                "n_speeches": int(df[col].astype(bool).sum()),
                "heat_beta_sd": round(float(res_h.params[col]), 3),
                "heat_ci_low": round(float(ci_h.loc[col, 0]), 3),
                "heat_ci_high": round(float(ci_h.loc[col, 1]), 3),
                "interr_beta_pp": round(float(res_i.params[col]), 3),
                "interr_ci_low": round(float(ci_i.loc[col, 0]), 3),
                "interr_ci_high": round(float(ci_i.loc[col, 1]), 3),
            }
        )
    effects.sort(key=lambda d: d["heat_beta_sd"], reverse=True)
    return effects


def build_web_model(df: pd.DataFrame, max_features: int = 4000) -> dict[str, Any]:
    """Train text-native browser model, benchmark on 80/20 split, then fit on full 10k corpus."""
    strat = df["source"].astype(str) + "__" + df["fallacieux"].astype(bool).astype(str)
    dev_df, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=strat)
    dev_df = dev_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # 1. Calibrate thresholds via 3-fold OOF on dev_df and evaluate on held-out test_df
    def fit_vec_and_transform(train_part: pd.DataFrame, eval_part: pd.DataFrame | None = None):
        t_tr = train_part["clean_text"].fillna("").astype(str).map(lambda s: STAGE_RE.sub(" ", s))
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=4,
            max_df=0.95,
            max_features=max_features,
            sublinear_tf=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
            dtype=np.float32,
        )
        ohe = OneHotEncoder(categories=[PARLIAMENTS], handle_unknown="ignore")
        scaler = StandardScaler()
        x_tr = sparse.hstack(
            [
                vec.fit_transform(t_tr),
                ohe.fit_transform(train_part[["source"]]),
                sparse.csr_matrix(scaler.fit_transform(extract_light_features(train_part["clean_text"]))),
            ],
            format="csr",
            dtype=np.float32,
        )
        if eval_part is None:
            return vec, ohe, scaler, x_tr
        t_ev = eval_part["clean_text"].fillna("").astype(str).map(lambda s: STAGE_RE.sub(" ", s))
        x_ev = sparse.hstack(
            [
                vec.transform(t_ev),
                ohe.transform(eval_part[["source"]]),
                sparse.csr_matrix(scaler.transform(extract_light_features(eval_part["clean_text"]))),
            ],
            format="csr",
            dtype=np.float32,
        )
        return vec, ohe, scaler, x_tr, x_ev

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    strat_dev = dev_df["source"].astype(str) + "__" + dev_df["fallacieux"].astype(bool).astype(str)
    oof_probs = {col: np.zeros(len(dev_df), dtype=float) for col in BINARY_TARGETS}

    for tr_idx, va_idx in skf.split(dev_df, strat_dev):
        _, _, _, x_tr, x_va = fit_vec_and_transform(dev_df.iloc[tr_idx], dev_df.iloc[va_idx])
        for col in BINARY_TARGETS:
            y_tr = dev_df.iloc[tr_idx][col].astype(bool).astype(int).to_numpy()
            clf = LogisticRegression(C=0.4, class_weight="balanced", max_iter=500).fit(x_tr, y_tr)
            oof_probs[col][va_idx] = clf.predict_proba(x_va)[:, 1]

    thresholds: dict[str, float] = {}
    for col in BINARY_TARGETS:
        y_dev = dev_df[col].astype(bool).astype(int).to_numpy()
        thresholds[col] = round(_tune_f1_threshold(y_dev, oof_probs[col]), 3)

    # Evaluate on held-out test split
    _, _, _, x_dev, x_te = fit_vec_and_transform(dev_df, test_df)
    test_scores: dict[str, Any] = {}
    for col in BINARY_TARGETS:
        y_d = dev_df[col].astype(bool).astype(int).to_numpy()
        y_t = test_df[col].astype(bool).astype(int).to_numpy()
        clf = LogisticRegression(C=0.4, class_weight="balanced", max_iter=500).fit(x_dev, y_d)
        p_t = clf.predict_proba(x_te)[:, 1]
        test_scores[col] = {
            "roc_auc": round(float(roc_auc_score(y_t, p_t)), 3),
            "pr_auc": round(float(average_precision_score(y_t, p_t)), 3),
            "f1": round(float(f1_score(y_t, (p_t >= thresholds[col]).astype(int), zero_division=0)), 3),
        }
    for col in REGRESSION_TARGETS:
        y_d = dev_df[col].astype(float).to_numpy()
        y_t = test_df[col].astype(float).to_numpy()
        reg = Ridge(alpha=25.0).fit(x_dev, y_d)
        pred_t = reg.predict(x_te)
        test_scores[col] = {
            "r2": round(float(r2_score(y_t, pred_t)), 3),
            "spearman": round(float(spearmanr(y_t, pred_t).statistic), 3),
        }

    # 2. Refit final production web model on ALL 10,000 speeches for maximum browser accuracy
    vec, ohe, scaler, x_all = fit_vec_and_transform(df)
    n_tfidf = len(vec.vocabulary_)
    n_parl = len(PARLIAMENTS)

    # Map vocabulary ordered by index 0..n_tfidf-1
    vocab_list = [""] * n_tfidf
    for term, idx in vec.vocabulary_.items():
        vocab_list[idx] = term

    binary_models: dict[str, Any] = {}
    for col in BINARY_TARGETS:
        y_all = df[col].astype(bool).astype(int).to_numpy()
        clf = LogisticRegression(C=0.4, class_weight="balanced", max_iter=500).fit(x_all, y_all)
        w = clf.coef_[0]
        binary_models[col] = {
            "intercept": round(float(clf.intercept_[0]), 4),
            "threshold": thresholds[col],
            "base_rate": round(float(y_all.mean()), 4),
            "tfidf_weights": _sparse_weights_dict(w[:n_tfidf], ndigits=4, eps=0.002),
            "parl_weights": _round_list(w[n_tfidf : n_tfidf + n_parl], 4),
            "light_weights": _round_list(w[n_tfidf + n_parl :], 4),
            "test_metrics": test_scores[col],
        }

    reg_models: dict[str, Any] = {}
    for col in REGRESSION_TARGETS:
        y_all = df[col].astype(float).to_numpy()
        reg = Ridge(alpha=25.0).fit(x_all, y_all)
        w = reg.coef_
        reg_models[col] = {
            "intercept": round(float(reg.intercept_), 4),
            "train_mean": round(float(y_all.mean()), 4),
            "train_std": round(float(y_all.std(ddof=0)), 4),
            "tfidf_weights": _sparse_weights_dict(w[:n_tfidf], ndigits=4, eps=0.0005),
            "parl_weights": _round_list(w[n_tfidf : n_tfidf + n_parl], 4),
            "light_weights": _round_list(w[n_tfidf + n_parl :], 4),
            "test_metrics": test_scores[col],
        }

    return {
        "meta": {
            "n_speeches": int(len(df)),
            "parliaments": PARLIAMENTS,
            "core_fallacy_types": list(CORE_FALLACY_TYPES),
            "all_fallacy_types": list(FALLACY_TYPE_TARGETS),
            "light_feature_names": LIGHT_FEATURE_NAMES,
            "heat_mean": round(float(df["heat"].mean()), 4),
            "heat_std": round(float(df["heat"].std(ddof=0)), 4),
        },
        "tfidf": {
            "vocab": vocab_list,
            "idf": _round_list(vec.idf_, 4),
        },
        "light_scaler": {
            "mean": _round_list(scaler.mean_, 4),
            "scale": _round_list(scaler.scale_, 4),
        },
        "binary_models": binary_models,
        "regression_models": reg_models,
        "white_book_effects": compute_white_book_effects(df),
    }


# Handcrafted, domain-grounded interpretations for 10 remarkable real speeches (rule 7 bis respected)
CURATED_SPECS: list[dict[str, Any]] = [
    {
        "id": 55300,
        "short_title": "Assemblée nationale — Écraser l'identité rurale",
        "tag": "Réaction en séance • Ad hominem + Émotion",
        "badge_type": "reaction",
        "why_flagged": (
            "L'intervention impute directement une intention malveillante à la majorité (« Votre objectif, "
            "c'est de faire en sorte que [...] écrase l'identité des territoires ruraux »), mêlant procès "
            "d'intention (ad hominem), caricature de la position adverse (homme de paille) et dramatisation "
            "identitaire (appel à l'émotion)."
        ),
        "why_chamber_boils": (
            "L'attaque frontale en 2e personne (« Votre objectif ») associée à un verbe violent (« écrase ») "
            "crée un double effet : elle galvanise le propre camp — le compte rendu note immédiatement "
            "« (« Très bien ! » et applaudissements) » — tout en braquant la majorité. Dans nos régressions "
            "contrôlées sur 10 000 discours, l'ad hominem est le premier moteur de chaleur (+1,38 SD) et "
            "tire nettement les interruptions/réactions à la hausse (+1,12 pp), confirmant Osnabrügge et al. (2021) "
            "sur l'usage stratégique de la rhétorique émotive pour l'audience."
        ),
        "pre_delivery_tip": (
            "Remplacer le procès d'intention (« Votre objectif, c'est d'écraser... ») par une critique "
            "des effets mesurables du découpage territorial (« Ce mode de calcul réduit mécaniquement la "
            "représentation des cantons ruraux de X % ») permet de conserver la force du fond sans déclencher l'escalade."
        ),
        "literature_ref": "Goffredo et al. (2022) · Osnabrügge et al. (2021) · Heritage & Greatbatch (1986)",
    },
    {
        "id": 75002,
        "short_title": "Assemblée nationale — « Supprimer la fête des mères ? »",
        "tag": "Réaction en séance • Pente glissante + Tu quoque",
        "badge_type": "reaction",
        "why_flagged": (
            "Le passage combine une dénonciation d'incohérence (« souligner l'incohérence de vos positions », "
            "tu quoque) avec une extrapolation dramatisée sans lien logique démontré (« Pourquoi ne pas "
            "supprimer demain le mot « maternité », ou bien la fête des mères ? », pente glissante + homme de paille)."
        ),
        "why_chamber_boils": (
            "Accuser l'adversaire d'hypocrisie déclenche une hostilité immédiate dans l'hémicycle : Jordan et al. (2017) "
            "montrent que la perception d'hypocrisie suscite une réaction morale particulièrement vive car elle donne "
            "le sentiment d'être trompé. La question rhétorique catastrophiste en fin de séquence amplifie l'arousal "
            "(est_A = 0,80) et déclenche une réaction explicite consignée au procès-verbal."
        ),
        "pre_delivery_tip": (
            "Isoler le point juridique précis (les règles de transmission du nom) et questionner sa cohérence "
            "avec le droit existant, sans extrapoler vers des scénarios symboliques hors du texte débattu."
        ),
        "literature_ref": "Jordan et al. (2017) · Algan et al. (2025)",
    },
    {
        "id": 643305,
        "short_title": "UK House of Commons — Défiance totale sur le vote (Brexit)",
        "tag": "Ad hominem pur • Très forte chaleur",
        "badge_type": "hot",
        "why_flagged": (
            "Sous forme d'une unique question rhétorique accusatrice (« Why would anyone believe a word... "
            "only hope of survival is to delay the vote »), le discours attaque la crédibilité et les "
            "mobiles personnels de survie politique du gouvernement plutôt que le contenu de l'accord."
        ),
        "why_chamber_boils": (
            "Cet extrait illustre l'ad hominem « pur » à chaleur extrême (heat = +0,75, soit +2,79 SD) "
            "malgré un format très court (58 mots) et un lexique NRC presque neutre (0,55). Mettre en doute "
            "la sincérité de l'interlocuteur (« believe a word ») bloque le débat de fond et pousse la salle "
            "dans un registre défensif ou railleur typique des séances tendues aux Communes."
        ),
        "pre_delivery_tip": (
            "Formuler la question sur le calendrier institutionnel (« Quelle garantie procédurale assure que "
            "le vote aura bien lieu avant le X ? ») plutôt que sur la survie politique supposée du gouvernement."
        ),
        "literature_ref": "Goffredo et al. (2022) · Jordan et al. (2017)",
    },
    {
        "id": 336078,
        "short_title": "Sénat — « Mais qu'en savez-vous ? Manque de respect »",
        "tag": "Ad hominem frontal • Sénat (chambre calme)",
        "badge_type": "hot",
        "why_flagged": (
            "Une rafale d'interpellations directes à la 2e personne (« Mais qu'en savez-vous ? Avez-vous su "
            "les entendre ? ») culmine dans une disqualification morale directe (« vous faites preuve au pire "
            "d'un manque de respect, au mieux d'une méconnaissance »)."
        ),
        "why_chamber_boils": (
            "Même au Sénat — la chambre la moins conflictuelle de notre corpus (4,7 % de discours fallacieux) — "
            "la concentration de pronoms de 2e personne fait bondir la probabilité d'ad hominem (de 3 % à 20 % "
            "dans le dernier tiers de densité « vous/you ») et propulse la chaleur à +0,70 (+2,62 SD). "
            "L'interpellation personnelle transforme un désaccord normatif en affrontement interpersonnel."
        ),
        "pre_delivery_tip": (
            "S'appuyer directement sur les auditions et témoignages recueillis en commission (« Les auditions "
            "montrent que... ») plutôt que de mettre en cause la bonne foi ou la compétence personnelle d'un collègue."
        ),
        "literature_ref": "Algan et al. (2025) · Goffredo et al. (2022)",
    },
    {
        "id": 726568,
        "short_title": "US Congress — « Champagne on Wall Street, Main Street gets the bill »",
        "tag": "Slogan + Appel à l'émotion • Formule virale",
        "badge_type": "hot",
        "why_flagged": (
            "Le passage recourt à un contraste binaire frappant et mémorisable (« champagne corks are popping "
            "on Wall Street. What about Main Street? Well, Main Street is getting the bill »), typique du "
            "slogan politique couplé à un appel à l'indignation sociale (appel à l'émotion)."
        ),
        "why_chamber_boils": (
            "Heritage & Greatbatch (1986) ont démontré que les formats rhétoriques à contraste binaire "
            "(« A vs B ») concentrent une part majeure des applaudissements parlementaires. Dans nos données, "
            "la catégorie Slogan affiche la plus forte hausse ponctuelle du taux de réaction explicite "
            "(+2,29 pp) et a quasi triplé entre 1988–1999 (0,5 %) et 2017–2026 (1,4 %) sous l'effet de la médiatisation."
        ),
        "pre_delivery_tip": (
            "Compléter l'image rhétorique par l'incidence fiscale chiffrée par décile de revenu afin que "
            "l'argument reste vérifiable au-delà de la formule choc."
        ),
        "literature_ref": "Heritage & Greatbatch (1986) · Osnabrügge et al. (2021)",
    },
    {
        "id": 43864,
        "short_title": "Assemblée nationale — « L'art de se tirer des balles dans le pied »",
        "tag": "Slogan / formule choc • Économie",
        "badge_type": "category",
        "why_flagged": (
            "Sur un sujet technique (fiscalité PME/ETI et réglementation européenne des aides d'État), "
            "la conclusion bascule dans une formule toute faite à fort impact exclamatif (« un pays qui a "
            "l'art de se tirer des balles dans le pied ! ») qui court-circuite l'analyse réglementaire."
        ),
        "why_chamber_boils": (
            "La présence d'un point d'exclamation et d'une métaphore caricaturale fait passer la chaleur "
            "à +0,45 (+1,78 SD) alors que le thème fiscal est habituellement plus froid. Le slogan simplifie "
            "un arbitrage juridique complexe en auto-sabotage évident, suscitant adhésion bruyante d'un côté "
            "et agacement de l'autre."
        ),
        "pre_delivery_tip": (
            "Préciser le mécanisme exact de blocage (seuils de notification européenne) pour obtenir une "
            "réponse technique du ministre plutôt qu'un échange de petites phrases."
        ),
        "literature_ref": "Heritage & Greatbatch (1986) · Goffredo et al. (2022)",
    },
    {
        "id": 210583,
        "short_title": "Assemblée nationale — « Cessez de dire que c'est la faute aux 35 heures »",
        "tag": "Fausse cause • Raccourci causal",
        "badge_type": "category",
        "why_flagged": (
            "Le passage rejette une explication monocausale pour lui en substituer immédiatement une autre "
            "tout aussi simplificatrice (« si on avait embauché, on n'aurait pas eu de problème »), typique "
            "de la fausse cause / réduction causale."
        ),
        "why_chamber_boils": (
            "L'effet thermique reste modéré (+0,35, soit +1,45 SD) comparé à l'ad hominem, et dans nos "
            "régressions la fausse cause ne déclenche pas d'explosion d'interruptions (−1,16 pp). Le discours "
            "irrite surtout par son raccourci logique, mais reste sur le terrain des politiques publiques "
            "plutôt que de l'attaque personnelle."
        ),
        "pre_delivery_tip": (
            "Reconnaître le caractère multifactoriel du problème (organisation, effectifs, financement) "
            "avant de mettre en avant le levier prioritaire défendu."
        ),
        "literature_ref": "Goffredo et al. (2022)",
    },
    {
        "id": 326367,
        "short_title": "Sénat — « D'un café à un voyage aux Seychelles ! »",
        "tag": "Pente glissante • Dérapage supposé",
        "badge_type": "category",
        "why_flagged": (
            "L'argument enchaîne trois étapes escalatoires sans preuve de causalité nécessaire (« commencer "
            "par un café, poursuivre par une caisse de champagne et finir par un voyage aux Seychelles ! ») "
            "pour discréditer un amendement dès le premier pas."
        ),
        "why_chamber_boils": (
            "Parmi les 6 catégories de Goffredo et al. (2022), la pente glissante est celle dont l'effet "
            "contrôlé sur la chaleur est le plus modéré (+0,52 SD) et sans hausse significative des "
            "interruptions (−0,14 pp). L'image exagérée fait sourire ou agace ponctuellement, mais reste "
            "moins inflammable qu'une attaque ad hominem."
        ),
        "pre_delivery_tip": (
            "Pointer précisément le seuil ou la faille juridique dans l'amendement (absence de plafond "
            "ou de contrôle) au lieu d'invoquer un scénario extrême hypothétique."
        ),
        "literature_ref": "Goffredo et al. (2022)",
    },
    {
        "id": 699342,
        "short_title": "US Congress — « Follow the rules of the Senate » (Contrôle négatif)",
        "tag": "Contrôle négatif • Appel à l'autorité calme",
        "badge_type": "control_neg",
        "why_flagged": (
            "Le discours s'appuie sur le règlement institutionnel comme argument d'autorité clôturant la "
            "discussion (« The logical thing to do is follow the rules of the Senate. The rules of the Senate "
            "are very clear ») plutôt que de répondre au fond de l'amendement."
        ),
        "why_chamber_boils": (
            "C'est notre **contrôle négatif** du White Book : contrairement à l'ad hominem ou au slogan, "
            "l'appel à l'autorité affiche une chaleur très faible (heat = +0,10) et est associé dans nos "
            "régressions à une **baisse significative** des interruptions (−0,99 pp, p = 0,003). Invoquer "
            "une règle ou une instance légitime tend à refroidir la séance plutôt qu'à l'enflammer."
        ),
        "pre_delivery_tip": (
            "Utile pour apaiser la procédure ; pour convaincre sur le fond, associer le rappel du règlement "
            "aux données factuelles attendues sur l'impact du texte."
        ),
        "literature_ref": "White Book — Contrôle négatif (Section 3)",
    },
    {
        "id": 117837,
        "short_title": "Assemblée nationale — Indignation sur la santé SANS sophisme",
        "tag": "Contraste clé • Sujet chaud, 0 sophisme",
        "badge_type": "clean_hot",
        "why_flagged": (
            "Aucun sophisme détecté (`fallacieux = False`). L'oratrice exprime une forte indignation "
            "(« Moi, je suis outrée... ») sur un sujet grave de santé publique (maladie, malbouffe), tout "
            "en appelant explicitement à dépasser les clivages partisans et à s'appuyer sur les études disponibles."
        ),
        "why_chamber_boils": (
            "Cet exemple illustre la valeur sociétale centrale du White Book : **séparer un discours chaud "
            "parce que le sujet est grave et engagé d'un discours chaud parce qu'il manipule ou attaque**. "
            "La chaleur est aussi élevée que nos exemples les plus virulents (heat = +0,75, +2,79 SD), mais "
            "elle provient de l'urgence du sujet et d'un appel factuel aux études — pas d'un raisonnement fallacieux."
        ),
        "pre_delivery_tip": (
            "Exemple de prise de parole passionnée mais démocratiquement saine : l'émotion porte l'urgence "
            "d'un constat de terrain sans attaquer l'intégrité des collègues ni caricaturer leurs positions."
        ),
        "literature_ref": "White Book — Valeur sociétale (Section 4)",
    },
]


def build_curated_examples(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Extract curated speeches and enrich them with full joblib model predictions."""
    full_model = Task2MultiTargetModel.load()
    indexed = df.set_index("id")
    heat_mean = float(df["heat"].mean())
    heat_std = float(df["heat"].std(ddof=0))

    examples = []
    for spec in CURATED_SPECS:
        speech_id = spec["id"]
        if speech_id not in indexed.index:
            raise KeyError(f"Curated speech id={speech_id} not found in dataset.")
        row = indexed.loc[speech_id]
        row_df = df[df["id"] == speech_id].iloc[[0]]
        pred = full_model.predict(row_df).iloc[0]

        true_cats = [c for c in FALLACY_TYPE_TARGETS if bool(row[c])]
        pred_cat_probs = {
            c: round(float(pred[f"pred_{c}_proba"]), 4) for c in FALLACY_TYPE_TARGETS
        }
        pred_cat_flags = {
            c: bool(pred[f"pred_{c}"]) for c in FALLACY_TYPE_TARGETS
        }

        suspect_raw = row["suspected_fallacieux_text"]
        suspect = None if pd.isna(suspect_raw) else str(suspect_raw).strip()

        examples.append(
            {
                "id": int(speech_id),
                "short_title": spec["short_title"],
                "tag": spec["tag"],
                "badge_type": spec["badge_type"],
                "source": str(row["source"]),
                "date": str(row["date"]),
                "clean_text": str(row["clean_text"]).strip(),
                "suspected_passage": suspect,
                "observed": {
                    "fallacieux": bool(row["fallacieux"]),
                    "active_categories": true_cats,
                    "est_A": round(float(row["est_A"]), 3),
                    "est_V": round(float(row["est_V"]), 3),
                    "heat": round(float(row["heat"]), 3),
                    "heat_sd": round((float(row["heat"]) - heat_mean) / heat_std, 2),
                    "audience_reaction_score": round(float(row["audience_reaction_score"]), 3),
                    "audience_reaction_cue_any": int(row["audience_reaction_cue_any"]),
                    "nrc_V_mean": round(float(row["nrc_V_mean"]), 3),
                },
                "full_model_pred": {
                    "fallacieux_proba": round(float(pred["pred_fallacieux_proba"]), 4),
                    "fallacieux": bool(pred["pred_fallacieux"]),
                    "category_probas": pred_cat_probs,
                    "category_flags": pred_cat_flags,
                    "heat": round(float(pred["pred_heat"]), 3),
                    "heat_sd": round((float(pred["pred_heat"]) - heat_mean) / heat_std, 2),
                    "audience_reaction_score": round(float(pred["pred_audience_reaction_score"]), 3),
                },
                "interpretation": {
                    "why_flagged": spec["why_flagged"],
                    "why_chamber_boils": spec["why_chamber_boils"],
                    "pre_delivery_tip": spec["pre_delivery_tip"],
                    "literature_ref": spec["literature_ref"],
                },
            }
        )
    return examples


def main() -> int:
    if DEFAULT_OUTCOMES_CSV.exists():
        df = pd.read_csv(DEFAULT_OUTCOMES_CSV)
    else:
        ensure_enriched_dataset(dest=DEFAULT_ENRICHED_CSV)
        df = add_outcome_columns(pd.read_csv(DEFAULT_ENRICHED_CSV))

    DEMO_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/2] Training & exporting compact browser model -> demo/data/web_model.json ...")
    web_model = build_web_model(df, max_features=4000)
    model_path = DEMO_DATA_DIR / "web_model.json"
    model_path.write_text(json.dumps(web_model, separators=(",", ":")), encoding="utf-8")
    print(
        f"[ok] Saved {model_path} ({model_path.stat().st_size / 1e6:.2f} MB) | "
        f"fallacieux ROC-AUC={web_model['binary_models']['fallacieux']['test_metrics']['roc_auc']} | "
        f"heat R2={web_model['regression_models']['heat']['test_metrics']['r2']} "
        f"(Spearman={web_model['regression_models']['heat']['test_metrics']['spearman']})"
    )

    print("[2/2] Exporting 10 curated examples with full task2_model.joblib predictions -> demo/data/examples.json ...")
    examples = build_curated_examples(df)
    ex_path = DEMO_DATA_DIR / "examples.json"
    ex_path.write_text(json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] Saved {ex_path} ({ex_path.stat().st_size / 1e3:.1f} KB, {len(examples)} examples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
