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
        "fallacy_appel_emotion": "Appeal to emotion",
        "fallacy_slogan": "Slogan",
        "fallacy_fausse_cause": "False cause",
        "fallacy_pente_glissante": "Slippery slope",
        "fallacy_appel_autorite": "Appeal to authority",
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


# Handcrafted, domain-grounded English interpretations for 10 remarkable real speeches (rule 7 bis respected)
CURATED_SPECS: list[dict[str, Any]] = [
    {
        "id": 55300,
        "short_title": "French National Assembly — Crushing rural identity",
        "tag": "Chamber reaction • Ad hominem + Appeal to emotion",
        "badge_type": "reaction",
        "why_flagged": (
            "The passage attributes a hostile motive directly to the parliamentary majority "
            "(« Votre objectif, c'est de faire en sorte que [...] écrase l'identité des territoires ruraux »), "
            "combining motive-impugning ad hominem, a caricature of the opposing policy (straw man), "
            "and territorial identity dramatisation (appeal to emotion)."
        ),
        "why_chamber_boils": (
            "A direct second-person accusation (« Votre objectif ») paired with violent imagery (« écrase ») "
            "triggers a dual chamber reaction: it galvanises the speaker's own benches — the transcript "
            "immediately records « (« Très bien ! » et applaudissements) » — while antagonising the majority. "
            "In our controlled regressions on 10,000 speeches, ad hominem is the strongest driver of emotional "
            "heat (+1.38 SD) and raises explicit reactions/interruptions (+1.12 pp), consistent with Osnabrügge "
            "et al. (2021) on strategic emotive rhetoric."
        ),
        "pre_delivery_tip": (
            "Replace motive attribution (« Your goal is to crush... ») with the measurable distributional "
            "impact of the bill (« This redistricting formula reduces rural seat share by X% ») to keep the "
            "critique sharp without triggering personal escalation."
        ),
        "literature_ref": "Goffredo et al. (2022) · Osnabrügge et al. (2021) · Heritage & Greatbatch (1986)",
    },
    {
        "id": 75002,
        "short_title": "French National Assembly — \"Abolish Mother's Day next?\"",
        "tag": "Chamber reaction • Slippery slope + Tu quoque",
        "badge_type": "reaction",
        "why_flagged": (
            "The excerpt pairs an accusation of inconsistency (« souligner l'incohérence de vos positions », "
            "tu quoque) with an unsupported rhetorical leap (« Pourquoi ne pas supprimer demain le mot "
            "« maternité », ou bien la fête des mères ? », slippery slope + straw man)."
        ),
        "why_chamber_boils": (
            "Calling out perceived hypocrisy is a well-established trigger of hostility: Jordan et al. (2017) "
            "show that people react strongly to hypocrisy because it feels like a false moral signal that "
            "dupes listeners. Closing on a dramatic rhetorical question drives high arousal (est_A = 0.80) "
            "and provokes an explicit reaction logged in the parliamentary minutes."
        ),
        "pre_delivery_tip": (
            "Keep focus on the specific statutory rule under debate (surname transmission criteria) and "
            "compare it directly to existing legal precedent rather than extrapolating to unrelated symbols."
        ),
        "literature_ref": "Jordan et al. (2017) · Algan et al. (2025)",
    },
    {
        "id": 643305,
        "short_title": "UK House of Commons — Distrust over Brexit vote timing",
        "tag": "Pure ad hominem • Extreme heat",
        "badge_type": "hot",
        "why_flagged": (
            "Framed as a single accusatory rhetorical question (\"Why would anyone believe a word... "
            "only hope of survival is to delay the vote\"), the speech targets the Government's integrity "
            "and political survival motives rather than the substance of the motion."
        ),
        "why_chamber_boils": (
            "A textbook example of pure ad hominem reaching extreme emotional heat (heat = +0.75, +2.79 SD) "
            "in just 58 words with near-neutral NRC lexical valence (0.55). Questioning basic truthfulness "
            "(\"believe a word\") shifts the floor from policy deliberation to defensive confrontation."
        ),
        "pre_delivery_tip": (
            "Frame the intervention around procedural accountability (\"What binding parliamentary mechanism "
            "guarantees a vote before date X?\") rather than speculating on survival motives."
        ),
        "literature_ref": "Goffredo et al. (2022) · Jordan et al. (2017)",
    },
    {
        "id": 336078,
        "short_title": "French Senate — \"What do you know? Lack of respect\"",
        "tag": "Direct ad hominem • Calm upper chamber",
        "badge_type": "hot",
        "why_flagged": (
            "A volley of direct second-person challenges (« Mais qu'en savez-vous ? Avez-vous su les entendre ? ») "
            "culminates in a personal moral rebuke (« vous faites preuve au pire d'un manque de respect, au mieux "
            "d'une méconnaissance »)."
        ),
        "why_chamber_boils": (
            "Even in the French Senate — the calmest chamber in our corpus (only 4.7% flagged speeches) — "
            "high second-person address density pushes ad hominem prevalence up nearly sevenfold (from 3% to "
            "20% in the top tertile of 'you/vous' density) and lifts heat to +0.70 (+2.62 SD)."
        ),
        "pre_delivery_tip": (
            "Ground the rebuttal directly in committee hearings and empirical testimony (« The hearings "
            "documented that... ») rather than questioning a colleague's personal respect or knowledge."
        ),
        "literature_ref": "Algan et al. (2025) · Goffredo et al. (2022)",
    },
    {
        "id": 726568,
        "short_title": "US Congress — \"Champagne on Wall Street, Main Street gets the bill\"",
        "tag": "Slogan + Appeal to emotion • Viral contrast",
        "badge_type": "hot",
        "why_flagged": (
            "The opening builds a memorable binary contrast (\"champagne corks are popping on Wall Street. "
            "What about Main Street? Well, Main Street is getting the bill\"), pairing a punchy political "
            "slogan with an appeal to populist indignation (appeal to emotion)."
        ),
        "why_chamber_boils": (
            "Heritage & Greatbatch (1986) showed that binary contrast formats ('A vs B') account for a "
            "disproportionate share of parliamentary applause. Across our 10,000 speeches, Slogan shows the "
            "largest point increase in explicit audience reactions (+2.29 pp) and nearly tripled in prevalence "
            "between 1988–1999 (0.5%) and 2017–2026 (1.4%)."
        ),
        "pre_delivery_tip": (
            "Pair the rhetorical contrast with the CBO/distributional incidence by income decile so the "
            "argument stands on verifiable figures beyond the soundbite."
        ),
        "literature_ref": "Heritage & Greatbatch (1986) · Osnabrügge et al. (2021)",
    },
    {
        "id": 43864,
        "short_title": "French National Assembly — \"Shooting ourselves in the foot\"",
        "tag": "Slogan • Economic policy",
        "badge_type": "category",
        "why_flagged": (
            "On a technical SME tax and EU state-aid issue, the speech pivots to an exclamatory stock phrase "
            "(« Voilà l'exemple même d'un pays qui a l'art de se tirer des balles dans le pied ! ») that "
            "short-circuits the regulatory trade-off."
        ),
        "why_chamber_boils": (
            "The exclamation mark and vivid self-sabotage metaphor lift emotional heat to +0.45 (+1.78 SD) "
            "on an otherwise technical fiscal topic, turning a legal compliance question into an applause-seeking "
            "punchline."
        ),
        "pre_delivery_tip": (
            "Specify the exact EU state-aid notification threshold at stake to elicit a concrete regulatory "
            "answer from the Minister rather than a clash of slogans."
        ),
        "literature_ref": "Heritage & Greatbatch (1986) · Goffredo et al. (2022)",
    },
    {
        "id": 210583,
        "short_title": "French National Assembly — \"Stop blaming the 35-hour week\"",
        "tag": "False cause • Causal shortcut",
        "badge_type": "category",
        "why_flagged": (
            "The passage dismisses one monocausal claim only to replace it with an equally simplified "
            "single-cause assertion (« si on avait embauché, on n'aurait pas eu de problème »), a classic "
            "false-cause reduction."
        ),
        "why_chamber_boils": (
            "Emotional heat remains moderate (+0.35, +1.45 SD) compared with ad hominem, and in our regressions "
            "false cause does not trigger chamber eruptions (−1.16 pp on interruptions). It frustrates listeners "
            "through oversimplification while staying on policy terrain."
        ),
        "pre_delivery_tip": (
            "Acknowledge multiple contributing factors (staffing, scheduling, funding) before arguing why "
            "recruitment is the primary bottleneck."
        ),
        "literature_ref": "Goffredo et al. (2022)",
    },
    {
        "id": 326367,
        "short_title": "French Senate — \"From a coffee to a trip to the Seychelles!\"",
        "tag": "Slippery slope • Escalating chain",
        "badge_type": "category",
        "why_flagged": (
            "The speaker chains three escalating steps without proving inevitability (« commencer par un café, "
            "poursuivre par une caisse de champagne et finir par un voyage aux Seychelles ! ») to dismiss a "
            "small amendment at the first step."
        ),
        "why_chamber_boils": (
            "Among the six Goffredo et al. (2022) categories, slippery slope has the smallest controlled "
            "association with emotional heat (+0.52 SD) and no significant lift in interruptions (−0.14 pp): "
            "the exaggerated image provokes wry reaction rather than chamber disruption."
        ),
        "pre_delivery_tip": (
            "Identify the specific legal cap or disclosure threshold missing from the amendment instead of "
            "invoking an extreme hypothetical endpoint."
        ),
        "literature_ref": "Goffredo et al. (2022)",
    },
    {
        "id": 699342,
        "short_title": "US Congress — \"Follow the rules of the Senate\" (Negative control)",
        "tag": "Negative control • Calm appeal to authority",
        "badge_type": "control_neg",
        "why_flagged": (
            "The argument invokes institutional procedure as a conversation-closing authority (\"The logical "
            "thing to do is follow the rules of the Senate. The rules of the Senate are very clear\") rather "
            "than addressing the substance of the amendment."
        ),
        "why_chamber_boils": (
            "This illustrates our **negative control** from the White Book: unlike ad hominem or slogans, "
            "appeal to authority stays cool (heat = +0.10) and is associated with a **significant drop** in "
            "interruptions (−0.99 pp, p = 0.003). Citing rules or institutions cools the floor down."
        ),
        "pre_delivery_tip": (
            "Effective for de-escalating procedure; pair the procedural point with the empirical evidence "
            "needed on the bill's economic impact."
        ),
        "literature_ref": "White Book — Negative control (Section 3)",
    },
    {
        "id": 117837,
        "short_title": "French National Assembly — Passionate public-health speech, ZERO fallacies",
        "tag": "Key contrast • Hot topic, non-fallacious",
        "badge_type": "clean_hot",
        "why_flagged": (
            "No fallacious reasoning flagged (`fallacieux = False`). The speaker voices strong indignation "
            "(« Moi, je suis outrée... ») about serious public-health issues (illness, junk food), while "
            "explicitly calling to set partisan labels aside and act on existing scientific studies."
        ),
        "why_chamber_boils": (
            "This speech demonstrates the White Book's core societal value: **separating a speech that is "
            "heated because the subject matters from one that is heated because of how it argues**. Its heat "
            "matches our most combative examples (heat = +0.75, +2.79 SD), yet it stems from civic urgency "
            "and evidence — not from personal attacks or rhetorical distortion."
        ),
        "pre_delivery_tip": (
            "A model of passionate yet democratically constructive debate: emotion conveys urgency on the "
            "substance without impugning colleagues' integrity or caricaturing their views."
        ),
        "literature_ref": "White Book — Societal value (Section 4)",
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


# Exact priority order matching the R ggplot2 Valence x Arousal scatter plot (English labels)
R_PRIORITY: list[tuple[str, str]] = [
    ("fallacy_appel_autorite", "Appeal to authority"),
    ("fallacy_fausse_cause", "False cause"),
    ("fallacy_appel_popularite", "Appeal to popularity"),
    ("fallacy_faux_dilemme", "False dilemma"),
    ("fallacy_slogan", "Slogan"),
    ("fallacy_pente_glissante", "Slippery slope"),
    ("fallacy_tu_quoque", "Tu quoque / Whataboutism"),
    ("fallacy_generalisation_hative", "Hasty generalisation"),
    ("fallacy_homme_de_paille", "Straw man"),
    ("fallacy_appel_emotion", "Appeal to emotion"),
    ("fallacy_ad_hominem", "Ad hominem"),
]

R_CATEGORIES: list[str] = [
    "Non-fallacious",
    "Appeal to authority",
    "False cause",
    "Appeal to popularity",
    "False dilemma",
    "Slogan",
    "Slippery slope",
    "Tu quoque / Whataboutism",
    "Hasty generalisation",
    "Straw man",
    "Other fallacy",
    "Appeal to emotion",
    "Ad hominem",
]


def build_va_timeline(df: pd.DataFrame) -> dict[str, Any]:
    """Export compact per-speech (est_V, est_A, year, parliament, category) data for the live slider."""
    cat_label = pd.Series("Other fallacy", index=df.index, dtype=object)
    for col, lbl in reversed(R_PRIORITY):
        cat_label.loc[df[col].astype(bool)] = lbl
    cat_label.loc[~df["fallacieux"].astype(bool)] = "Non-fallacious"

    cat_to_idx = {lbl: i for i, lbl in enumerate(R_CATEGORIES)}
    parl_to_idx = {p: i for i, p in enumerate(PARLIAMENTS)}

    years = pd.to_datetime(df["date"], errors="coerce").dt.year.fillna(0).astype(int)
    rng = np.random.default_rng(42)
    v_jit = np.clip(df["est_V"].astype(float).to_numpy() + rng.uniform(-0.012, 0.012, size=len(df)), 0.0, 1.0)
    a_jit = np.clip(df["est_A"].astype(float).to_numpy() + rng.uniform(-0.012, 0.012, size=len(df)), 0.0, 1.0)
    heat_arr = df["heat"].astype(float).to_numpy()
    parl_arr = df["source"].map(parl_to_idx).fillna(0).astype(int).to_numpy()
    cat_arr = cat_label.map(cat_to_idx).astype(int).to_numpy()
    year_arr = years.to_numpy()

    # Compact array-of-tuples: [v_jit, a_jit, year, parl_idx, cat_idx, heat]
    points = [
        [
            round(float(v_jit[i]), 3),
            round(float(a_jit[i]), 3),
            int(year_arr[i]),
            int(parl_arr[i]),
            int(cat_arr[i]),
            round(float(heat_arr[i]), 2),
        ]
        for i in range(len(df))
    ]
    valid_years = sorted(int(y) for y in set(year_arr) if y > 0)
    return {
        "categories": R_CATEGORIES,
        "parliaments": PARLIAMENTS,
        "min_year": valid_years[0],
        "max_year": valid_years[-1],
        "points": points,
    }


def main() -> int:
    if DEFAULT_OUTCOMES_CSV.exists():
        df = pd.read_csv(DEFAULT_OUTCOMES_CSV)
    else:
        ensure_enriched_dataset(dest=DEFAULT_ENRICHED_CSV)
        df = add_outcome_columns(pd.read_csv(DEFAULT_ENRICHED_CSV))

    DEMO_DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] Training & exporting compact browser model -> demo/data/web_model.json ...")
    web_model = build_web_model(df, max_features=4000)
    model_path = DEMO_DATA_DIR / "web_model.json"
    model_path.write_text(json.dumps(web_model, separators=(",", ":")), encoding="utf-8")
    print(
        f"[ok] Saved {model_path} ({model_path.stat().st_size / 1e6:.2f} MB) | "
        f"fallacieux ROC-AUC={web_model['binary_models']['fallacieux']['test_metrics']['roc_auc']} | "
        f"heat R2={web_model['regression_models']['heat']['test_metrics']['r2']} "
        f"(Spearman={web_model['regression_models']['heat']['test_metrics']['spearman']})"
    )

    print("[2/3] Exporting 10 curated examples with full task2_model.joblib predictions -> demo/data/examples.json ...")
    examples = build_curated_examples(df)
    ex_path = DEMO_DATA_DIR / "examples.json"
    ex_path.write_text(json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ok] Saved {ex_path} ({ex_path.stat().st_size / 1e3:.1f} KB, {len(examples)} examples)")

    print("[3/3] Exporting temporal Valence x Arousal points -> demo/data/va_timeline.json ...")
    timeline = build_va_timeline(df)
    tl_path = DEMO_DATA_DIR / "va_timeline.json"
    tl_path.write_text(json.dumps(timeline, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    print(f"[ok] Saved {tl_path} ({tl_path.stat().st_size / 1e3:.1f} KB, {len(timeline['points'])} points)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
