# The present code is developed during a contest called « HI!CKATHON » organized at the request of HEC Paris and Institut Polytechnique de Paris, in the context of the Hi! PARIS Center
# License: LGPL v3

"""Improved Cross-View Co-Training pipeline for Task 1 (Valence & Arousal).

Key improvements over the baseline Co-Training script:
  1. Uses the actual HI!CKATHON datasets (``x_train_final.parquet`` and ``x_test_final.csv``)
     and writes a strictly validated submission matching ``y_test_zero.csv``
     (columns: ``id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean``).
  2. Builds a genuine, high-signal View 2 (Text Semantics) directly from ``clean_text``
     (Train-only Bilingual Word 1-2g TF-IDF + Char-wb 3-5g TF-IDF) combined with
     scaled 50D GloVe embeddings and chamber indicators (100% blind to ``nrc_*`` and ``ctx_*``).
  3. Enriches View 1 (Interpretable Tabular + LightGBM) with parliamentary chamber
     (``source``), temporal trend (``year``), and implicit-missingness flags
     (``feat_zero_nrc_hit``, ``feat_ultra_short``), dropping the exact duplicate
     ``ctx_high_arousal_fraction`` from tabular features.
  4. Prevents the View-1 echo chamber and zero-NRC ``0.5`` fallback distortion via:
       - Reliability weighting ``w_rel = n_hits / (n_hits + 3)``
       - Winsorizing extreme 1-word negation outliers in ``y0_z``
       - True Cross-Teaching: View 1 learns from View 2's OOF (+ adaptive anchor)
         and View 2 learns from View 1's OOF (+ adaptive anchor)
       - Adaptive reliability fusion at inference (shifting low/zero-NRC speeches
         toward pure text semantics View 2)
  5. Uses ``StratifiedKFold`` by parliamentary chamber (``source``) and logs
     comprehensive unsupervised diagnostics (cross-view correlation, masked-lexicon
     validation, psychometric Cohen's d, zero-NRC rescue examples, and comparison
     with the Method 3 baseline).
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.task2.target_builder import (
    AROUSAL_COL,
    ID_COL,
    VALENCE_COL,
    fill_y_test_copy,
)


def zscore(
    arr: np.ndarray,
    ref_stats: tuple[float, float] | None = None,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Standardize array using either its own moments or TRAIN reference stats."""
    arr_f = np.asarray(arr, dtype=np.float64)
    if ref_stats is None:
        mu = float(np.mean(arr_f))
        sigma = float(np.std(arr_f)) + 1e-8
    else:
        mu, sigma = ref_stats
    return (arr_f - mu) / sigma, (mu, sigma)


def compute_reliability_weight(
    nrc_hit_count_log: np.ndarray,
    prior_strength: float = 3.0,
) -> np.ndarray:
    """Smooth reliability weight in [0, 1[ based on NRC hit count.

    Zero NRC hits (fallback 0.5 in lexicon features) gets weight 0.0.
    """
    n_hits = np.maximum(np.expm1(np.asarray(nrc_hit_count_log, dtype=np.float64)), 0.0)
    return n_hits / (n_hits + prior_strength)


def get_initial_proxy(
    df: pd.DataFrame,
    med_cov: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Step 0: Literature-grounded initial proxy y0 (Valence and Arousal)."""
    if med_cov is None:
        med_cov = float(df["nrc_word_coverage"].median())
    w_cov = np.clip(df["nrc_word_coverage"].to_numpy(dtype=np.float64) / (med_cov + 1e-6), 0.5, 1.2)

    # Negation term clipped mildly to avoid extreme 1-word spikes (-0.95 / +1.0)
    neg_term = np.clip(
        -2.0
        * df["ctx_negation_scope_hit_fraction"].to_numpy(dtype=np.float64)
        * (df["ctx_negation_scope_valence_mean"].to_numpy(dtype=np.float64) - 0.5),
        -0.35,
        0.35,
    )

    v0 = (
        0.5
        + w_cov
        * (
            (
                0.65 * df["nrc_V_mean"].to_numpy(dtype=np.float64)
                + 0.35 * df["nrc_V_median"].to_numpy(dtype=np.float64)
            )
            - 0.5
        )
        + neg_term
        + 0.12
        * (
            df["en_cooperation_density"].to_numpy(dtype=np.float64)
            - df["en_confrontation_density"].to_numpy(dtype=np.float64)
        )
        + 0.08
        * (
            df["en_positive_frame_density"].to_numpy(dtype=np.float64)
            - df["en_negative_frame_density"].to_numpy(dtype=np.float64)
        )
        + 0.05 * df["en_thanks_density"].to_numpy(dtype=np.float64)
    )

    a0 = (
        0.50 * df["nrc_A_mean"].to_numpy(dtype=np.float64)
        + 0.25 * df["nrc_A_q90"].to_numpy(dtype=np.float64)
        + 0.15 * df["ctx_high_arousal_fraction"].to_numpy(dtype=np.float64)
        + 0.20 * df["ctx_lexical_emotional_magnitude_mean"].to_numpy(dtype=np.float64)
        + 0.15 * df["ctx_intensifier_scope_magnitude_mean"].to_numpy(dtype=np.float64)
        + 0.10 * df["en_intensifier_density"].to_numpy(dtype=np.float64)
        + 0.10 * (df["ctx_before_exclamation_arousal_mean"].to_numpy(dtype=np.float64) - 0.5)
        + 0.05 * df["native_interruption_cue"].to_numpy(dtype=np.float64)
    )

    return v0, a0, med_cov


def sigmoid_calibrate(
    z_scores: np.ndarray,
    target_mean: float,
    alpha: float = 0.55,
) -> np.ndarray:
    """Strictly bounded projection into ]0, 1[ aligned for Lin's CCC."""
    tm = float(np.clip(target_mean, 0.05, 0.95))
    shift = np.log(tm / (1.0 - tm))
    logits = np.clip(shift + alpha * np.asarray(z_scores, dtype=np.float64), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-logits))


def cohens_d(values: np.ndarray, mask_pos: np.ndarray, mask_neg: np.ndarray) -> float:
    """Compute Cohen's d effect size between two disjoint boolean masks."""
    a = values[mask_pos]
    b = values[mask_neg]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    pooled_std = np.sqrt(0.5 * (np.var(a) + np.var(b))) + 1e-12
    return float((np.mean(a) - np.mean(b)) / pooled_std)


def load_datasets(
    train_path: Path,
    test_path: Path,
    max_train_rows: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load TRAIN and TEST with float32 numeric precision to keep RAM low."""
    t0 = time.perf_counter()
    print(f"[1/6] Loading TRAIN from {train_path} ...")
    if train_path.suffix.lower() == ".parquet":
        train_df = pd.read_parquet(train_path)
    else:
        train_df = pd.read_csv(train_path)

    if max_train_rows is not None and max_train_rows < len(train_df):
        train_df = train_df.sample(n=max_train_rows, random_state=2026).reset_index(drop=True)
        print(f"      Subsampled TRAIN to {len(train_df):,} rows.")

    # Downcast float64 columns to float32 to cut memory in half
    float_cols = train_df.select_dtypes(include=["float64"]).columns.tolist()
    train_df[float_cols] = train_df[float_cols].astype(np.float32)
    print(f"      Loaded TRAIN {train_df.shape} in {time.perf_counter() - t0:.1f}s.")

    t1 = time.perf_counter()
    print(f"[2/6] Loading TEST from {test_path} ...", flush=True)
    if test_path.suffix.lower() == ".parquet":
        test_df = pd.read_parquet(test_path)
    else:
        try:
            test_df = pd.read_csv(test_path, engine="pyarrow")
            float_cols_te = test_df.select_dtypes(include=["float64"]).columns.tolist()
            test_df[float_cols_te] = test_df[float_cols_te].astype(np.float32)
        except Exception:
            num_cols_excl_id = [
                c for c in train_df.select_dtypes(include=[np.number]).columns if c != ID_COL
            ]
            dtype_map = {c: np.float32 for c in num_cols_excl_id}
            dtype_map[ID_COL] = np.int64
            dtype_map["source"] = "object"
            dtype_map["date"] = "object"
            dtype_map["clean_text"] = "object"
            test_df = pd.read_csv(test_path, dtype=dtype_map)
    print(f"      Loaded TEST  {test_df.shape} in {time.perf_counter() - t1:.1f}s.", flush=True)

    return train_df, test_df


def prepare_views(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    word_max_features: int = 80_000,
    char_max_features: int = 40_000,
) -> dict[str, object]:
    """Impute using TRAIN medians and construct clean, complementary View 1 and View 2."""
    t0 = time.perf_counter()
    print("[3/6] Preparing View 1 (Tabular + Chamber/Time) and View 2 (Word+Char TF-IDF + GloVe)...")

    # Identify numeric columns & impute any NaN/Inf strictly using TRAIN medians
    num_cols = [
        c
        for c in train_df.select_dtypes(include=[np.number]).columns.tolist()
        if c not in {ID_COL, "speech_id", "valence", "arousal", VALENCE_COL, AROUSAL_COL}
    ]
    for df in (train_df, test_df):
        vals = df[num_cols].to_numpy(dtype=np.float32, copy=False)
        if not np.isfinite(vals).all():
            df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)

    medians = train_df[num_cols].median()
    n_tr_na = int(train_df[num_cols].isna().sum().sum())
    n_te_na = int(test_df[num_cols].isna().sum().sum())
    if n_tr_na > 0:
        train_df[num_cols] = train_df[num_cols].fillna(medians)
    if n_te_na > 0:
        test_df[num_cols] = test_df[num_cols].fillna(medians)
    print(f"      Missing/Inf values imputed (TRAIN medians): train={n_tr_na}, test={n_te_na}")

    # Chamber encoding (fit strictly on TRAIN categories)
    sources_sorted = sorted(train_df["source"].astype(str).unique().tolist())
    source_to_idx = {s: i for i, s in enumerate(sources_sorted)}
    tr_source_code = train_df["source"].astype(str).map(source_to_idx).fillna(-1).astype(np.int32).to_numpy()
    te_source_code = test_df["source"].astype(str).map(source_to_idx).fillna(-1).astype(np.int32).to_numpy()

    # Temporal feature: year extracted from ISO date string (YYYY-MM-DD)
    tr_year = pd.to_numeric(train_df["date"].astype(str).str.slice(0, 4), errors="coerce")
    year_med = float(tr_year.median())
    tr_year_arr = tr_year.fillna(year_med).to_numpy(dtype=np.float32)
    te_year_arr = (
        pd.to_numeric(test_df["date"].astype(str).str.slice(0, 4), errors="coerce")
        .fillna(year_med)
        .to_numpy(dtype=np.float32)
    )

    # Implicit-missingness & short-speech flags (Notebook 01 finding)
    tr_zero_nrc = (train_df["nrc_hit_count_log"].to_numpy(dtype=np.float32) == 0.0).astype(np.float32)
    te_zero_nrc = (test_df["nrc_hit_count_log"].to_numpy(dtype=np.float32) == 0.0).astype(np.float32)
    short_thresh = float(np.log1p(5.0))
    tr_ultra_short = (train_df["log_n_words"].to_numpy(dtype=np.float32) < short_thresh).astype(np.float32)
    te_ultra_short = (test_df["log_n_words"].to_numpy(dtype=np.float32) < short_thresh).astype(np.float32)

    # Separate GloVe columns (View 2) vs Interpretable columns (View 1)
    glove_cols = [c for c in num_cols if c.startswith("glove_mean_")]
    # Drop exact duplicate ctx_high_arousal_fraction (r=1.0000 with nrc_A_fraction_above_060)
    view1_base_cols = [
        c
        for c in num_cols
        if c not in set(glove_cols) and c != "ctx_high_arousal_fraction"
    ]

    # Build View 1 float32 numpy matrices (LightGBM fast path)
    X_tr_v1 = np.column_stack(
        [
            train_df[view1_base_cols].to_numpy(dtype=np.float32),
            tr_source_code.astype(np.float32),
            tr_year_arr,
            tr_zero_nrc,
            tr_ultra_short,
        ]
    )
    X_te_v1 = np.column_stack(
        [
            test_df[view1_base_cols].to_numpy(dtype=np.float32),
            te_source_code.astype(np.float32),
            te_year_arr,
            te_zero_nrc,
            te_ultra_short,
        ]
    )
    view1_feature_names = view1_base_cols + [
        "source_code",
        "speech_year",
        "feat_zero_nrc_hit",
        "feat_ultra_short",
    ]
    cat_feature_idx = [len(view1_base_cols)]  # source_code

    # Build View 2 (100% blind to nrc_* and ctx_*):
    # Train-only Bilingual Word TF-IDF (1-2g) + Char-wb TF-IDF (3-5g) + Source OHE + Fold-scaled 50D GloVe
    tr_texts = train_df["clean_text"].fillna("").astype(str).tolist()
    te_texts = test_df["clean_text"].fillna("").astype(str).tolist()

    t_vec = time.perf_counter()
    word_vec = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=word_max_features,
        min_df=10,
        sublinear_tf=True,
        strip_accents=None,  # Preserve French accents (é, è, ê, ç)
        dtype=np.float32,
    )
    Xw_tr = word_vec.fit_transform(tr_texts)
    Xw_te = word_vec.transform(te_texts)
    print(f"      Word TF-IDF (1-2g): {Xw_tr.shape} in {time.perf_counter() - t_vec:.1f}s", flush=True)

    sparse_blocks_tr = [Xw_tr]
    sparse_blocks_te = [Xw_te]

    if char_max_features > 0:
        t_cvec = time.perf_counter()
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=char_max_features,
            min_df=10,
            sublinear_tf=True,
            dtype=np.float32,
        )
        Xc_tr = char_vec.fit_transform(tr_texts)
        Xc_te = char_vec.transform(te_texts)
        print(f"      Char TF-IDF (3-5g): {Xc_tr.shape} in {time.perf_counter() - t_cvec:.1f}s", flush=True)
        sparse_blocks_tr.append(Xc_tr)
        sparse_blocks_te.append(Xc_te)

    del tr_texts, te_texts
    gc.collect()

    ohe = OneHotEncoder(handle_unknown="ignore", dtype=np.float32)
    Xs_tr = ohe.fit_transform(train_df[["source"]].astype(str))
    Xs_te = ohe.transform(test_df[["source"]].astype(str))
    sparse_blocks_tr.append(Xs_tr)
    sparse_blocks_te.append(Xs_te)

    X_tr_text_sparse = hstack(sparse_blocks_tr, format="csr", dtype=np.float32)
    X_te_text_sparse = hstack(sparse_blocks_te, format="csr", dtype=np.float32)
    del sparse_blocks_tr, sparse_blocks_te, Xw_tr, Xw_te, Xs_tr, Xs_te
    gc.collect()

    X_tr_glove = train_df[glove_cols].to_numpy(dtype=np.float32, copy=True)
    X_te_glove = test_df[glove_cols].to_numpy(dtype=np.float32, copy=True)

    print(
        f"      View 1 (Interpretable + Meta): {X_tr_v1.shape[1]} features | "
        f"View 2 (Text TF-IDF + Source + GloVe): {X_tr_text_sparse.shape[1]:,} sparse + {X_tr_glove.shape[1]} dense "
        f"(built in {time.perf_counter() - t0:.1f}s)"
    )

    return {
        "X_tr_v1": X_tr_v1,
        "X_te_v1": X_te_v1,
        "view1_feature_names": view1_feature_names,
        "cat_feature_idx": cat_feature_idx,
        "X_tr_text_sparse": X_tr_text_sparse,
        "X_te_text_sparse": X_te_text_sparse,
        "X_tr_glove": X_tr_glove,
        "X_te_glove": X_te_glove,
        "tr_source_code": tr_source_code,
        "sources_sorted": sources_sorted,
    }


def _select_ridge_alpha(
    X_tr: csr_matrix,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_va: csr_matrix,
    y_va: np.ndarray,
    w_va: np.ndarray,
    alphas: tuple[float, ...] = (1.0, 2.5, 6.0, 15.0, 40.0),
    max_tune_rows: int = 150_000,
) -> float:
    """Select best Ridge regularization alpha on validation split by weighted MSE."""
    if X_tr.shape[0] > max_tune_rows:
        rng = np.random.default_rng(2026)
        idx = rng.choice(X_tr.shape[0], size=max_tune_rows, replace=False)
        X_tr_sub = X_tr[idx]
        y_tr_sub = y_tr[idx]
        w_tr_sub = w_tr[idx]
    else:
        X_tr_sub, y_tr_sub, w_tr_sub = X_tr, y_tr, w_tr

    best_alpha = alphas[1]
    best_loss = float("inf")
    for alpha in alphas:
        model = Ridge(alpha=alpha, solver="lsqr", tol=2e-3, max_iter=150)
        model.fit(X_tr_sub, y_tr_sub, sample_weight=w_tr_sub)
        pred = model.predict(X_va)
        loss = float(np.average((pred - y_va) ** 2, weights=w_va))
        if loss < best_loss:
            best_loss = loss
            best_alpha = alpha
    return best_alpha


def run_cotraining_target(
    target_name: str,
    X_tr_v1: np.ndarray,
    X_te_v1: np.ndarray,
    cat_feature_idx: list[int],
    X_tr_text_sparse: csr_matrix,
    X_te_text_sparse: csr_matrix,
    X_tr_glove: np.ndarray,
    X_te_glove: np.ndarray,
    strat_labels: np.ndarray,
    y0: np.ndarray,
    w_rel_tr: np.ndarray,
    w_rel_te: np.ndarray,
    n_iters: int = 2,
    n_splits: int = 5,
    n_estimators: int = 350,
    glove_block_scale: float = 0.15,
    ridge_alpha: float | None = None,
) -> dict[str, object]:
    """Execute True Cross-View Co-Training between View 1 (LightGBM) and View 2 (TF-IDF+GloVe Ridge).

    In Iteration 1:
      - View 2 (100% blind to NRC/ctx) is trained on reliability-weighted ``y0_z`` so it
        learns pure semantic weights from high-coverage speeches and rescues zero-NRC rows.
      - View 1 (LightGBM) is trained on cross-view target ``(0.35 * w_rel) * y0_z + (1 - 0.35 * w_rel) * oof_b_z``
        so it does NOT simply memorize ``y0_z`` (preventing the View 1 echo chamber).
    In Iteration 2..K:
      - View 2 trains on ``(0.20 * w_rel) * y0_z + (1 - 0.20 * w_rel) * oof_a_z`` (cross-teaching from View 1).
      - View 1 trains on ``(0.20 * w_rel) * y0_z + (1 - 0.20 * w_rel) * oof_b_z`` (cross-teaching from View 2).

    Final TEST predictions combine View 1 and View 2 with adaptive reliability weighting:
      ``w_v1 = 0.25 + 0.25 * w_rel`` (50/50 at high coverage, 25/75 when zero NRC hits).
    """
    t_start = time.perf_counter()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=2026)
    folds = list(skf.split(X_tr_v1, strat_labels))

    # Standardize & softly winsorize y0 to avoid single-word negation outliers distorting Ridge
    y0_z_raw, y0_stats = zscore(y0)
    y0_z = np.clip(y0_z_raw, -4.5, 4.5)
    y0_z, _ = zscore(y0_z)

    # Reliability weights for initial semantic training (zero-NRC speeches downweighted strongly)
    sample_weight_init = 0.05 + 0.95 * w_rel_tr
    sample_weight_refined = 0.30 + 0.70 * w_rel_tr

    # Pre-scale GloVe per fold (strictly fit on tr_idx only) to avoid repeating RobustScaler across iters
    n_tr = len(X_tr_v1)
    n_te = len(X_te_v1)

    oof_a = np.zeros(n_tr, dtype=np.float64)
    oof_b = np.zeros(n_tr, dtype=np.float64)
    pred_te_a = np.zeros(n_te, dtype=np.float64)
    pred_te_b = np.zeros(n_te, dtype=np.float64)
    oof_a_z = np.zeros(n_tr, dtype=np.float64)
    oof_b_z = np.zeros(n_tr, dtype=np.float64)
    stats_a = (0.0, 1.0)
    stats_b = (0.0, 1.0)

    history: list[dict[str, float]] = []
    chosen_alpha = ridge_alpha

    for it in range(1, n_iters + 1):
        t_it = time.perf_counter()

        # --- Step A: Fit View 2 (Text Semantics Ridge: TF-IDF + GloVe + Source) ---
        if it == 1:
            y_target_b = y0_z
            w_b = sample_weight_init
        else:
            # Cross-teaching: View 2 learns from View 1 OOF + strong adaptive y0 anchor (prevents drift)
            anchor_w = 0.35 * w_rel_tr
            y_target_b = anchor_w * y0_z + (1.0 - anchor_w) * oof_a_z
            y_target_b, _ = zscore(y_target_b)
            w_b = sample_weight_refined

        oof_b = np.zeros(n_tr, dtype=np.float64)
        pred_te_b = np.zeros(n_te, dtype=np.float64)

        n_sparse = X_tr_text_sparse.shape[1]
        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            scaler = RobustScaler()
            g_tr = (scaler.fit_transform(X_tr_glove[tr_idx]) * glove_block_scale).astype(np.float32)
            g_va = (scaler.transform(X_tr_glove[va_idx]) * glove_block_scale).astype(np.float32)
            g_te = (scaler.transform(X_te_glove) * glove_block_scale).astype(np.float32)

            X2_tr = hstack([X_tr_text_sparse[tr_idx], csr_matrix(g_tr)], format="csr")

            if chosen_alpha is None and fold_idx == 0:
                X2_va = hstack([X_tr_text_sparse[va_idx], csr_matrix(g_va)], format="csr")
                chosen_alpha = _select_ridge_alpha(
                    X2_tr,
                    y_target_b[tr_idx],
                    w_b[tr_idx],
                    X2_va,
                    y_target_b[va_idx],
                    w_b[va_idx],
                )
                del X2_va
                print(f"  [{target_name}] Auto-selected View 2 Ridge alpha = {chosen_alpha}", flush=True)

            model_b = Ridge(alpha=float(chosen_alpha), solver="lsqr", tol=2e-3, max_iter=150)
            model_b.fit(X2_tr, y_target_b[tr_idx], sample_weight=w_b[tr_idx])

            # Zero-copy linear inference on val and test (avoids repeating 372k-row sparse hstack!)
            coef_s = model_b.coef_[:n_sparse]
            coef_g = model_b.coef_[n_sparse:]
            intercept = float(model_b.intercept_)
            oof_b[va_idx] = X_tr_text_sparse[va_idx].dot(coef_s) + g_va.dot(coef_g) + intercept
            pred_te_b += (X_te_text_sparse.dot(coef_s) + g_te.dot(coef_g) + intercept) / n_splits

            del g_tr, g_va, g_te, X2_tr, model_b

        oof_b_z, stats_b = zscore(oof_b)
        corr_b_y0_hi = float(np.corrcoef(oof_b_z[w_rel_tr >= 0.72], y0_z[w_rel_tr >= 0.72])[0, 1])

        # --- Step B: Fit View 1 (Interpretable Tabular LightGBM) on Cross-View Target ---
        if it == 1:
            # 50% adaptive anchor + 50% View 2 semantic prediction -> breaks echo chamber without drift
            anchor_w = 0.50 * w_rel_tr
        else:
            anchor_w = 0.35 * w_rel_tr
        y_target_a = anchor_w * y0_z + (1.0 - anchor_w) * oof_b_z
        y_target_a, _ = zscore(y_target_a)

        oof_a = np.zeros(n_tr, dtype=np.float64)
        pred_te_a = np.zeros(n_te, dtype=np.float64)

        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            model_a = LGBMRegressor(
                n_estimators=n_estimators,
                learning_rate=0.05,
                num_leaves=31,
                max_bin=127,
                min_child_samples=80,
                colsample_bytree=0.70,
                subsample=0.80,
                subsample_freq=1,
                reg_lambda=5.0,
                reg_alpha=1.0,
                n_jobs=-1,
                force_col_wise=True,
                random_state=2026 + 100 * it + fold_idx,
                verbose=-1,
            )
            model_a.fit(
                X_tr_v1[tr_idx],
                y_target_a[tr_idx],
                categorical_feature=cat_feature_idx,
            )
            oof_a[va_idx] = model_a.predict(X_tr_v1[va_idx])
            pred_te_a += model_a.predict(X_te_v1) / n_splits
            del model_a

        oof_a_z, stats_a = zscore(oof_a)

        corr_views = float(np.corrcoef(oof_a_z, oof_b_z)[0, 1])
        corr_a_y0_hi = float(np.corrcoef(oof_a_z[w_rel_tr >= 0.72], y0_z[w_rel_tr >= 0.72])[0, 1])
        elapsed_it = time.perf_counter() - t_it

        print(
            f"  [{target_name}] Iter {it}/{n_iters} ({elapsed_it:.1f}s) | "
            f"r(View1, View2)={corr_views:.4f} | "
            f"High-cov r(View2, y0)={corr_b_y0_hi:.4f} | "
            f"High-cov r(View1, y0)={corr_a_y0_hi:.4f}"
        )
        history.append(
            {
                "iter": it,
                "corr_views": corr_views,
                "corr_v2_y0_high_cov": corr_b_y0_hi,
                "corr_v1_y0_high_cov": corr_a_y0_hi,
                "seconds": elapsed_it,
            }
        )
        gc.collect()

    # Adaptive reliability fusion: 50/50 at high NRC coverage, 25/75 (trusting text semantics) at zero NRC
    w_v1_tr = 0.25 + 0.25 * w_rel_tr
    w_v1_te = 0.25 + 0.25 * w_rel_te

    oof_fused_raw = w_v1_tr * oof_a_z + (1.0 - w_v1_tr) * oof_b_z
    oof_fused_z, fused_stats = zscore(oof_fused_raw)

    te_a_z, _ = zscore(pred_te_a, ref_stats=stats_a)
    te_b_z, _ = zscore(pred_te_b, ref_stats=stats_b)
    te_fused_raw = w_v1_te * te_a_z + (1.0 - w_v1_te) * te_b_z
    te_fused_z, _ = zscore(te_fused_raw, ref_stats=fused_stats)

    corr_te_views = float(np.corrcoef(te_a_z, te_b_z)[0, 1])
    print(
        f"  [{target_name}] DONE in {time.perf_counter() - t_start:.1f}s | "
        f"TEST r(View1, View2)={corr_te_views:.4f} | "
        f"TEST fused z: mean={te_fused_z.mean():.4f}, std={te_fused_z.std():.4f}"
    )

    return {
        "oof_z": oof_fused_z,
        "test_z": te_fused_z,
        "oof_v1_z": oof_a_z,
        "oof_v2_z": oof_b_z,
        "test_v1_z": te_a_z,
        "test_v2_z": te_b_z,
        "y0_z": y0_z,
        "ridge_alpha": float(chosen_alpha),
        "test_corr_views": corr_te_views,
        "history": history,
    }


def run_unsupervised_diagnostics(
    train_df: pd.DataFrame,
    v_res: dict[str, object],
    a_res: dict[str, object],
    v_oof_cal: np.ndarray,
    a_oof_cal: np.ndarray,
) -> dict[str, object]:
    """Evaluate unsupervised psychometric & masked-lexicon quality checks on TRAIN OOF."""
    print("\n[5/6] Unsupervised Validation Diagnostics (TRAIN OOF)...")
    diag: dict[str, object] = {}

    # 1. Per-parliament cross-view agreement
    per_source = {}
    for src in sorted(train_df["source"].astype(str).unique()):
        m = (train_df["source"].astype(str) == src).to_numpy()
        rv = float(np.corrcoef(v_res["oof_v1_z"][m], v_res["oof_v2_z"][m])[0, 1])
        ra = float(np.corrcoef(a_res["oof_v1_z"][m], a_res["oof_v2_z"][m])[0, 1])
        per_source[src] = {
            "n": int(m.sum()),
            "r_views_V": round(rv, 4),
            "r_views_A": round(ra, 4),
            "mean_V": round(float(v_oof_cal[m].mean()), 4),
            "mean_A": round(float(a_oof_cal[m].mean()), 4),
        }
        print(
            f"      Chamber {src:<11s} (n={int(m.sum()):,}) | "
            f"r_views V={rv:.4f}, A={ra:.4f} | mean V={v_oof_cal[m].mean():.4f}, A={a_oof_cal[m].mean():.4f}"
        )
    diag["per_source"] = per_source

    # 2. Masked-lexicon holdout (View 2 is 100% blind to nrc_* / ctx_*)
    hi_mask = (train_df["nrc_hit_count_log"].to_numpy() >= np.log1p(8.0))
    r_masked_v_nrc = float(np.corrcoef(v_res["oof_v2_z"][hi_mask], train_df["nrc_V_mean"].to_numpy()[hi_mask])[0, 1])
    r_masked_a_nrc = float(np.corrcoef(a_res["oof_v2_z"][hi_mask], train_df["nrc_A_mean"].to_numpy()[hi_mask])[0, 1])
    diag["masked_lexicon_r_V_vs_nrcV"] = round(r_masked_v_nrc, 4)
    diag["masked_lexicon_r_A_vs_nrcA"] = round(r_masked_a_nrc, 4)
    print(
        f"      Masked-Lexicon Check (n_hits>=8, n={int(hi_mask.sum()):,}): "
        f"View2 vs nrc_V_mean r={r_masked_v_nrc:.4f} | View2 vs nrc_A_mean r={r_masked_a_nrc:.4f}"
    )

    # 3. Psychometric separation (Cohen's d)
    excl = train_df["exclamation_present"].to_numpy() > 0.5
    intr = train_df["native_interruption_cue"].to_numpy() > 0.5
    appl = train_df["native_applause_cue"].to_numpy() > 0.5
    pos_frame = train_df["en_positive_frame_density"].to_numpy() > train_df["en_negative_frame_density"].to_numpy()
    neg_frame = train_df["en_negative_frame_density"].to_numpy() > train_df["en_positive_frame_density"].to_numpy()

    d_a_excl_global = cohens_d(a_oof_cal, excl, ~excl)
    # Within-chamber exclamation Cohen's d avoids Simpson's paradox (FR 23.5% excl vs UK/US 0.2%)
    d_a_excl_by_src = {}
    for src in sorted(train_df["source"].astype(str).unique()):
        m = (train_df["source"].astype(str) == src).to_numpy()
        d_a_excl_by_src[src] = round(cohens_d(a_oof_cal[m], excl[m], ~excl[m]), 4)
    d_a_excl_within = float(np.mean(list(d_a_excl_by_src.values())))
    d_a_intr = cohens_d(a_oof_cal, intr, ~intr)
    d_v_frame = cohens_d(v_oof_cal, pos_frame, neg_frame)
    d_v_appl_intr = cohens_d(v_oof_cal, appl & ~intr, intr & ~appl)
    diag["psychometric_cohens_d"] = {
        "arousal_exclamation_within_chamber_mean": round(d_a_excl_within, 4),
        "arousal_exclamation_by_chamber": d_a_excl_by_src,
        "arousal_exclamation_global": round(d_a_excl_global, 4),
        "arousal_interruption": round(d_a_intr, 4),
        "valence_pos_vs_neg_frame": round(d_v_frame, 4),
        "valence_applause_vs_interruption": round(d_v_appl_intr, 4),
    }
    print(
        f"      Psychometric Cohen's d | "
        f"A(excl within-chamber)={d_a_excl_within:+.3f}, A(intr)={d_a_intr:+.3f}, "
        f"V(pos/neg frame)={d_v_frame:+.3f}, V(appl/intr)={d_v_appl_intr:+.3f}",
        flush=True,
    )

    # 4. Zero-NRC rescue check
    z_mask = train_df["nrc_hit_count_log"].to_numpy() == 0.0
    if z_mask.any():
        v_z_std = float(v_oof_cal[z_mask].std())
        a_z_std = float(a_oof_cal[z_mask].std())
        diag["zero_nrc_rescue"] = {
            "count": int(z_mask.sum()),
            "V_mean": round(float(v_oof_cal[z_mask].mean()), 4),
            "V_std": round(v_z_std, 4),
            "A_mean": round(float(a_oof_cal[z_mask].mean()), 4),
            "A_std": round(a_z_std, 4),
        }
        print(
            f"      Zero-NRC Rescue (n={int(z_mask.sum()):,}, raw NRC=0.500 constant) | "
            f"Co-Training V: mean={v_oof_cal[z_mask].mean():.4f}, std={v_z_std:.4f} | "
            f"A: mean={a_oof_cal[z_mask].mean():.4f}, std={a_z_std:.4f}"
        )

    return diag


def resolve_project_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parents[2], Path.cwd().resolve()):
        if (candidate / "dataset").is_dir():
            return candidate
    raise FileNotFoundError("Could not locate project root containing dataset/.")


def parse_args() -> argparse.Namespace:
    root = resolve_project_root()
    dataset_dir = root / "dataset"

    parser = argparse.ArgumentParser(
        description="Run improved Cross-View Co-Training VAD pipeline for HI!CKATHON Task 1."
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=dataset_dir / "x_train_final.parquet",
        help="Path to x_train_final.parquet (preferred) or x_train_final.csv.",
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=dataset_dir / "x_test_final.csv",
        help="Path to x_test_final.csv.",
    )
    parser.add_argument(
        "--template-path",
        type=Path,
        default=dataset_dir / "y_test_zero.csv",
        help="Path to y_test_zero.csv submission template.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=dataset_dir / "y_test_cotraining_vad.csv",
        help="Output submission CSV path.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=dataset_dir / "cotraining_vad_report.json",
        help="Output JSON diagnostics report path.",
    )
    parser.add_argument("--n-iters", type=int, default=2, help="Number of Co-Training iterations.")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of StratifiedKFold splits.")
    parser.add_argument("--n-estimators", type=int, default=300, help="LightGBM trees per fold.")
    parser.add_argument("--word-max-features", type=int, default=60_000, help="Max word 1-2g TF-IDF features.")
    parser.add_argument("--char-max-features", type=int, default=0, help="Optional char-wb 3-5g TF-IDF features (0=disabled for speed/RAM).")
    parser.add_argument("--alpha-v", type=float, default=0.55, help="Sigmoid slope for Valence.")
    parser.add_argument("--alpha-a", type=float, default=0.55, help="Sigmoid slope for Arousal.")
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="Optional subsample size for quick experiments (None = full 869,896 train rows).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0_all = time.perf_counter()

    train_df, test_df = load_datasets(
        args.train_path,
        args.test_path,
        max_train_rows=args.max_train_rows,
    )

    views = prepare_views(
        train_df,
        test_df,
        word_max_features=args.word_max_features,
        char_max_features=args.char_max_features,
    )

    # Step 0: Initial literature-based proxy y0 + NRC reliability weights
    v0_train, a0_train, med_cov = get_initial_proxy(train_df)
    w_rel_tr = compute_reliability_weight(train_df["nrc_hit_count_log"].to_numpy())
    w_rel_te = compute_reliability_weight(test_df["nrc_hit_count_log"].to_numpy())

    mu_v_cible = float(train_df["nrc_V_mean"].mean())
    mu_a_cible = float(train_df["nrc_A_mean"].mean())

    # Keep only lightweight metadata columns needed for diagnostics & submission, freeing ~2.5 GB RAM
    diag_cols = [
        "source",
        "nrc_hit_count_log",
        "nrc_V_mean",
        "nrc_A_mean",
        "exclamation_present",
        "native_interruption_cue",
        "native_applause_cue",
        "en_positive_frame_density",
        "en_negative_frame_density",
    ]
    train_meta = train_df[diag_cols].copy()
    test_ids_df = test_df[[ID_COL]].copy()
    del train_df, test_df
    gc.collect()

    print("\n[4/6] Running Cross-View Co-Training...")
    print("\n--- Co-Training VALENCE ---")
    v_res = run_cotraining_target(
        target_name="VALENCE",
        X_tr_v1=views["X_tr_v1"],
        X_te_v1=views["X_te_v1"],
        cat_feature_idx=views["cat_feature_idx"],
        X_tr_text_sparse=views["X_tr_text_sparse"],
        X_te_text_sparse=views["X_te_text_sparse"],
        X_tr_glove=views["X_tr_glove"],
        X_te_glove=views["X_te_glove"],
        strat_labels=views["tr_source_code"],
        y0=v0_train,
        w_rel_tr=w_rel_tr,
        w_rel_te=w_rel_te,
        n_iters=args.n_iters,
        n_splits=args.n_splits,
        n_estimators=args.n_estimators,
    )

    print("\n--- Co-Training AROUSAL ---")
    a_res = run_cotraining_target(
        target_name="AROUSAL",
        X_tr_v1=views["X_tr_v1"],
        X_te_v1=views["X_te_v1"],
        cat_feature_idx=views["cat_feature_idx"],
        X_tr_text_sparse=views["X_tr_text_sparse"],
        X_te_text_sparse=views["X_te_text_sparse"],
        X_tr_glove=views["X_tr_glove"],
        X_te_glove=views["X_te_glove"],
        strat_labels=views["tr_source_code"],
        y0=a0_train,
        w_rel_tr=w_rel_tr,
        w_rel_te=w_rel_te,
        n_iters=args.n_iters,
        n_splits=args.n_splits,
        n_estimators=args.n_estimators,
    )

    # Final sigmoid calibration in ]0, 1[ anchored on TRAIN target means
    v_oof_cal = sigmoid_calibrate(v_res["oof_z"], target_mean=mu_v_cible, alpha=args.alpha_v)
    a_oof_cal = sigmoid_calibrate(a_res["oof_z"], target_mean=mu_a_cible, alpha=args.alpha_a)
    v_final = sigmoid_calibrate(v_res["test_z"], target_mean=mu_v_cible, alpha=args.alpha_v)
    a_final = sigmoid_calibrate(a_res["test_z"], target_mean=mu_a_cible, alpha=args.alpha_a)

    diagnostics = run_unsupervised_diagnostics(train_meta, v_res, a_res, v_oof_cal, a_oof_cal)

    # Compare against Method 3 sigmoid baseline if present
    m3_path = args.output_path.parent / "y_test_method3_sigmoid.csv"
    m3_cmp: dict[str, float] = {}
    if m3_path.exists():
        m3_df = pd.read_csv(m3_path)
        if len(m3_df) == len(v_final):
            r_v_m3 = float(np.corrcoef(v_final, m3_df[VALENCE_COL].to_numpy())[0, 1])
            r_a_m3 = float(np.corrcoef(a_final, m3_df[AROUSAL_COL].to_numpy())[0, 1])
            m3_cmp = {
                "corr_V_with_method3_sigmoid": round(r_v_m3, 4),
                "corr_A_with_method3_sigmoid": round(r_a_m3, 4),
            }
            print(
                f"      Comparison vs Method 3 Sigmoid (TEST): "
                f"r(V)={r_v_m3:.4f} | r(A)={r_a_m3:.4f}"
            )

    print(f"\n[6/6] Writing & validating submission -> {args.output_path}")
    sub = fill_y_test_copy(
        template_path=args.template_path,
        df_test=test_ids_df,
        v_pred=v_final,
        a_pred=a_final,
        output_path=args.output_path,
        calibration="sigmoid",
    )
    print(f"      Submission PASSED all validation checks! Shape={sub.shape}")
    print(sub[[VALENCE_COL, AROUSAL_COL]].describe().to_string())

    # Save structured report JSON
    report = {
        "n_train": int(len(train_meta)),
        "n_test": int(len(test_ids_df)),
        "median_nrc_word_coverage": med_cov,
        "mu_v_cible": mu_v_cible,
        "mu_a_cible": mu_a_cible,
        "alpha_v": args.alpha_v,
        "alpha_a": args.alpha_a,
        "n_iters": args.n_iters,
        "n_splits": args.n_splits,
        "n_estimators": args.n_estimators,
        "word_max_features": args.word_max_features,
        "char_max_features": args.char_max_features,
        "valence": {
            "ridge_alpha": v_res["ridge_alpha"],
            "test_corr_views": round(float(v_res["test_corr_views"]), 4),
            "history": v_res["history"],
            "test_mean": round(float(v_final.mean()), 5),
            "test_std": round(float(v_final.std()), 5),
            "test_min": round(float(v_final.min()), 5),
            "test_max": round(float(v_final.max()), 5),
        },
        "arousal": {
            "ridge_alpha": a_res["ridge_alpha"],
            "test_corr_views": round(float(a_res["test_corr_views"]), 4),
            "history": a_res["history"],
            "test_mean": round(float(a_final.mean()), 5),
            "test_std": round(float(a_final.std()), 5),
            "test_min": round(float(a_final.min()), 5),
            "test_max": round(float(a_final.max()), 5),
        },
        "diagnostics": diagnostics,
        "method3_comparison": m3_cmp,
        "total_seconds": round(time.perf_counter() - t0_all, 1),
    }
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    args.report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"      Saved diagnostics report -> {args.report_path}")
    print(f"\nCompleted full Co-Training pipeline in {time.perf_counter() - t0_all:.1f}s.")


if __name__ == "__main__":
    main()
