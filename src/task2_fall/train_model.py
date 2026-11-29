"""Step 3: CPU-only multi-target model predicting fallacies, heat, and audience reaction.

Trains and compares lightweight CPU models on ``sample_x_test_enriched_outcomes.csv`` to
predict:
  - ``fallacieux`` (binary)
  - 12 boolean fallacy type indicators (``fallacy_*``)
  - ``heat`` (``est_A - est_V``, continuous regression)
  - ``audience_reaction_score`` (within-parliament standardized reaction score, continuous)

Strict anti-leakage guarantees:
  - Excludes all target columns, ``est_A``, ``est_V``, ``suspected_fallacieux_text``,
    and all derived outcome columns from the training features.
  - Excludes the audience-reaction constituent cues and proxy (``interruption_cue_present``,
    ``native_applause_cue``, ``native_laughter_cue``, ``native_interruption_cue``,
    ``native_bracketed_stage_density``, ``native_square_bracket_density``,
    ``parenthesis_density``) and strips bracketed stage directions from ``clean_text``
    before TF-IDF vectorization.
  - Fits all imputers, scalers, encoders, TF-IDF, and SVD strictly inside the training
    split (never on validation or test data).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import time
from typing import Any
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from .add_outcomes import (
        AUDIENCE_REACTION_COLS,
        DEFAULT_OUTPUT as DEFAULT_OUTCOMES_CSV,
        REPO_ROOT,
        add_outcome_columns,
    )
    from .download_dataset import DEFAULT_DEST as DEFAULT_ENRICHED_CSV, ensure_enriched_dataset
except ImportError:
    from add_outcomes import (
        AUDIENCE_REACTION_COLS,
        DEFAULT_OUTPUT as DEFAULT_OUTCOMES_CSV,
        REPO_ROOT,
        add_outcome_columns,
    )
    from download_dataset import DEFAULT_DEST as DEFAULT_ENRICHED_CSV, ensure_enriched_dataset

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")

ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
DEFAULT_MODEL_PATH = ARTIFACTS_DIR / "task2_model.joblib"
DEFAULT_REPORT_PATH = ARTIFACTS_DIR / "evaluation_report.json"

PARLIAMENT_COL = "source"
TEXT_COL = "clean_text"

PRIMARY_FALLACY_TARGET = "fallacieux"
CORE_FALLACY_TYPES: tuple[str, ...] = (
    "fallacy_ad_hominem",
    "fallacy_appel_autorite",
    "fallacy_appel_emotion",
    "fallacy_fausse_cause",
    "fallacy_slogan",
    "fallacy_pente_glissante",
)
EXTENDED_FALLACY_TYPES: tuple[str, ...] = (
    "fallacy_homme_de_paille",
    "fallacy_faux_dilemme",
    "fallacy_generalisation_hative",
    "fallacy_tu_quoque",
    "fallacy_appel_popularite",
    "fallacy_autre",
)
FALLACY_TYPE_TARGETS: tuple[str, ...] = CORE_FALLACY_TYPES + EXTENDED_FALLACY_TYPES
BINARY_TARGETS: tuple[str, ...] = (PRIMARY_FALLACY_TARGET,) + FALLACY_TYPE_TARGETS
REGRESSION_TARGETS: tuple[str, ...] = ("heat", "audience_reaction_score")

# Columns strictly excluded from numeric tabular features to prevent any leakage.
FORBIDDEN_FEATURE_COLS: frozenset[str] = frozenset(
    {
        # Identifiers / raw metadata handled separately or dropped
        "id",
        "date",
        TEXT_COL,
        PARLIAMENT_COL,
        # Emotion estimates & heat outcomes
        "est_V",
        "est_A",
        "heat",
        "heat_z",
        # Audience reaction outcomes & all constituent / 0.99-proxy columns
        "audience_reaction_score",
        "audience_reaction_cues_score",
        "audience_reaction_cue_any",
        "parenthesis_density",
        *AUDIENCE_REACTION_COLS,
        # Fallacy targets & LLM passage text
        "suspected_fallacieux_text",
        *BINARY_TARGETS,
    }
)

_STAGE_BRACKET_RE = re.compile(r"[\(\[][^\(\)\[\]]{1,120}[\)\]]")


def strip_stage_directions(texts: pd.Series) -> pd.Series:
    """Remove short parenthetical/bracketed stage directions before text vectorization."""
    return texts.fillna("").astype(str).map(lambda s: _STAGE_BRACKET_RE.sub(" ", s))


def select_numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return sorted numeric feature columns after excluding all targets and leak columns."""
    numeric_cols = [
        col
        for col in df.columns
        if col not in FORBIDDEN_FEATURE_COLS and pd.api.types.is_numeric_dtype(df[col])
    ]
    # Hard safety check against accidental target or est_A/est_V leakage.
    leaked = set(numeric_cols).intersection(FORBIDDEN_FEATURE_COLS)
    assert not leaked, f"Target/leakage columns detected in feature matrix: {leaked}"
    return numeric_cols


class DualFeaturePreprocessor:
    """Fits strictly on training data and produces two aligned feature views:

    1. ``X_linear``: sparse ``[StandardScaled tabular | OneHot(source) | TF-IDF(clean_text)]``
    2. ``X_tree``: dense ``[Imputed tabular | OneHot(source) | TruncatedSVD(TF-IDF)]``
    """

    def __init__(
        self,
        numeric_cols: list[str],
        *,
        max_tfidf_features: int = 12000,
        svd_components: int = 32,
        random_state: int = 42,
    ) -> None:
        self.numeric_cols = list(numeric_cols)
        self.max_tfidf_features = max_tfidf_features
        self.svd_components = svd_components
        self.random_state = random_state

        self.imputer = SimpleImputer(strategy="median")
        self.scaler = StandardScaler()
        self.source_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        self.tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.95,
            max_features=max_tfidf_features,
            sublinear_tf=True,
            strip_accents="unicode",
            dtype=np.float32,
        )
        self.svd = TruncatedSVD(n_components=svd_components, random_state=random_state)

    def _raw_numeric(self, df: pd.DataFrame) -> np.ndarray:
        frame = df[self.numeric_cols].replace([np.inf, -np.inf], np.nan)
        return frame.to_numpy(dtype=np.float32)

    def fit_transform(self, df: pd.DataFrame) -> tuple[sparse.csr_matrix, np.ndarray]:
        num_imp = self.imputer.fit_transform(self._raw_numeric(df))
        num_scaled = self.scaler.fit_transform(num_imp).astype(np.float32)
        src_ohe = self.source_encoder.fit_transform(df[[PARLIAMENT_COL]].fillna("unknown"))

        clean_texts = strip_stage_directions(df[TEXT_COL])
        tfidf_mat = self.tfidf.fit_transform(clean_texts)
        svd_mat = self.svd.fit_transform(tfidf_mat).astype(np.float32)

        x_linear = sparse.hstack(
            [sparse.csr_matrix(num_scaled), src_ohe, tfidf_mat], format="csr", dtype=np.float32
        )
        x_tree = np.hstack([num_imp.astype(np.float32), src_ohe.toarray().astype(np.float32), svd_mat])
        return x_linear, x_tree

    def transform(self, df: pd.DataFrame) -> tuple[sparse.csr_matrix, np.ndarray]:
        num_imp = self.imputer.transform(self._raw_numeric(df))
        num_scaled = self.scaler.transform(num_imp).astype(np.float32)
        src_ohe = self.source_encoder.transform(df[[PARLIAMENT_COL]].fillna("unknown"))

        clean_texts = strip_stage_directions(df[TEXT_COL])
        tfidf_mat = self.tfidf.transform(clean_texts)
        svd_mat = self.svd.transform(tfidf_mat).astype(np.float32)

        x_linear = sparse.hstack(
            [sparse.csr_matrix(num_scaled), src_ohe, tfidf_mat], format="csr", dtype=np.float32
        )
        x_tree = np.hstack([num_imp.astype(np.float32), src_ohe.toarray().astype(np.float32), svd_mat])
        return x_linear, x_tree

    @property
    def tree_feature_names(self) -> list[str]:
        src_names = self.source_encoder.get_feature_names_out([PARLIAMENT_COL]).tolist()
        svd_names = [f"text_svd_{i:02d}" for i in range(self.svd_components)]
        return self.numeric_cols + src_names + svd_names

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "numeric_cols": self.numeric_cols,
            "max_tfidf_features": self.max_tfidf_features,
            "svd_components": self.svd_components,
            "random_state": self.random_state,
            "imputer": self.imputer,
            "scaler": self.scaler,
            "source_encoder": self.source_encoder,
            "tfidf": self.tfidf,
            "svd": self.svd,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "DualFeaturePreprocessor":
        obj = cls(
            numeric_cols=state["numeric_cols"],
            max_tfidf_features=state["max_tfidf_features"],
            svd_components=state["svd_components"],
            random_state=state["random_state"],
        )
        obj.imputer = state["imputer"]
        obj.scaler = state["scaler"]
        obj.source_encoder = state["source_encoder"]
        obj.tfidf = state["tfidf"]
        obj.svd = state["svd"]
        return obj


def _make_linear_classifier(random_state: int) -> LogisticRegression:
    return LogisticRegression(
        C=0.25,
        class_weight="balanced",
        max_iter=1000,
        solver="lbfgs",
        random_state=random_state,
    )


def _make_lgbm_classifier(random_state: int) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=180,
        learning_rate=0.04,
        max_depth=5,
        num_leaves=15,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        reg_alpha=1.0,
        reg_lambda=10.0,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
        verbosity=-1,
    )


def _make_linear_regressor() -> Ridge:
    return Ridge(alpha=150.0, solver="lsqr", max_iter=1000)


def _make_lgbm_regressor(random_state: int) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=260,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=5.0,
        n_jobs=-1,
        random_state=random_state,
        verbosity=-1,
    )


def _tune_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Pick probability threshold maximizing F1 on out-of-fold probabilities."""
    if y_true.sum() == 0:
        return 0.5
    pos_rate = float(y_true.mean())
    q_low = max(0.0, 1.0 - min(0.5, pos_rate * 8.0))
    candidates = np.unique(
        np.concatenate(
            [
                np.linspace(0.05, 0.90, 86),
                np.quantile(probs, np.linspace(q_low, 0.998, 80)),
            ]
        )
    )
    best_thr = 0.5
    best_f1 = -1.0
    for thr in candidates:
        preds = (probs >= thr).astype(int)
        if preds.sum() == 0:
            continue
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return best_thr


def _classification_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    roc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else float("nan")
    pr = float(average_precision_score(y_true, probs)) if y_true.sum() > 0 else float("nan")
    return {
        "n": int(len(y_true)),
        "positives": int(y_true.sum()),
        "positive_rate": float(y_true.mean()),
        "threshold": float(threshold),
        "roc_auc": roc,
        "pr_auc": pr,
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _regression_metrics(y_true: np.ndarray, preds: np.ndarray) -> dict[str, Any]:
    rho = float(spearmanr(y_true, preds).statistic) if np.std(preds) > 1e-12 else 0.0
    return {
        "n": int(len(y_true)),
        "rmse": float(root_mean_squared_error(y_true, preds)),
        "mae": float(mean_absolute_error(y_true, preds)),
        "r2": float(r2_score(y_true, preds)),
        "spearman": rho,
    }


@dataclass
class TargetModelSpec:
    target: str
    task: str  # "binary" or "regression"
    family: str  # "linear_tfidf", "lgbm_tabular_svd", or "blend"
    threshold: float | None = None
    linear_model: Any = None
    lgbm_model: Any = None


class Task2MultiTargetModel:
    """CPU-only bundle predicting fallacieux, 12 fallacy types, heat, and audience reaction."""

    def __init__(
        self,
        preprocessor: DualFeaturePreprocessor,
        specs: dict[str, TargetModelSpec],
        metadata: dict[str, Any],
    ) -> None:
        self.preprocessor = preprocessor
        self.specs = specs
        self.metadata = metadata

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict all binary fallacy flags/probabilities and continuous outcomes."""
        x_linear, x_tree = self.preprocessor.transform(df)
        out = pd.DataFrame(index=df.index)
        if "id" in df.columns:
            out["id"] = df["id"].values

        for target in BINARY_TARGETS:
            spec = self.specs[target]
            if spec.family == "linear_tfidf":
                prob = spec.linear_model.predict_proba(x_linear)[:, 1]
            elif spec.family == "lgbm_tabular_svd":
                prob = spec.lgbm_model.predict_proba(x_tree)[:, 1]
            else:
                prob = 0.5 * spec.linear_model.predict_proba(x_linear)[:, 1] + 0.5 * spec.lgbm_model.predict_proba(x_tree)[:, 1]
            out[f"pred_{target}_proba"] = prob.astype(np.float32)
            out[f"pred_{target}"] = (prob >= float(spec.threshold)).astype(bool)

        for target in REGRESSION_TARGETS:
            spec = self.specs[target]
            if spec.family == "linear_tfidf":
                pred = spec.linear_model.predict(x_linear)
            elif spec.family == "lgbm_tabular_svd":
                pred = spec.lgbm_model.predict(x_tree)
            else:
                pred = 0.5 * spec.linear_model.predict(x_linear) + 0.5 * spec.lgbm_model.predict(x_tree)
            out[f"pred_{target}"] = pred.astype(np.float32)

        return out

    def save(self, path: Path = DEFAULT_MODEL_PATH) -> Path:
        """Save using only plain dicts and sklearn/LightGBM estimators (entrypoint-independent)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1,
            "preprocessor": self.preprocessor.to_state_dict(),
            "specs": {
                target: {
                    "target": spec.target,
                    "task": spec.task,
                    "family": spec.family,
                    "threshold": spec.threshold,
                    "linear_model": spec.linear_model,
                    "lgbm_model": spec.lgbm_model,
                }
                for target, spec in self.specs.items()
            },
            "metadata": self.metadata,
        }
        joblib.dump(payload, path, compress=3)
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_MODEL_PATH) -> "Task2MultiTargetModel":
        loaded = joblib.load(path)
        if isinstance(loaded, cls):
            return loaded
        preprocessor = DualFeaturePreprocessor.from_state_dict(loaded["preprocessor"])
        specs = {
            target: TargetModelSpec(**spec_dict)
            for target, spec_dict in loaded["specs"].items()
        }
        return cls(preprocessor=preprocessor, specs=specs, metadata=loaded["metadata"])


def _fit_target_models(
    target: str,
    task: str,
    family: str,
    x_linear: sparse.csr_matrix,
    x_tree: np.ndarray,
    y: np.ndarray,
    random_state: int,
    threshold: float | None = None,
) -> TargetModelSpec:
    linear_model = None
    lgbm_model = None
    if task == "binary":
        if family in ("linear_tfidf", "blend"):
            linear_model = _make_linear_classifier(random_state).fit(x_linear, y)
        if family in ("lgbm_tabular_svd", "blend"):
            lgbm_model = _make_lgbm_classifier(random_state).fit(x_tree, y)
    else:
        if family in ("linear_tfidf", "blend"):
            linear_model = _make_linear_regressor().fit(x_linear, y)
        if family in ("lgbm_tabular_svd", "blend"):
            lgbm_model = _make_lgbm_regressor(random_state).fit(x_tree, y)
    return TargetModelSpec(
        target=target,
        task=task,
        family=family,
        threshold=threshold,
        linear_model=linear_model,
        lgbm_model=lgbm_model,
    )


def _load_or_build_dataset(input_path: Path, no_download: bool = False) -> pd.DataFrame:
    if input_path.exists():
        df = pd.read_csv(input_path)
    else:
        if not DEFAULT_ENRICHED_CSV.exists():
            if no_download:
                raise FileNotFoundError(f"Dataset not found: {input_path}")
            ensure_enriched_dataset(dest=DEFAULT_ENRICHED_CSV)
        df = pd.read_csv(DEFAULT_ENRICHED_CSV)

    if "heat" not in df.columns or "audience_reaction_score" not in df.columns:
        df = add_outcome_columns(df)
    return df


def train_and_evaluate(
    df: pd.DataFrame,
    *,
    test_size: float = 0.20,
    n_cv_folds: int = 3,
    random_state: int = 42,
    max_tfidf_features: int = 12000,
    svd_components: int = 32,
) -> tuple[Task2MultiTargetModel, dict[str, Any]]:
    """Run strict OOF CV model selection on dev (80%), refit winners on dev, evaluate on test (20%)."""
    t0 = time.perf_counter()

    # Check missing values in targets and drop invalid rows if any.
    required_targets = list(BINARY_TARGETS) + list(REGRESSION_TARGETS)
    missing_target_rows = int(df[required_targets].isna().any(axis=1).sum())
    if missing_target_rows > 0:
        df = df.dropna(subset=required_targets).reset_index(drop=True)

    numeric_cols = select_numeric_feature_columns(df)
    missing_numeric = int(df[numeric_cols].isna().sum().sum())

    # Stratified split on (parliament, fallacieux) BEFORE any preprocessing.
    strat_key = df[PARLIAMENT_COL].astype(str) + "__" + df[PRIMARY_FALLACY_TARGET].astype(bool).astype(str)
    dev_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=strat_key
    )
    dev_df = dev_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)
    strat_dev = dev_df[PARLIAMENT_COL].astype(str) + "__" + dev_df[PRIMARY_FALLACY_TARGET].astype(bool).astype(str)

    print(
        f"[split] dev={len(dev_df)} ({n_cv_folds}-fold OOF CV), test={len(test_df)} | "
        f"numeric_features={len(numeric_cols)}, missing_numeric={missing_numeric}"
    )

    # Stage 1: fit preprocessors strictly inside each CV fold to compute leak-free OOF predictions.
    skf = StratifiedKFold(n_splits=n_cv_folds, shuffle=True, random_state=random_state)
    oof_lin: dict[str, np.ndarray] = {t: np.zeros(len(dev_df), dtype=np.float64) for t in required_targets}
    oof_gbm: dict[str, np.ndarray] = {t: np.zeros(len(dev_df), dtype=np.float64) for t in required_targets}

    print(f"\n[stage 1] Running {n_cv_folds}-fold stratified OOF CV on dev split...")
    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(dev_df, strat_dev), start=1):
        tr_fold = dev_df.iloc[tr_idx]
        va_fold = dev_df.iloc[va_idx]
        fold_prep = DualFeaturePreprocessor(
            numeric_cols,
            max_tfidf_features=max_tfidf_features,
            svd_components=svd_components,
            random_state=random_state + fold_idx,
        )
        x_tr_lin, x_tr_tree = fold_prep.fit_transform(tr_fold)
        x_va_lin, x_va_tree = fold_prep.transform(va_fold)

        for target in BINARY_TARGETS:
            y_tr = tr_fold[target].astype(bool).astype(int).to_numpy()
            oof_lin[target][va_idx] = _make_linear_classifier(random_state + fold_idx).fit(x_tr_lin, y_tr).predict_proba(x_va_lin)[:, 1]
            oof_gbm[target][va_idx] = _make_lgbm_classifier(random_state + fold_idx).fit(x_tr_tree, y_tr).predict_proba(x_va_tree)[:, 1]

        for target in REGRESSION_TARGETS:
            y_tr = tr_fold[target].astype(float).to_numpy()
            oof_lin[target][va_idx] = _make_linear_regressor().fit(x_tr_lin, y_tr).predict(x_va_lin)
            oof_gbm[target][va_idx] = _make_lgbm_regressor(random_state + fold_idx).fit(x_tr_tree, y_tr).predict(x_va_tree)

        print(f"  [cv] completed fold {fold_idx}/{n_cv_folds}")

    val_comparison: dict[str, Any] = {}
    selected_families: dict[str, str] = {}
    tuned_thresholds: dict[str, float] = {}

    for target in BINARY_TARGETS:
        y_dev = dev_df[target].astype(bool).astype(int).to_numpy()
        prior = np.full(len(y_dev), float(y_dev.mean()), dtype=float)
        base_pr = float(average_precision_score(y_dev, prior)) if y_dev.sum() > 0 else float("nan")

        p_lin = oof_lin[target]
        p_gbm = oof_gbm[target]
        p_blend = 0.5 * p_lin + 0.5 * p_gbm

        thr_lin = _tune_f1_threshold(y_dev, p_lin)
        thr_gbm = _tune_f1_threshold(y_dev, p_gbm)
        thr_blend = _tune_f1_threshold(y_dev, p_blend)

        candidates = {
            "linear_tfidf": (_classification_metrics(y_dev, p_lin, thr_lin), thr_lin),
            "lgbm_tabular_svd": (_classification_metrics(y_dev, p_gbm, thr_gbm), thr_gbm),
            "blend": (_classification_metrics(y_dev, p_blend, thr_blend), thr_blend),
        }
        # Select by OOF PR-AUC (best for imbalanced fallacy labels).
        best_family = max(candidates.keys(), key=lambda name: candidates[name][0]["pr_auc"])
        selected_families[target] = best_family
        tuned_thresholds[target] = candidates[best_family][1]
        val_comparison[target] = {
            "naive_baseline_pr_auc": base_pr,
            "selected_family": best_family,
            **{k: v[0] for k, v in candidates.items()},
        }
        best_m = candidates[best_family][0]
        print(
            f"  [bin] {target:30s} -> {best_family:16s} | "
            f"OOF PR-AUC={best_m['pr_auc']:.3f} (base {base_pr:.3f}) | "
            f"ROC-AUC={best_m['roc_auc']:.3f} | F1={best_m['f1']:.3f} (thr={tuned_thresholds[target]:.2f})"
        )

    for target in REGRESSION_TARGETS:
        y_dev = dev_df[target].astype(float).to_numpy()
        base_pred = np.full(len(y_dev), float(y_dev.mean()), dtype=float)
        base_m = _regression_metrics(y_dev, base_pred)

        p_lin = oof_lin[target]
        p_gbm = oof_gbm[target]
        p_blend = 0.5 * p_lin + 0.5 * p_gbm

        candidates = {
            "linear_tfidf": _regression_metrics(y_dev, p_lin),
            "lgbm_tabular_svd": _regression_metrics(y_dev, p_gbm),
            "blend": _regression_metrics(y_dev, p_blend),
        }
        best_family = min(candidates.keys(), key=lambda name: candidates[name]["rmse"])
        selected_families[target] = best_family
        val_comparison[target] = {
            "naive_baseline": base_m,
            "selected_family": best_family,
            **candidates,
        }
        best_m = candidates[best_family]
        print(
            f"  [reg] {target:30s} -> {best_family:16s} | "
            f"OOF RMSE={best_m['rmse']:.4f} (base {base_m['rmse']:.4f}) | "
            f"R2={best_m['r2']:.4f} | Spearman={best_m['spearman']:.4f}"
        )

    # Stage 2: refit preprocessor and selected winners on dev_df (80%) ONLY.
    print("\n[stage 2] Refitting selected winners on dev split (80%) and evaluating on held-out test (20%)...")
    final_prep = DualFeaturePreprocessor(
        numeric_cols,
        max_tfidf_features=max_tfidf_features,
        svd_components=svd_components,
        random_state=random_state,
    )
    x_dev_lin, x_dev_tree = final_prep.fit_transform(dev_df)

    final_specs: dict[str, TargetModelSpec] = {}
    for target in BINARY_TARGETS:
        y_dev = dev_df[target].astype(bool).astype(int).to_numpy()
        final_specs[target] = _fit_target_models(
            target=target,
            task="binary",
            family=selected_families[target],
            x_linear=x_dev_lin,
            x_tree=x_dev_tree,
            y=y_dev,
            random_state=random_state,
            threshold=tuned_thresholds[target],
        )

    for target in REGRESSION_TARGETS:
        y_dev = dev_df[target].astype(float).to_numpy()
        final_specs[target] = _fit_target_models(
            target=target,
            task="regression",
            family=selected_families[target],
            x_linear=x_dev_lin,
            x_tree=x_dev_tree,
            y=y_dev,
            random_state=random_state,
        )

    metadata = {
        "n_total": int(len(df)),
        "n_dev": int(len(dev_df)),
        "n_cv_folds": int(n_cv_folds),
        "n_test": int(len(test_df)),
        "n_numeric_features": len(numeric_cols),
        "numeric_features": numeric_cols,
        "excluded_features": sorted(FORBIDDEN_FEATURE_COLS),
        "binary_targets": list(BINARY_TARGETS),
        "core_fallacy_types": list(CORE_FALLACY_TYPES),
        "regression_targets": list(REGRESSION_TARGETS),
        "selected_families": selected_families,
        "tuned_thresholds": tuned_thresholds,
    }
    bundle = Task2MultiTargetModel(final_prep, final_specs, metadata)

    # Evaluate once on untouched held-out test split.
    t_inf_start = time.perf_counter()
    test_preds = bundle.predict(test_df)
    inf_seconds = time.perf_counter() - t_inf_start

    test_metrics: dict[str, Any] = {"binary": {}, "regression": {}, "by_parliament": {}}
    print("\n=== Held-out Test Metrics (20% unseen speeches) ===")
    for target in BINARY_TARGETS:
        y_te = test_df[target].astype(bool).astype(int).to_numpy()
        probs = test_preds[f"pred_{target}_proba"].to_numpy()
        m = _classification_metrics(y_te, probs, tuned_thresholds[target])
        m["selected_family"] = selected_families[target]
        test_metrics["binary"][target] = m
        print(
            f"  [bin] {target:30s} ({selected_families[target]:16s}) | "
            f"ROC-AUC={m['roc_auc']:.3f} | PR-AUC={m['pr_auc']:.3f} | "
            f"F1={m['f1']:.3f} (P={m['precision']:.3f}, R={m['recall']:.3f}) | pos={m['positives']}"
        )

    core_macro = {
        k: float(np.mean([test_metrics["binary"][t][k] for t in CORE_FALLACY_TYPES]))
        for k in ("roc_auc", "pr_auc", "f1", "precision", "recall")
    }
    all12_macro = {
        k: float(np.mean([test_metrics["binary"][t][k] for t in FALLACY_TYPE_TARGETS]))
        for k in ("roc_auc", "pr_auc", "f1", "precision", "recall")
    }
    test_metrics["binary_macro_6_core"] = core_macro
    test_metrics["binary_macro_12_types"] = all12_macro
    print(
        f"  [macro 6 core ] ROC-AUC={core_macro['roc_auc']:.3f} | "
        f"PR-AUC={core_macro['pr_auc']:.3f} | F1={core_macro['f1']:.3f}"
    )
    print(
        f"  [macro 12 all ] ROC-AUC={all12_macro['roc_auc']:.3f} | "
        f"PR-AUC={all12_macro['pr_auc']:.3f} | F1={all12_macro['f1']:.3f}"
    )

    for target in REGRESSION_TARGETS:
        y_te = test_df[target].astype(float).to_numpy()
        preds = test_preds[f"pred_{target}"].to_numpy()
        m = _regression_metrics(y_te, preds)
        m["selected_family"] = selected_families[target]
        test_metrics["regression"][target] = m
        print(
            f"  [reg] {target:30s} ({selected_families[target]:16s}) | "
            f"RMSE={m['rmse']:.4f} | MAE={m['mae']:.4f} | R2={m['r2']:.4f} | Spearman={m['spearman']:.4f}"
        )

    # Slice-based error analysis by parliament.
    print("\n=== Slice Evaluation by Parliament (held-out test) ===")
    for parl, grp in test_df.groupby(PARLIAMENT_COL):
        idx = grp.index
        fall_m = _classification_metrics(
            grp[PRIMARY_FALLACY_TARGET].astype(bool).astype(int).to_numpy(),
            test_preds.loc[idx, f"pred_{PRIMARY_FALLACY_TARGET}_proba"].to_numpy(),
            tuned_thresholds[PRIMARY_FALLACY_TARGET],
        )
        heat_m = _regression_metrics(
            grp["heat"].astype(float).to_numpy(),
            test_preds.loc[idx, "pred_heat"].to_numpy(),
        )
        react_m = _regression_metrics(
            grp["audience_reaction_score"].astype(float).to_numpy(),
            test_preds.loc[idx, "pred_audience_reaction_score"].to_numpy(),
        )
        test_metrics["by_parliament"][str(parl)] = {
            "n": int(len(grp)),
            "fallacieux": fall_m,
            "heat": heat_m,
            "audience_reaction_score": react_m,
        }
        print(
            f"  {str(parl):12s} (n={len(grp):4d}) | "
            f"fallacieux ROC-AUC={fall_m['roc_auc']:.3f} F1={fall_m['f1']:.3f} | "
            f"heat R2={heat_m['r2']:.3f} | reaction R2={react_m['r2']:.3f} rho={react_m['spearman']:.3f}"
        )

    # Top feature importances from LightGBM models (where available).
    top_importances: dict[str, list[dict[str, float]]] = {}
    tree_names = final_prep.tree_feature_names
    for target in (PRIMARY_FALLACY_TARGET, "heat", "audience_reaction_score"):
        spec = final_specs[target]
        if spec.lgbm_model is not None:
            imp = spec.lgbm_model.feature_importances_
            order = np.argsort(imp)[::-1][:15]
            top_importances[target] = [
                {"feature": tree_names[i], "importance": int(imp[i])} for i in order
            ]

    report = {
        "metadata": metadata,
        "timing": {
            "total_train_eval_seconds": round(time.perf_counter() - t0, 2),
            "test_inference_seconds": round(inf_seconds, 3),
            "ms_per_speech": round(1000.0 * inf_seconds / max(len(test_df), 1), 3),
        },
        "validation_comparison": val_comparison,
        "test_metrics": test_metrics,
        "top_lgbm_features": top_importances,
    }
    return bundle, report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train CPU-only multi-target model for fallacies, heat, and audience reaction."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_OUTCOMES_CSV,
        help="Input CSV path (falls back to sample_x_test_enriched.csv + outcome computation).",
    )
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH, help="Saved joblib model path.")
    parser.add_argument("--report-out", type=Path, default=DEFAULT_REPORT_PATH, help="Saved JSON report path.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--max-tfidf", type=int, default=12000, help="Max TF-IDF vocabulary size.")
    parser.add_argument("--svd-dim", type=int, default=32, help="TruncatedSVD dimensions for tree models.")
    parser.add_argument("--no-download", action="store_true", help="Disable auto-download if input is missing.")
    parser.add_argument(
        "--predict-csv",
        type=Path,
        default=None,
        help="Optional CSV to score using an already-trained --model-out bundle (skips training).",
    )
    parser.add_argument(
        "--predict-out",
        type=Path,
        default=None,
        help="Output CSV path when using --predict-csv.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.predict_csv is not None:
        model = Task2MultiTargetModel.load(args.model_out)
        df = pd.read_csv(args.predict_csv)
        preds = model.predict(df)
        out_path = args.predict_out or args.predict_csv.with_name(args.predict_csv.stem + "_predictions.csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        preds.to_csv(out_path, index=False)
        print(f"[ok] Wrote predictions ({preds.shape[0]} rows x {preds.shape[1]} cols) to {out_path}")
        return 0

    df = _load_or_build_dataset(args.input, no_download=args.no_download)
    bundle, report = train_and_evaluate(
        df,
        random_state=args.seed,
        max_tfidf_features=args.max_tfidf,
        svd_components=args.svd_dim,
    )

    saved_model = bundle.save(args.model_out)
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    size_mb = saved_model.stat().st_size / 1e6
    print(
        f"\n[ok] Saved model bundle to {saved_model} ({size_mb:.2f} MB) "
        f"in {report['timing']['total_train_eval_seconds']}s "
        f"({report['timing']['ms_per_speech']} ms/speech CPU inference)"
    )
    print(f"[ok] Saved evaluation report to {args.report_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
