# The present code is developed during a contest called "HI!CKATHON"
# organized at the request of HEC Paris and Institut Polytechnique de Paris,
# in the context of the Hi ! PARIS Center.

"""Method 3 Valence & Arousal target builder and calibration utilities.

Implements the lexicon + contextual discourse formulas for raw Valence (V_brut)
and Arousal (A_brut), followed by TRAIN-fitted calibration in either:
  - ``sigmoid`` mode (strictly bounded in ``]0, 1[``)
  - ``linear`` mode (variance-calibrated and clipped to ``[0, 1]``)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

CalibrationMode = Literal["sigmoid", "linear"]

ID_COL = "id"
VALENCE_COL = "valence_chunks_weighted_mean"
AROUSAL_COL = "arousal_chunks_weighted_mean"

REQUIRED_FEATURES: tuple[str, ...] = (
    # Coverage & Valence NRC/contextual/discourse features
    "nrc_word_coverage",
    "nrc_V_mean",
    "nrc_V_median",
    "ctx_negation_scope_positive_fraction",
    "ctx_negation_scope_negative_fraction",
    "en_cooperation_density",
    "en_confrontation_density",
    "en_positive_frame_density",
    "en_negative_frame_density",
    "en_thanks_density",
    # Arousal NRC/contextual/discourse features
    "nrc_A_mean",
    "nrc_A_q90",
    "ctx_high_arousal_fraction",
    "ctx_lexical_emotional_magnitude_mean",
    "ctx_intensifier_scope_magnitude_mean",
    "en_intensifier_density",
    "ctx_before_exclamation_arousal_mean",
    "native_interruption_cue",
)


@dataclass(frozen=True)
class Method3Config:
    """Hyperparameters for Method 3 Valence/Arousal scoring and calibration."""

    alpha_v: float = 0.55
    alpha_a: float = 0.55
    sigma_v_cible: float = 0.14
    sigma_a_cible: float = 0.12
    w_cov_min: float = 0.5
    w_cov_max: float = 1.2
    eps: float = 1e-6


@dataclass(frozen=True)
class Method3CalibrationStats:
    """Reference statistics fitted strictly on the TRAIN dataset."""

    n_train: int
    median_nrc_word_coverage: float
    mu_v_train: float
    sigma_v_train: float
    mu_v_cible: float
    mu_a_train: float
    sigma_a_train: float
    mu_a_cible: float

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out_path


def _check_required_columns(df: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED_FEATURES if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required feature columns: {missing}")


def _col_f64(df: pd.DataFrame, col: str) -> np.ndarray:
    arr = df[col].to_numpy(dtype=np.float64, copy=False)
    if not np.isfinite(arr).all():
        n_bad = int((~np.isfinite(arr)).sum())
        raise ValueError(f"Column '{col}' contains {n_bad} NaN/Inf values.")
    return arr


def _sigmoid(x: np.ndarray) -> np.ndarray:
    # Clip logits moderately to avoid float64 overflow while preserving strict ]0, 1[.
    return 1.0 / (1.0 + np.exp(-np.clip(x, -35.0, 35.0)))


def load_required_features(
    path: str | Path,
    include_id: bool = True,
) -> pd.DataFrame:
    """Load only the columns needed for Method 3 from a Parquet or CSV file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    cols = ([ID_COL] if include_id else []) + list(REQUIRED_FEATURES)
    suffix = file_path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(file_path, columns=cols)
    if suffix == ".csv":
        return pd.read_csv(file_path, usecols=cols)
    raise ValueError(f"Unsupported file format '{suffix}' for {file_path}")


class Method3TargetBuilder:
    """Computes and calibrates Method 3 Valence and Arousal targets."""

    def __init__(self, config: Method3Config | None = None) -> None:
        self.config = config or Method3Config()
        self.stats_: Method3CalibrationStats | None = None

    def _compute_raw_with_median(
        self,
        df: pd.DataFrame,
        median_nrc_cov: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        _check_required_columns(df)
        cfg = self.config

        # Coverage weight: w_cov = clip(nrc_word_coverage / (median + 1e-6), 0.5, 1.2)
        nrc_cov = _col_f64(df, "nrc_word_coverage")
        w_cov = np.clip(
            nrc_cov / (median_nrc_cov + cfg.eps),
            cfg.w_cov_min,
            cfg.w_cov_max,
        )

        # 1. Raw Valence (V_brut)
        v_brut = (
            0.5
            + w_cov
            * (
                (0.65 * _col_f64(df, "nrc_V_mean") + 0.35 * _col_f64(df, "nrc_V_median"))
                - 0.5
            )
            - 0.25
            * (
                _col_f64(df, "ctx_negation_scope_positive_fraction")
                - _col_f64(df, "ctx_negation_scope_negative_fraction")
            )
            + 0.12
            * (
                _col_f64(df, "en_cooperation_density")
                - _col_f64(df, "en_confrontation_density")
            )
            + 0.08
            * (
                _col_f64(df, "en_positive_frame_density")
                - _col_f64(df, "en_negative_frame_density")
            )
            + 0.05 * _col_f64(df, "en_thanks_density")
        )

        # 2. Raw Arousal (A_brut)
        a_brut = (
            0.50 * _col_f64(df, "nrc_A_mean")
            + 0.25 * _col_f64(df, "nrc_A_q90")
            + 0.15 * _col_f64(df, "ctx_high_arousal_fraction")
            + 0.20 * _col_f64(df, "ctx_lexical_emotional_magnitude_mean")
            + 0.15 * _col_f64(df, "ctx_intensifier_scope_magnitude_mean")
            + 0.10 * _col_f64(df, "en_intensifier_density")
            + 0.10 * (_col_f64(df, "ctx_before_exclamation_arousal_mean") - 0.5)
            + 0.05 * _col_f64(df, "native_interruption_cue")
        )

        return v_brut, a_brut

    def fit(self, df_train: pd.DataFrame) -> Method3TargetBuilder:
        """Fit coverage median, raw-score moments, and NRC target means on TRAIN."""
        _check_required_columns(df_train)
        median_cov = float(np.median(_col_f64(df_train, "nrc_word_coverage")))
        v_brut, a_brut = self._compute_raw_with_median(df_train, median_cov)

        mu_v_train = float(np.mean(v_brut))
        sigma_v_train = float(np.std(v_brut))
        mu_v_cible = float(np.mean(_col_f64(df_train, "nrc_V_mean")))

        mu_a_train = float(np.mean(a_brut))
        sigma_a_train = float(np.std(a_brut))
        mu_a_cible = float(np.mean(_col_f64(df_train, "nrc_A_mean")))

        if sigma_v_train <= 0.0 or sigma_a_train <= 0.0:
            raise ValueError(
                f"Degenerate training std: sigma_v={sigma_v_train}, sigma_a={sigma_a_train}"
            )
        if not (0.0 < mu_v_cible < 1.0) or not (0.0 < mu_a_cible < 1.0):
            raise ValueError(
                f"Target means must lie in ]0, 1[: mu_v_cible={mu_v_cible}, mu_a_cible={mu_a_cible}"
            )

        self.stats_ = Method3CalibrationStats(
            n_train=len(df_train),
            median_nrc_word_coverage=median_cov,
            mu_v_train=mu_v_train,
            sigma_v_train=sigma_v_train,
            mu_v_cible=mu_v_cible,
            mu_a_train=mu_a_train,
            sigma_a_train=sigma_a_train,
            mu_a_cible=mu_a_cible,
        )
        return self

    def compute_raw(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Compute raw (V_brut, A_brut) using the TRAIN-fitted coverage median."""
        if self.stats_ is None:
            raise RuntimeError("Method3TargetBuilder must be fitted before calling compute_raw().")
        return self._compute_raw_with_median(df, self.stats_.median_nrc_word_coverage)

    def calibrate(
        self,
        v_brut: np.ndarray,
        a_brut: np.ndarray,
        calibration: CalibrationMode = "sigmoid",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Calibrate raw scores into final Valence and Arousal targets."""
        if self.stats_ is None:
            raise RuntimeError("Method3TargetBuilder must be fitted before calling calibrate().")

        st = self.stats_
        cfg = self.config

        z_v = (v_brut - st.mu_v_train) / st.sigma_v_train
        z_a = (a_brut - st.mu_a_train) / st.sigma_a_train

        if calibration == "sigmoid":
            logit_v_cible = np.log(st.mu_v_cible / (1.0 - st.mu_v_cible))
            logit_a_cible = np.log(st.mu_a_cible / (1.0 - st.mu_a_cible))
            v_final = _sigmoid(logit_v_cible + cfg.alpha_v * z_v)
            a_final = _sigmoid(logit_a_cible + cfg.alpha_a * z_a)
            return v_final, a_final

        if calibration == "linear":
            v_final = np.clip(st.mu_v_cible + z_v * cfg.sigma_v_cible, 0.0, 1.0)
            a_final = np.clip(st.mu_a_cible + z_a * cfg.sigma_a_cible, 0.0, 1.0)
            return v_final, a_final

        raise ValueError(f"Unknown calibration mode '{calibration}'. Use 'sigmoid' or 'linear'.")

    def transform(
        self,
        df: pd.DataFrame,
        calibration: CalibrationMode = "sigmoid",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute calibrated (V_final, A_final) for a dataframe."""
        v_brut, a_brut = self.compute_raw(df)
        return self.calibrate(v_brut, a_brut, calibration=calibration)

    def fit_transform(
        self,
        df_train: pd.DataFrame,
        calibration: CalibrationMode = "sigmoid",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fit on TRAIN and return calibrated (V_final, A_final) for TRAIN."""
        self.fit(df_train)
        return self.transform(df_train, calibration=calibration)


def validate_submission(
    sub_df: pd.DataFrame,
    template_df: pd.DataFrame,
    calibration: CalibrationMode = "sigmoid",
) -> None:
    """Validate that a filled submission dataframe matches y_test_zero.csv exactly."""
    if list(sub_df.columns) != list(template_df.columns):
        raise AssertionError(
            f"Columns mismatch: got {list(sub_df.columns)}, expected {list(template_df.columns)}"
        )
    if len(sub_df) != len(template_df):
        raise AssertionError(
            f"Row count mismatch: got {len(sub_df)}, expected {len(template_df)}"
        )
    if not np.array_equal(sub_df[ID_COL].to_numpy(), template_df[ID_COL].to_numpy()):
        raise AssertionError("ID column values or ordering do not match y_test_zero.csv!")

    for col in (VALENCE_COL, AROUSAL_COL):
        vals = sub_df[col].to_numpy(dtype=np.float64)
        if not np.isfinite(vals).all():
            raise AssertionError(f"Non-finite values (NaN/Inf) found in '{col}'!")
        if float(vals.std()) <= 1e-4:
            raise AssertionError(f"Degenerate constant predictions in '{col}'!")
        if calibration == "sigmoid":
            if not (float(vals.min()) > 0.0 and float(vals.max()) < 1.0):
                raise AssertionError(
                    f"Sigmoid target '{col}' outside open interval ]0, 1[: "
                    f"[{vals.min()}, {vals.max()}]"
                )
        else:
            if not (float(vals.min()) >= 0.0 and float(vals.max()) <= 1.0):
                raise AssertionError(
                    f"Linear target '{col}' outside [0, 1]: [{vals.min()}, {vals.max()}]"
                )


def fill_y_test_copy(
    template_path: str | Path,
    df_test: pd.DataFrame,
    v_pred: np.ndarray,
    a_pred: np.ndarray,
    output_path: str | Path,
    calibration: CalibrationMode = "sigmoid",
) -> pd.DataFrame:
    """Copy y_test_zero.csv, fill valence/arousal aligned by id, validate, and save."""
    template_path = Path(template_path)
    output_path = Path(output_path)
    if output_path.resolve() == template_path.resolve():
        raise ValueError("Refusing to overwrite template y_test_zero.csv in place.")

    template_df = pd.read_csv(template_path)
    if len(df_test) != len(v_pred) or len(df_test) != len(a_pred):
        raise ValueError("Prediction lengths do not match df_test length.")

    out_df = template_df.copy()

    # Fast path when IDs are already identically ordered; safe alignment fallback otherwise.
    test_ids = df_test[ID_COL].to_numpy()
    template_ids = template_df[ID_COL].to_numpy()
    if np.array_equal(test_ids, template_ids):
        out_df[VALENCE_COL] = np.asarray(v_pred, dtype=np.float64)
        out_df[AROUSAL_COL] = np.asarray(a_pred, dtype=np.float64)
    else:
        pred_map = pd.DataFrame(
            {
                ID_COL: test_ids,
                VALENCE_COL: np.asarray(v_pred, dtype=np.float64),
                AROUSAL_COL: np.asarray(a_pred, dtype=np.float64),
            }
        )
        merged = template_df[[ID_COL]].merge(pred_map, on=ID_COL, how="left", validate="one_to_one")
        out_df[VALENCE_COL] = merged[VALENCE_COL].to_numpy(dtype=np.float64)
        out_df[AROUSAL_COL] = merged[AROUSAL_COL].to_numpy(dtype=np.float64)

    validate_submission(out_df, template_df, calibration=calibration)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    return out_df
