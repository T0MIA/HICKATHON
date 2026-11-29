"""Step 2 (Measure): compute emotional heat and audience-reaction score columns.

Adds the two Task 2 outcome constructs defined in the White Book:
  - ``heat``: ``est_A - est_V`` (raw Task 1 emotional heat: high arousal, low valence)
  - ``heat_z``: ``z(est_A) - z(est_V)`` (standardized arousal minus standardized valence)
  - ``audience_reaction_score``: within-parliament standardized composite of audience
    reaction cues (interruption, applause, laughter) and bracketed stage directions
  - ``audience_reaction_cues_score``: within-parliament standardized composite of the
    explicit interruption/applause/laughter cues only
  - ``audience_reaction_cue_any``: binary indicator (0/1) that at least one explicit
    interruption, applause, or laughter cue is present
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

try:
    from .download_dataset import DEFAULT_DEST, REPO_ROOT, ensure_enriched_dataset
except ImportError:
    from download_dataset import DEFAULT_DEST, REPO_ROOT, ensure_enriched_dataset

DEFAULT_INPUT = DEFAULT_DEST
DEFAULT_OUTPUT = REPO_ROOT / "dataset" / "sample_x_test_enriched_outcomes.csv"

PARLIAMENT_COL = "source"
VALENCE_COL = "est_V"
AROUSAL_COL = "est_A"

# Explicit binary audience-reaction cues (interruptions, protests, applause, laughter).
EXPLICIT_REACTION_CUE_COLS: tuple[str, ...] = (
    "interruption_cue_present",
    "native_applause_cue",
    "native_laughter_cue",
    "native_interruption_cue",
)

# Continuous bracketed stage-direction density features.
STAGE_DIRECTION_COLS: tuple[str, ...] = (
    "native_bracketed_stage_density",
    "native_square_bracket_density",
)

# Full White Book audience-reaction feature set.
AUDIENCE_REACTION_COLS: tuple[str, ...] = EXPLICIT_REACTION_CUE_COLS + STAGE_DIRECTION_COLS


def _zscore_series(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").astype(float)
    std = float(values.std(ddof=0))
    if not np.isfinite(std) or std <= 1e-12:
        return pd.Series(0.0, index=series.index, dtype=float)
    return (values - float(values.mean())) / std


def _within_parliament_composite(
    df: pd.DataFrame,
    feature_cols: tuple[str, ...],
    *,
    parliament_col: str = PARLIAMENT_COL,
    continuous_cols: tuple[str, ...] = STAGE_DIRECTION_COLS,
    winsor_quantile: float = 0.995,
) -> pd.Series:
    """Build a within-parliament standardized composite score across ``feature_cols``.

    For each parliament:
      1. Winsorize positive continuous density features at ``winsor_quantile`` to prevent
         two-word procedural speeches from dominating the scale.
      2. Z-score every feature that exhibits non-zero variance in that parliament.
      3. Average the active feature z-scores and re-standardize the resulting composite
         within the parliament (mean 0, std 1; 0.0 if no feature varies in that chamber).
    """
    result = pd.Series(0.0, index=df.index, dtype=float)
    continuous_set = set(continuous_cols)

    for _, group in df.groupby(parliament_col, sort=False):
        z_parts: list[pd.Series] = []
        for col in feature_cols:
            vals = pd.to_numeric(group[col], errors="coerce").fillna(0.0).astype(float)
            if col in continuous_set and (vals > 0).any():
                upper = float(vals.quantile(winsor_quantile))
                if upper > float(vals.min()):
                    vals = vals.clip(upper=upper)
            std = float(vals.std(ddof=0))
            if np.isfinite(std) and std > 1e-12:
                z_parts.append((vals - float(vals.mean())) / std)

        if not z_parts:
            result.loc[group.index] = 0.0
            continue

        raw_composite = pd.concat(z_parts, axis=1).mean(axis=1)
        result.loc[group.index] = _zscore_series(raw_composite)

    return result


def add_outcome_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with emotional heat and audience-reaction outcome columns."""
    required = {PARLIAMENT_COL, VALENCE_COL, AROUSAL_COL, *AUDIENCE_REACTION_COLS}
    missing = sorted(required - set(df.columns))
    if missing:
        raise KeyError(f"Missing required columns in dataset: {missing}")

    out = df.copy()

    # 1. Emotional heat: high arousal, low valence.
    est_a = pd.to_numeric(out[AROUSAL_COL], errors="coerce").astype(float)
    est_v = pd.to_numeric(out[VALENCE_COL], errors="coerce").astype(float)
    out["heat"] = est_a - est_v
    out["heat_z"] = _zscore_series(est_a) - _zscore_series(est_v)

    # 2. Audience-reaction outcomes (standardized within each parliament).
    explicit_matrix = out[list(EXPLICIT_REACTION_CUE_COLS)].apply(
        pd.to_numeric, errors="coerce"
    ).fillna(0.0)
    out["audience_reaction_cue_any"] = (explicit_matrix.gt(0).any(axis=1)).astype(int)

    out["audience_reaction_cues_score"] = _within_parliament_composite(
        out,
        EXPLICIT_REACTION_CUE_COLS,
        continuous_cols=(),
    )
    out["audience_reaction_score"] = _within_parliament_composite(
        out,
        AUDIENCE_REACTION_COLS,
        continuous_cols=STAGE_DIRECTION_COLS,
    )

    return out


def print_summary(df: pd.DataFrame) -> None:
    outcome_cols = [
        "heat",
        "heat_z",
        "audience_reaction_score",
        "audience_reaction_cues_score",
        "audience_reaction_cue_any",
    ]
    print("\n=== Outcome columns summary (overall) ===")
    print(df[outcome_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(4))

    print("\n=== Outcome means and stds by parliament ===")
    summary_by_parl = df.groupby(PARLIAMENT_COL)[
        ["heat", "audience_reaction_score", "audience_reaction_cues_score", "audience_reaction_cue_any"]
    ].agg(["mean", "std"])
    print(summary_by_parl.round(4))

    if "fallacieux" in df.columns:
        print("\n=== Outcomes by fallacieux flag ===")
        print(
            df.groupby("fallacieux")[
                ["heat", "heat_z", "audience_reaction_score", "audience_reaction_cues_score", "audience_reaction_cue_any"]
            ]
            .agg(["count", "mean"])
            .round(4)
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Add emotional heat (est_A - est_V) and audience_reaction_score columns."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input enriched CSV path.")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output CSV path (ignored if --in-place is set).",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite the input CSV directly with the added columns.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not attempt to download the input CSV from GitHub Release if missing.",
    )
    parser.add_argument("--repo", default="T0MIA/HICKATHON", help="GitHub repo for auto-download.")
    parser.add_argument("--tag", default=None, help="Optional release tag for auto-download.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_path: Path = args.input
    output_path: Path = input_path if args.in_place else args.output

    if not input_path.exists():
        if args.no_download:
            print(f"[error] Input file not found: {input_path}", file=sys.stderr)
            return 1
        ensure_enriched_dataset(dest=input_path, repo=args.repo, tag=args.tag)

    print(f"[load] Reading {input_path} ...")
    df = pd.read_csv(input_path)
    print(f"[load] Loaded shape={df.shape}")

    enriched = add_outcome_columns(df)
    print_summary(enriched)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(output_path, index=False)
    print(f"\n[ok] Saved {enriched.shape[0]} rows x {enriched.shape[1]} cols to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
