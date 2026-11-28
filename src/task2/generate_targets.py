# The present code is developed during a contest called "HI!CKATHON"
# organized at the request of HEC Paris and Institut Polytechnique de Paris,
# in the context of the Hi ! PARIS Center.

"""CLI entrypoint to compute Method 3 Valence & Arousal targets and fill copies of y_test_zero.csv.

Usage:
    python -m src.task2.generate_targets
    python -m src.task2.generate_targets --calibration sigmoid
    python -m src.task2.generate_targets --calibration linear
    python -m src.task2.generate_targets --calibration both --save-train-targets
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .target_builder import (
    AROUSAL_COL,
    ID_COL,
    VALENCE_COL,
    CalibrationMode,
    Method3Config,
    Method3TargetBuilder,
    fill_y_test_copy,
    load_required_features,
)


def resolve_project_root() -> Path:
    """Locate the HICKATHON workspace root containing dataset/."""
    here = Path(__file__).resolve()
    for candidate in (here.parents[2], Path.cwd().resolve()):
        if (candidate / "dataset").is_dir():
            return candidate
    raise FileNotFoundError("Could not locate workspace root containing dataset/.")


def resolve_default_train_path(dataset_dir: Path) -> Path:
    """Prefer fast x_train_final.parquet when available, else x_train_final.csv."""
    parquet_path = dataset_dir / "x_train_final.parquet"
    if parquet_path.exists():
        return parquet_path
    return dataset_dir / "x_train_final.csv"


def _describe_array(name: str, arr: np.ndarray) -> str:
    q01, q50, q99 = np.quantile(arr, [0.01, 0.50, 0.99])
    return (
        f"{name:<28s} | mean={arr.mean():.5f} std={arr.std():.5f} "
        f"min={arr.min():.5f} q01={q01:.5f} med={q50:.5f} q99={q99:.5f} max={arr.max():.5f}"
    )


def parse_args() -> argparse.Namespace:
    root = resolve_project_root()
    dataset_dir = root / "dataset"

    parser = argparse.ArgumentParser(
        description="Build Method 3 Valence & Arousal targets and fill copies of y_test_zero.csv."
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=resolve_default_train_path(dataset_dir),
        help="Path to x_train_final.parquet or x_train_final.csv (used to fit calibration stats).",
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
        help="Path to y_test_zero.csv template (never overwritten).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=dataset_dir,
        help="Directory where filled y_test CSV copy/copies will be written.",
    )
    parser.add_argument(
        "--calibration",
        choices=("sigmoid", "linear", "both"),
        default="both",
        help="Calibration formula to apply: 'sigmoid', 'linear', or 'both' (default).",
    )
    parser.add_argument(
        "--save-train-targets",
        action="store_true",
        help="Also save calibrated TRAIN targets as parquet in output-dir for supervised Task 1 training.",
    )
    parser.add_argument(
        "--stats-path",
        type=Path,
        default=dataset_dir / "method3_calibration_stats.json",
        help="Path to save TRAIN-fitted calibration statistics JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    print(f"[1/4] Loading TRAIN features from: {args.train_path}")
    df_train = load_required_features(args.train_path, include_id=args.save_train_targets)
    print(f"      Loaded {len(df_train):,} train rows in {time.perf_counter() - t0:.2f}s.")

    t1 = time.perf_counter()
    print("[2/4] Fitting Method 3 calibration statistics on TRAIN...")
    builder = Method3TargetBuilder(Method3Config())
    builder.fit(df_train)
    assert builder.stats_ is not None
    st = builder.stats_
    print(
        f"      median(nrc_word_coverage) = {st.median_nrc_word_coverage:.6f}\n"
        f"      Valence: mu_V_train={st.mu_v_train:.6f}, sigma_V_train={st.sigma_v_train:.6f}, "
        f"mu_V_cible={st.mu_v_cible:.6f}\n"
        f"      Arousal: mu_A_train={st.mu_a_train:.6f}, sigma_A_train={st.sigma_a_train:.6f}, "
        f"mu_A_cible={st.mu_a_cible:.6f}"
    )
    st.save_json(args.stats_path)
    print(f"      Saved calibration stats to: {args.stats_path} ({time.perf_counter() - t1:.2f}s)")

    modes: tuple[CalibrationMode, ...] = (
        ("sigmoid", "linear") if args.calibration == "both" else (args.calibration,)
    )

    if args.save_train_targets:
        v_tr_raw, a_tr_raw = builder.compute_raw(df_train)
        for mode in modes:
            v_tr, a_tr = builder.calibrate(v_tr_raw, a_tr_raw, calibration=mode)
            train_out = args.output_dir / f"y_train_method3_{mode}.parquet"
            pd.DataFrame(
                {
                    ID_COL: df_train[ID_COL].to_numpy(),
                    VALENCE_COL: v_tr,
                    AROUSAL_COL: a_tr,
                }
            ).to_parquet(train_out, index=False)
            print(f"      Saved TRAIN targets ({mode}) to: {train_out}")

    # Release train dataframe before reading test CSV
    del df_train

    t2 = time.perf_counter()
    print(f"[3/4] Loading TEST features from: {args.test_path}")
    df_test = load_required_features(args.test_path, include_id=True)
    print(f"      Loaded {len(df_test):,} test rows in {time.perf_counter() - t2:.2f}s.")

    v_test_raw, a_test_raw = builder.compute_raw(df_test)

    print(f"[4/4] Filling validated copies of {args.template_path.name}...")
    for mode in modes:
        v_pred, a_pred = builder.calibrate(v_test_raw, a_test_raw, calibration=mode)
        out_csv = args.output_dir / f"y_test_method3_{mode}.csv"
        out_df = fill_y_test_copy(
            template_path=args.template_path,
            df_test=df_test,
            v_pred=v_pred,
            a_pred=a_pred,
            output_path=out_csv,
            calibration=mode,
        )
        print(f"\n  -> Wrote {out_csv} (shape={out_df.shape}, validation=PASSED)")
        print(f"     {_describe_array('valence (' + mode + ')', out_df[VALENCE_COL].to_numpy())}")
        print(f"     {_describe_array('arousal (' + mode + ')', out_df[AROUSAL_COL].to_numpy())}")

    print(f"\nDone in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
