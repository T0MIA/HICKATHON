"""Fit unsupervised candidate valence and arousal factors for HFactory."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis

# Signed anchor directions orient the fitted factor; they are not regression weights.
"""
FEATURES = {
    "valence": ["nrc_V_mean", "nrc_V_fraction_above_060", "nrc_V_fraction_below_040",
                "native_positive_frame_density", "native_negative_frame_density",
                "en_cooperation_density", "en_confrontation_density"],
    "arousal": ["nrc_A_mean", "ctx_high_arousal_fraction", "nrc_A_fraction_below_040",
                "exclamation_density", "en_intensifier_density", "en_downtoner_density"],
}
"""
FEATURES = {
    "valence": ["nrc_V_mean", "nrc_V_median", "ctx_negation_scope_positive_fraction","ctx_negation_scope_negative_fraction", "nrc_word_coverage",
                "en_positive_frame_density","en_negative_frame_density","en_thanks_density", "nrc_V_fraction_above_060", "nrc_V_fraction_below_040"],
    "arousal": ["nrc_A_mean", "nrc_A_q90", "ctx_high_arousal_fraction","ctx_lexical_emotional_magnitude_mean", "ctx_intensifier_scope_magnitude_mean","en_intensifier_density", "ctx_before_exclamation_arousal_mean","native_interruption_cue", "nrc_A_fraction_below_040"]
}
ANCHORS = {
    "valence": ("nrc_V_fraction_above_060", "nrc_V_fraction_below_040"),
    "arousal": ("ctx_high_arousal_fraction", "nrc_A_fraction_below_040"),
}
DIAGNOSTICS = ["log_n_words", "nrc_word_coverage"]
META = ["id", "source", *DIAGNOSTICS]
COLS = META + FEATURES["valence"] + FEATURES["arousal"]


class EmotionFactor:
    def __init__(self, axis):
        self.axis = axis

    def standardize(self, frame):
        values = frame[self.cols].replace([np.inf, -np.inf], np.nan)
        return (values.fillna(self.medians).clip(upper=self.upper, axis=1)
                - self.means) / self.sds

    def fit(self, frame):
        self.cols = FEATURES[self.axis]
        x = frame[self.cols].replace([np.inf, -np.inf], np.nan)
        self.medians = x.median()
        # Cap unusual positive densities; keep rare nonconstant features.
        self.upper = x.quantile(.995)
        self.upper = self.upper.where(self.upper > x.min(), x.max())
        x = x.fillna(self.medians).clip(upper=self.upper, axis=1)
        self.means, self.sds = x.mean(), x.std(ddof=0)
        self.cols = self.sds[self.sds.gt(1e-9)].index.tolist()
        positive, negative = ANCHORS[self.axis]
        if not {positive, negative}.issubset(self.cols):
            raise ValueError(f"Missing variation in {self.axis} anchors.")
        self.medians, self.upper, self.means, self.sds = (
            series[self.cols] for series in (self.medians, self.upper, self.means, self.sds)
        )
        z = self.standardize(frame)
        self.model = FactorAnalysis(n_components=1, svd_method="lapack", max_iter=2000, tol=1e-5 * len(z))
        raw = self.model.fit_transform(z)[:, 0]
        weights = pd.Series(self.model.components_[0], index=self.cols)
        direction = weights[positive] - weights[negative]
        if abs(direction) < 1e-6 or raw.std() < 1e-8:
            raise ValueError(f"No identifiable orientation for {self.axis}.")
        self.sign = np.sign(direction)
        self.center, self.spread = raw.mean(), raw.std()
        print(f"\n{self.axis} signed loadings:")
        print((weights * self.sign).round(3).to_string())
        print("Training iterations:", self.model.n_iter_)
        if weights[positive] * weights[negative] >= 0:
            print("CAUTION: high and low anchors load in the same direction.")
        return self

    def score(self, frame):
        raw = self.model.transform(self.standardize(frame))[:, 0]
        return self.sign * (raw - self.center) / self.spread


def read(path, chunksize=None):
    return pd.read_csv(path, usecols=COLS, chunksize=chunksize,
                       dtype={col: "float32" for col in COLS if col not in ["id", "source"]})


def diagnostics(frame, factors):
    meta = frame[META].copy()
    for axis, factor in factors.items():
        meta[axis] = factor.score(frame)
    print("\nMean standardized scores by chamber:")
    print(meta.groupby("source")[list(factors)].mean().round(3))
    print("\nSpearman correlations (check for length and coverage effects):")
    print(meta[[*factors, *DIAGNOSTICS]].corr(method="spearman")
          .loc[list(factors)].round(3))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pilot", "full"])
    parser.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "dataset")
    args = parser.parse_args()
    pilot = args.mode == "pilot"
    train = read(args.data / ("sample_x_test.csv" if pilot else "x_train_final.csv"))
    # Bound the fitting cost while preserving an equal contribution from each chamber.
    rng = np.random.default_rng(42)
    fit_rows, check_rows = [], []
    for indices in train.groupby("source").indices.values():
        shuffled = rng.permutation(indices)
        n = min(25000, int(.8 * len(indices)))
        fit_rows.extend(shuffled[:n])
        check_rows.extend(shuffled[n:n + 5000])
    fit = train.iloc[fit_rows]
    factors = {axis: EmotionFactor(axis).fit(fit) for axis in FEATURES}
    diagnostics(train.iloc[check_rows], factors)
    if pilot:
        return
    del fit, train
    targets = [axis + "_chunks_weighted_mean" for axis in FEATURES]
    parts = []
    for batch in read(args.data / "x_test_final.csv", chunksize=20000):
        predictions = pd.DataFrame(index=pd.Index(batch["id"], name="id"))
        for target, factor in zip(targets, factors.values()):
            # Explicit scale assumption; unlabeled factor analysis cannot estimate it.
            predictions[target] = np.clip(.5 + .10 * factor.score(batch), 0, 1)
        parts.append(predictions)
    pred = pd.concat(parts, verify_integrity=True)
    template = pd.read_csv(args.data / "y_test_zero.csv").set_index("id", verify_integrity=True)
    if (list(template.columns) != targets or template.index.hasnans or pred.index.hasnans
            or not template.index.sort_values().equals(pred.index.sort_values())):
        raise ValueError("Template columns or IDs do not match.")
    template[targets] = pred.loc[template.index, targets]
    if not np.isfinite(template.to_numpy()).all():
        raise ValueError("Non-finite predictions.")
    path = args.data.parent / "submission_factor_analysis_with_means.csv"
    template.to_csv(path)
    print(f"Saved {len(template):,} rows to {path}")


if __name__ == "__main__":
    main()
