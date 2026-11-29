"""
Task 1: Predict valence and arousal in parliamentary speeches.

Both targets are estimated with factor analysis. For French speeches,
valence is refined using a weakly supervised TF-IDF + Ridge model.

Examples
--------
Train and save the model:
    python3 task1.py train \
        --train dataset/x_train_final.csv \
        --calibration dataset/x_test_final.csv \

Predict on the entire test set:
    python3 task1.py predict --input dataset/x_test_final.csv

Predict on the first 10,000 rows:
    python3 task1.py predict --input train.csv --nrows 10000
"""

import argparse
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

TARGETS = {
    "valence": "valence_chunks_weighted_mean",
    "arousal": "arousal_chunks_weighted_mean",
}

# Feature lists from the available factor_emotion.py implementation.
FA_FEATURES = {
    "valence": [
        "nrc_V_mean",
        "nrc_V_fraction_above_060",
        "nrc_V_fraction_below_040",
        "native_positive_frame_density",
        "native_negative_frame_density",
        "en_cooperation_density",
        "en_confrontation_density",
    ],
    "arousal": [
        "nrc_A_mean",
        "ctx_high_arousal_fraction",
        "nrc_A_fraction_below_040",
        "exclamation_density",
        "en_intensifier_density",
        "en_downtoner_density",
    ],
}

# Factor signs are arbitrary. Each high/low pair fixes the orientation.
ANCHORS = {
    "valence": ("nrc_V_fraction_above_060", "nrc_V_fraction_below_040"),
    "arousal": ("ctx_high_arousal_fraction", "nrc_A_fraction_below_040"),
}

POSITIVE_PHRASES = [
    "je me réjouis",
    "nous nous réjouissons",
    "je tiens à saluer",
    "je salue",
    "une excellente nouvelle",
    "je me félicite",
    "je tiens à féliciter",
]

NEGATIVE_PHRASES = [
    "je déplore",
    "nous déplorons",
    "je regrette vivement",
    "c'est inacceptable",
    "je condamne",
    "nous condamnons",
    "une grave erreur",
    "profondément regrettable",
]

FRENCH_SOURCES = {"assemblee", "senat"}
ALL_SOURCES = FRENCH_SOURCES | {"uk_commons", "us_congress"}

NUMERIC_COLUMNS = list(dict.fromkeys(
    FA_FEATURES["valence"] + FA_FEATURES["arousal"]
))
INPUT_COLUMNS = ["id", "source", "clean_text", *NUMERIC_COLUMNS]
OUTPUT_COLUMNS = ["id", *TARGETS.values()]
BATCH_SIZE = 10_000


# ---------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------

def normalize(text):
    """Normalize case, apostrophes and whitespace before matching phrases."""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold().replace("’", "'")
    return " ".join(text.split())


def make_pattern(phrases):
    """Match complete seed phrases, including phrases with apostrophes."""
    phrases = sorted(map(normalize, phrases), key=len, reverse=True)
    alternatives = "|".join(re.escape(phrase) for phrase in phrases)
    return re.compile(r"(?<!\w)(?:" + alternatives + r")(?!\w)")


POSITIVE_PATTERN = make_pattern(POSITIVE_PHRASES)
NEGATIVE_PATTERN = make_pattern(NEGATIVE_PHRASES)
ALL_PHRASES_PATTERN = make_pattern(POSITIVE_PHRASES + NEGATIVE_PHRASES)


def french_mask(frame):
    sources = frame["source"].map(normalize)
    unknown = set(sources) - ALL_SOURCES
    if unknown:
        raise ValueError(f"Unrecognized parliamentary sources: {unknown}")
    return sources.isin(FRENCH_SOURCES).to_numpy()


# ---------------------------------------------------------------------
# Factor-analysis baseline
# ---------------------------------------------------------------------

def standardize(frame, factor):
    """Apply the preprocessing statistics learned during training."""
    values = frame[factor["columns"]].astype("float32")
    values = values.replace([np.inf, -np.inf], np.nan)
    values = values.fillna(factor["medians"])
    values = values.clip(upper=factor["upper_limits"], axis=1)
    return (values - factor["means"]) / factor["stds"]


def fit_factor(frame, axis):
    """Fit one latent factor and orient it using the two anchor features."""
    values = frame[FA_FEATURES[axis]].replace([np.inf, -np.inf], np.nan)

    medians = values.median()
    upper_limits = values.quantile(0.995)

    # Preserve variation in sparse features whose 99.5th percentile is zero.
    upper_limits = upper_limits.where(upper_limits > values.min(), values.max())

    clipped = values.fillna(medians).clip(upper=upper_limits, axis=1)
    means = clipped.mean()
    stds = clipped.std(ddof=0)
    columns = stds[stds > 1e-9].index.tolist()

    high, low = ANCHORS[axis]
    if high not in columns or low not in columns:
        raise ValueError(f"The {axis} anchors have insufficient variation.")

    factor = {
        "columns": columns,
        "medians": medians[columns],
        "upper_limits": upper_limits[columns],
        "means": means[columns],
        "stds": stds[columns],
    }

    z = standardize(frame, factor)
    estimator = FactorAnalysis(
        n_components=1,
        svd_method="lapack",
        max_iter=2000,
        tol=1e-5 * len(z),
    )
    raw = estimator.fit_transform(z)[:, 0]
    loadings = pd.Series(estimator.components_[0], index=columns)
    direction = loadings[high] - loadings[low]

    if abs(direction) < 1e-6 or raw.std() < 1e-8:
        raise ValueError(f"Could not determine a stable {axis} factor.")

    factor.update({
        "estimator": estimator,
        "sign": np.sign(direction),
        "center": raw.mean(),
        "spread": raw.std(),
    })
    return factor


def train_factors(train_path):
    """Use the original source-stratified FA training sample."""
    frame = pd.read_csv(
        train_path,
        usecols=["source", *NUMERIC_COLUMNS],
        dtype={name: "float32" for name in NUMERIC_COLUMNS},
    )

    rng = np.random.default_rng(42)
    selected = []

    for indices in frame.groupby("source").indices.values():
        shuffled = rng.permutation(indices)
        count = min(25_000, int(0.8 * len(indices)))
        selected.extend(shuffled[:count])

    fit_frame = frame.iloc[selected]
    print(f"Fitting factor analysis on {len(fit_frame):,} speeches.")
    return {axis: fit_factor(fit_frame, axis) for axis in TARGETS}


def predict_factor(frame, factor):
    raw = factor["estimator"].transform(standardize(frame, factor))[:, 0]
    score = factor["sign"] * (raw - factor["center"]) / factor["spread"]
    return np.clip(0.50 + 0.10 * score, 0.0, 1.0)


# ---------------------------------------------------------------------
# Weakly supervised French valence model
# ---------------------------------------------------------------------

def train_ridge(train_path):
    texts, labels = [], []

    for batch in pd.read_csv(
        train_path,
        usecols=["source", "clean_text"],
        chunksize=BATCH_SIZE,
        keep_default_na=False,
    ):
        for text in batch.loc[french_mask(batch), "clean_text"]:
            document = normalize(text)
            positive = bool(POSITIVE_PATTERN.search(document))
            negative = bool(NEGATIVE_PATTERN.search(document))

            # Both polarities or neither polarity: no usable weak label.
            if positive == negative:
                continue

            # Remove the phrases that generated the label so that Ridge
            # learns from the surrounding language.
            masked = ALL_PHRASES_PATTERN.sub(" ", document).strip()
            if masked:
                texts.append(masked)
                labels.append(1 if positive else -1)

    y = np.asarray(labels)
    n_positive = int((y == 1).sum())
    n_negative = int((y == -1).sum())
    if min(n_positive, n_negative) == 0:
        raise ValueError("French Ridge training requires both label classes.")

    print(f"French weak labels: {n_positive:,} positive, {n_negative:,} negative.")

    # Give the positive and negative classes equal total training weight.
    weights = np.where(
        y == 1,
        len(y) / (2 * n_positive),
        len(y) / (2 * n_negative),
    )

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.98,
        max_features=120_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    features = vectorizer.fit_transform(texts)

    ridge = Ridge(alpha=10.0, solver="lsqr")
    ridge.fit(features, y, sample_weight=weights)
    return vectorizer, ridge


# ---------------------------------------------------------------------
# Prediction and calibration
# ---------------------------------------------------------------------

def read_batches(path, nrows=None):
    """Read all rows by default, or only the first nrows when specified."""
    return pd.read_csv(
        path,
        usecols=INPUT_COLUMNS,
        dtype={"id": str},
        nrows=nrows,
        chunksize=BATCH_SIZE,
    )


def predict_components(frame, model):
    """Return the FA predictions and the available French Ridge scores."""
    base = pd.DataFrame({"id": frame["id"].to_numpy()})

    for axis, column in TARGETS.items():
        base[column] = predict_factor(frame, model["factors"][axis])

    # NaN means that this row should keep its FA valence prediction.
    raw_ridge = np.full(len(frame), np.nan)
    french_rows = np.flatnonzero(french_mask(frame))

    if len(french_rows):
        texts = frame["clean_text"].iloc[french_rows].fillna("")
        masked = (ALL_PHRASES_PATTERN.sub(" ", normalize(text)) for text in texts)
        features = model["vectorizer"].transform(masked)

        # Empty text or a document containing only out-of-vocabulary words
        # has no usable text prediction.
        usable = features.getnnz(axis=1) > 0
        if usable.any():
            raw_ridge[french_rows[usable]] = model["ridge"].predict(features[usable])

    return base, raw_ridge


def combine_predictions(base, raw_ridge, model):
    """Refine French valence using the saved calibration and blend weight."""
    out = base.copy()
    usable = np.isfinite(raw_ridge)
    calibration = model["calibration"]

    aligned = calibration["fa_mean"] + calibration["fa_std"] * (
        (raw_ridge[usable] - calibration["ridge_mean"])
        / calibration["ridge_std"]
    )

    column = TARGETS["valence"]
    weight = model["ridge_weight"]
    out.loc[usable, column] = np.clip(
        (1 - weight) * base.loc[usable, column] + weight * aligned,
        0.0,
        1.0,
    )
    return out


def collect_components(path, model):
    bases, scores = [], []
    for batch in read_batches(path):
        if len(batch):
            base, raw = predict_components(batch, model)
            bases.append(base)
            scores.append(raw)

    if not bases:
        raise ValueError(f"No data rows in {path}.")
    return pd.concat(bases, ignore_index=True), np.concatenate(scores)


def validate_predictions(predictions):
    if predictions["id"].isna().any() or predictions["id"].duplicated().any():
        raise ValueError("Prediction IDs must be present and unique.")

    for column in TARGETS.values():
        if not predictions[column].between(0, 1).all():
            raise ValueError(f"Invalid predictions in {column}.")


def verify_submission(predictions, reference_path):
    """Compare predictions with the scored submission after aligning IDs."""
    actual = predictions.set_index("id", verify_integrity=True)
    reference = pd.read_csv(reference_path, dtype={"id": str})
    reference = reference.set_index("id", verify_integrity=True)

    if not actual.index.sort_values().equals(reference.index.sort_values()):
        raise ValueError("Reference IDs do not match the calibration dataset.")

    columns = list(TARGETS.values())
    expected = reference.loc[actual.index, columns]
    print("Maximum absolute difference from the reference submission:")
    print((actual[columns] - expected).abs().max().to_string())

    np.testing.assert_allclose(
        actual[columns].to_numpy(),
        expected.to_numpy(),
        rtol=0,
        atol=1e-5,
        equal_nan=False,
        err_msg="Check the FA features and settings used for the scored submission.",
    )


# ---------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------

def train(args):
    factors = train_factors(args.train)
    vectorizer, ridge = train_ridge(args.train)
    model = {
        "factors": factors,
        "vectorizer": vectorizer,
        "ridge": ridge,
        "ridge_weight": 0.25,
    }

    # The original submission calibrated the two valence components on
    # eligible French rows in the original test set. Save these statistics
    # once so inference gives the same result for any batch size.
    base, raw = collect_components(args.calibration, model)
    usable = np.isfinite(raw)
    fa_scores = base.loc[usable, TARGETS["valence"]].to_numpy()
    ridge_scores = raw[usable]

    if len(ridge_scores) < 2 or min(fa_scores.std(), ridge_scores.std()) < 1e-8:
        raise ValueError("Insufficient variation for French valence calibration.")

    model["calibration"] = {
        "fa_mean": fa_scores.mean(),
        "fa_std": fa_scores.std(),
        "ridge_mean": ridge_scores.mean(),
        "ridge_std": ridge_scores.std(),
    }

    predictions = combine_predictions(base, raw, model)
    validate_predictions(predictions)

    if args.reference:
        verify_submission(predictions, args.reference)

    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model, compress=3)
    print(f"Saved model: {args.model}")


def predict(args):
    model = joblib.load(args.model)
    parts = []

    for batch in read_batches(args.input, nrows=args.nrows):
        if len(batch):
            base, raw = predict_components(batch, model)
            parts.append(combine_predictions(base, raw, model))

    if not parts:
        raise ValueError(f"No data rows in {args.input}.")

    predictions = pd.concat(parts, ignore_index=True)[OUTPUT_COLUMNS]
    validate_predictions(predictions)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(predictions.head().to_string(index=False))
    print(f"\nSaved {len(predictions):,} predictions to {args.output}")


def main():
    parser = argparse.ArgumentParser(description="Task 1: valence and arousal prediction")
    commands = parser.add_subparsers(dest="command", required=True)

    fit = commands.add_parser("train", help="Fit and save the Task 1 model")
    fit.add_argument("--train", required=True, type=Path)
    fit.add_argument("--calibration", required=True, type=Path)
    fit.add_argument("--reference", type=Path, help="Optional scored CSV for verification")
    fit.add_argument("--model", type=Path, default=Path("task1_model.joblib"))

    run = commands.add_parser("predict", help="Predict using the saved model")
    run.add_argument("--input", required=True, type=Path)
    run.add_argument("--output", type=Path, default=Path("task1_predictions.csv"))
    run.add_argument("--model", type=Path, default=Path("task1_model.joblib"))
    run.add_argument("--nrows", type=int, help="Read only the first N data rows")

    args = parser.parse_args()

    if args.command == "train":
        inputs = [args.train, args.calibration]
        if args.reference:
            inputs.append(args.reference)
        if args.model.resolve() in {path.resolve() for path in inputs}:
            parser.error("Use a checkpoint path distinct from the input files.")
        train(args)
    else:
        if args.nrows is not None and args.nrows < 1:
            parser.error("--nrows must be positive.")
        if args.output.resolve() in {args.input.resolve(), args.model.resolve()}:
            parser.error("Use an output path distinct from the input and checkpoint.")
        predict(args)


if __name__ == "__main__":
    main()
    