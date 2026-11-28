# HICKATHON
HICKATHON HIPARIS DEMOCRACY
## Factor Analysis for Valence and Arousal
%We fit a separate one-factor model for each dimension. Each model learns which features tend to vary together across speeches. For example, higher mean %lexical valence may coincide with a larger proportion of positive words. The valence factor captures this shared pattern.
%For each new speech, the models produce one valence score and one arousal score. We orient each factor so that higher scores indicate more positive language %or greater emotional intensity, then standardize it using the training sample. We convert each standardized score \(z\) into a submission prediction:
%\[
%\hat{y} = \operatorname{clip}(0.50 + 0.10z,\; 0,\; 1).
%\]
%We chose the center of 0.50 and the spread of 0.10 because the hidden labels are unavailable for calibration.



# Scientific Paper overleaf website: 
https://www.overleaf.com/project/6b0b369bc63ce502d88b4ef8/share#b7334d6dbea0beca3a804ca07c0d90c27d78204664545371

# Valence and Arousal in Parliamentary Speech

Group 33’s project for the HFactory challenge at the 2026 Hi! PARIS Hi!ckathon. We use unsupervised factor analysis to estimate the emotional tone (valence) and intensity (arousal) of parliamentary speeches from unlabeled text features.

## Factor Analysis for Valence and Arousal

We fit a separate one-factor model for each dimension. The valence model uses 10 features, including NRC valence summaries, negation cues, and positive and negative language markers. The arousal model uses 9 features, including NRC arousal summaries, intensifiers, and cues around exclamations.

Each model learns which features tend to vary together across speeches. For example, speeches with higher mean lexical valence may also contain a larger proportion of high-valence words. The valence factor captures this shared pattern while allowing each feature to vary on its own. We fit the models on unlabeled training rows and reuse the fitted preprocessing when scoring new speeches.

For each speech, the models produce one valence score and one arousal score. We choose each factor's sign so that its high anchor has a larger signed loading than its low anchor. For valence, the anchors are the fractions of words with NRC valence above 0.60 and below 0.40. For arousal, they are the contextual high-arousal fraction and the fraction of words with NRC arousal below 0.40.

We standardize the oriented scores using the mean and standard deviation of the fitting sample. Each standardized score `z` is converted into a submission prediction in `[0, 1]` using `y_hat = clip(0.50 + 0.10 * z, 0, 1)`. We use the same fixed mapping for both dimensions because training labels are unavailable for calibration.

We inspect the signed loadings, compare mean scores across chambers, and use held-out Spearman correlations to check how the scores vary with speech length and NRC lexicon coverage.

## Run the Factor Analysis model

Make sure Python 3 is installed. From the directory containing `factor_emotion.py`, install the dependencies:

```bash
python3 -m pip install numpy pandas scikit-learn
```

Place the three challenge CSV files in the same directory as the script:

```text
factor_emotion.py
x_train_final.csv   # Training features
x_test_final.csv    # Test features
y_test_zero.csv     # Submission template
```

Run the full pipeline from that directory:

```bash
python3 factor_emotion.py full --data .
```

The script fits separate Factor Analysis models for valence and arousal. It prints the signed loadings, mean scores by chamber, and held-out Spearman correlations in the terminal. It then writes `submission_factor_analysis_with_means.csv` to the current directory.

If the CSV files are in a `dataset/` subdirectory, run `python3 factor_emotion.py full --data ./dataset` instead.
