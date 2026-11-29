# Why Does a Speech Make the Chamber Boil? — Task 2 Submission (Group 33)

**Hi!ckathon #7 – AI & Democracy – Track 4** (*Do the most charged speeches trigger more interruptions and exclamations?*)  
**Team (Group 33)** — ENSTA, ENSAE, HEC Paris

---

## Quick Links

| Resource | URL |
|---|---|
| **Live Web Tool (GitHub Pages)** | https://t0mia.github.io/HICKATHON/ |
| **Web Demo Source (`demo/`)** | https://github.com/T0MIA/HICKATHON/tree/main/demo |
| **Full ML Pipeline, Trained Model & Analysis (`src/task2_fall/`)** | https://github.com/T0MIA/HICKATHON/tree/main/src/task2_fall |
| **Full Repository** | https://github.com/T0MIA/HICKATHON |

---

## 1. Live Interactive Web Tool (`demo/`)

Deployed statically via GitHub Pages at **https://t0mia.github.io/HICKATHON/** (100% client-side CPU execution in the browser, zero backend required):

1. **Curated Parliamentary Examples (10 real speeches across 4 chambers)**:
   - Draws from the French National Assembly, French Senate, UK House of Commons, and US Congress (`dataset/sample_x_test_enriched.csv`).
   - Displays predictions from our full 207-feature + TF-IDF CPU model (`task2_model.joblib`), highlights the exact flagged passage (`suspected_fallacieux_text`) and chamber stage cues (e.g., applause/protests), and provides a 3-part interpretation (*rhetorical mechanism detected*, *why it heats up the chamber*, *pre-delivery rephrasing*).
   - Includes both our **negative control** (calm *Appeal to authority* in the US Congress) and the **societal contrast** (a passionate, high-heat speech on public health with **zero fallacies**).
2. **Live Free-Text Speech Analyzer (English & French)**:
   - Paste or draft any parliamentary speech and pick a chamber: the browser executes our real text-native model exported from `src/task2_fall` (`demo/data/web_model.json`, 0.93 MB, <5 ms/speech, held-out `fallacieux` ROC-AUC = `0.873`, `heat` Spearman $\rho = 0.757$).
   - Predicts `fallacieux`, all 12 fallacy types (6 core *Goffredo et al., 2022* + 6 extended), `heat`, and `audience_reaction_score`, highlights the highest-contributing sentence inline with trigger n-grams, and generates a grounded explanation.
3. **Interactive Temporal Explorer (`est_V × est_A`, 1988–2026)**:
   - 60 fps canvas scatter plot over all 10,000 speeches (`demo/data/va_timeline.json`) with a year slider, Play/Pause animation, sliding window selector, parliament filter, clickable category legend, and moving centroids.
4. **White Book Empirical Dashboard**:
   - Controlled OLS effects (HC3 robust 95% CIs) for all six *Goffredo et al. (2022)* categories on emotional heat and explicit interruption/reaction rate.

---

## 2. Running Real Model Predictions Beyond Demo Examples (`src/task2_fall/`)

While the web demo pairs curated database examples with an ultra-light browser model for instant free-text exploration, **`src/task2_fall/`** contains our **complete, reproducible CPU-only ML pipeline** capable of generating real out-of-sample predictions on **any new unseen parliamentary dataset** (e.g. `x_test_final.csv`, `sample_x_test.csv`, or new transcripts) — **without** using any target columns, `est_A`, `est_V`, or post-hoc audience-reaction cues as input features.

### Pipeline Overview (`src/task2_fall/`)

| File | Role |
|---|---|
| [`train_model.py`](https://github.com/T0MIA/HICKATHON/blob/main/src/task2_fall/train_model.py) | **Main training & inference CLI** for our CPU-only multi-target model (`LogisticRegression + Ridge + LightGBM` blend on 207 linguistic/NRC/GloVe features + parliament + stage-direction-stripped TF-IDF/SVD). Saves/loads `artifacts/task2_model.joblib` (4.31 MB, **0.176 ms/speech** on CPU). |
| [`download_dataset.py`](https://github.com/T0MIA/HICKATHON/blob/main/src/task2_fall/download_dataset.py) | Downloads `sample_x_test_enriched.csv` from the GitHub Release into `dataset/` if not already present locally. |
| [`add_outcomes.py`](https://github.com/T0MIA/HICKATHON/blob/main/src/task2_fall/add_outcomes.py) | Computes Step 2 outcomes: `heat` (`est_A - est_V`), `heat_z`, and within-parliament standardized `audience_reaction_score` (from interruption, applause, laughter cues & bracketed stage directions). |
| [`export_web_assets.py`](https://github.com/T0MIA/HICKATHON/blob/main/src/task2_fall/export_web_assets.py) | Exports the browser-ready model (`demo/data/web_model.json`), curated examples with full `task2_model.joblib` scores (`demo/data/examples.json`), and temporal points (`demo/data/va_timeline.json`). |
| [`01_descriptive_stats_fallacies.ipynb`](https://github.com/T0MIA/HICKATHON/blob/main/src/task2_fall/01_descriptive_stats_fallacies.ipynb) | Executed descriptive statistics, temporal & parliamentary analyses, controlled HC3 regressions, Plotly temporal slider, and publication-ready White Book figures (`src/task2_fall/artifacts/white_book_fallacy_effects.png`). |

### Predict on Any Unseen Speech Dataset (Real Out-of-Sample Inference)

Using our pre-trained bundle (`src/task2_fall/artifacts/task2_model.joblib`), you can score any CSV containing the standard speech features (no labels, no `est_A`, no `est_V` required):

```bash
# Score any unseen parliamentary CSV (outputs probabilities, binary flags, heat, and audience reaction score)
python -m src.task2_fall.train_model \
  --predict-csv dataset/sample_x_test.csv \
  --predict-out predictions.csv
```

Or run the full end-to-end training & evaluation pipeline from scratch on CPU (~75 s):

```bash
# 1. Ensure enriched training sample is in dataset/
python -m src.task2_fall.download_dataset

# 2. Compute heat and within-parliament audience reaction outcomes
python -m src.task2_fall.add_outcomes

# 3. Train & evaluate the full multi-target CPU model (3-fold OOF CV + 20% unseen test split)
python -m src.task2_fall.train_model

# 4. (Optional) Re-export web demo JSON assets and preview locally
python -m src.task2_fall.export_web_assets
python -m http.server 8000 -d demo
```

### Held-Out Test Performance (20% Unseen Speeches, N = 2,000, Zero Leakage)

| Target | Held-Out Test Metric |
|---|---|
| `fallacieux` (binary) | **ROC-AUC = 0.876**, PR-AUC = 0.430 *(vs 0.081 baseline)*, F1 = 0.425 |
| 6 Core Categories (*Goffredo et al.*) | **Macro ROC-AUC = 0.878** (`Appeal to emotion` 0.911, `Slogan` 0.891, `Ad hominem` 0.868) |
| All 12 Fallacy Categories | **Macro ROC-AUC = 0.874** |
| `heat` (`est_A - est_V`) | **$R^2 = 0.627$**, **Spearman $\rho = 0.809$**, RMSE = 0.184 |
| `audience_reaction_score` | **$R^2 = 0.250$**, **Spearman $\rho = 0.310$** *(all reaction cues & proxies strictly excluded from `X`)* |

---

## 3. Frugality, Fairness & Rule 7 bis

- **No targeting of named politicians (Rule 7 bis)**: we analyze rhetorical patterns in speech text only, never rating or targeting individuals.
- **Honest interpretation**: flags denote *potentially* fallacious reasoning and statistical associations, not causal proof or speaker intent.
- **Frugality & standardization**: LLM enrichment is run once on a 10,000-speech sample; the deployed models run purely on CPU (`task2_model.joblib` 4.31 MB / browser model 0.93 MB), and audience-reaction scores are standardized within each parliament to account for differing transcription conventions.
