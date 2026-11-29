# Chamber Heat — Live Web Demo (Task 2, Group 33)

Static web application (**100% client-side, zero backend required**) ready for instant live deployment from the `demo/` folder of this public GitHub repository.

## Features
- **10 curated real parliamentary speeches** from `dataset/sample_x_test_enriched.csv` (French National Assembly, French Senate, UK House of Commons, US Congress), displaying:
  - predictions from the full 207-feature + TF-IDF CPU model (`src/task2_fall/artifacts/task2_model.joblib`),
  - exact inline highlighting of `suspected_fallacieux_text` and chamber stage cues,
  - handcrafted 3-part interpretations (*Rhetorical mechanism detected*, *Why it makes the chamber react*, *Pre-delivery rephrasing* + references).
- **Live free-text analyzer (EN / FR)**: runs our text-native model exported by `src/task2_fall/export_web_assets.py` (`demo/data/web_model.json`, 0.93 MB, <5 ms/speech in-browser) to predict `fallacieux`, all 12 fallacy categories, `heat`, and `audience_reaction_score`, highlight the highest-contributing sentence + trigger n-grams, and generate a grounded explanation.
- **Interactive temporal Valence × Arousal explorer**: 60 fps canvas scatter (`demo/data/va_timeline.json`, 10,000 speeches, 1988–2026) with year slider, Play/Pause animation, window selector, chamber filter, clickable category legend, moving centroids, and hover tooltips.
- **White Book empirical summary**: controlled OLS effects (HC3, 95% CI) for the six categories of *Goffredo et al. (2022)* plus transparency & Rule 7 bis notice.

## Local preview
```bash
python -m http.server 8000 -d demo
# Open http://localhost:8000
```

## Live deployment
- **GitHub Pages**: *Settings → Pages → Deploy from a branch* (`main` / root → `https://t0mia.github.io/HICKATHON/demo/`).
- **Vercel / Netlify**: import the repository and set `Root Directory = demo` (no build command needed).

## Regenerate JSON assets
```bash
python -m src.task2_fall.export_web_assets
```
