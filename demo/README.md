# Hemicycle Heat — Live Web Demo (Task 2, Group 33)

Application web statique (**100 % côté navigateur, zéro serveur requis**) déployable directement depuis le dossier `demo/` du dépôt GitHub.

## Fonctionnalités
- **10 discours parlementaires remarquables** issus de `dataset/sample_x_test_enriched.csv` (Assemblée nationale, Sénat, UK House of Commons, US Congress), avec :
  - prédictions du modèle complet `src/task2_fall/artifacts/task2_model.joblib` (207 features + TF-IDF),
  - surlignage exact du passage suspect (`suspected_fallacieux_text`) et des réactions de séance,
  - interprétation experte en 3 volets (mécanisme détecté, pourquoi cela fait bouillir l'hémicycle, piste de reformulation).
- **Analyse libre en temps réel (FR / EN)** : exécute directement dans le navigateur le modèle texte-natif exporté depuis `src/task2_fall/export_web_assets.py` (`demo/data/web_model.json`, 0,93 MB, <5 ms/discours) pour prédire `fallacieux`, les 12 catégories de sophismes, `heat` et `audience_reaction_score`, surligner automatiquement la phrase la plus contributive et générer une explication sourcée.
- **Tableau empirique du White Book** : effets contrôlés (HC3, IC 95 %) des 6 catégories de *Goffredo et al. (2022)* sur les 10 000 discours.

## Aperçu local
```bash
python -m http.server 8000 -d demo
# Ouvrir http://localhost:8000
```

## Déploiement live depuis GitHub
- **GitHub Pages** : *Settings → Pages → Deploy from a branch* (ou GitHub Actions publiant `demo/`), ou via **Vercel / Netlify** en définissant `Root Directory = demo` (aucune étape de build nécessaire).

## Régénérer les fichiers JSON du modèle
```bash
python -m src.task2_fall.export_web_assets
```
