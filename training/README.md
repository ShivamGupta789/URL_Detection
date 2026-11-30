# Training

Trains 4 phishing-URL models, one script each, then compares and combines them.

| Model | Script | Looks at |
|---|---|---|
| Logistic Regression | `train_logreg.py` | character 3–5-grams of the URL (TF-IDF) |
| LightGBM | `train_lightgbm.py` | 41 hand-made features (`url_features.py`) |
| Random Forest | `train_random_forest.py` | the same 41 features |
| Character CNN | `train_char_cnn.py` | raw characters (PyTorch, GPU recommended) |

## Run it

On **Colab**: open `colab_runner.ipynb`, switch to a T4 GPU, run the cells.

**Locally:**
```bash
pip install -r requirements.txt
python prepare_data.py               # add --sample-frac 0.05 for a quick test
python train_logreg.py
python train_lightgbm.py
python train_random_forest.py
python train_char_cnn.py --epochs 4
python compare_models.py             # or: --models logreg_char lightgbm
python export_predictions.py         # every model's val/test/external probabilities + labels
python evaluate_ensembles.py outputs/validation_export.zip --publish ../reports   # ensemble comparison + dashboard data
```
`evaluate_ensembles.py` compares hard voting, soft voting, calibrated soft voting and stacking for the
3- and 4-model sets. Everything is fitted on validation only (val numbers are out-of-fold, grouped by
domain); test and external are scored once. It writes a report to `outputs/ensemble_evaluation/` and
never changes `artifacts/`.
Each `train_*.py` is independent: rerun one with different settings (see `--help`), then
rerun `compare_models.py`. Every model is trained and tested on the same rows from
`data/splits.pkl`.

## Data
- **Train:** PhiUSIIL (UCI 2024), Phishing Site URLs (Kaggle), Tranco top 20k domains (legit).
- **External test only:** Malicious URLs (Kaggle), benign + phishing rows.
- Labels: **1 = phishing, 0 = legit** (PhiUSIIL's own labels are flipped on load).
- URLs are normalized (lowercase, no scheme, no leading `www.`, no trailing `/`). Raw
  PhiUSIIL legit URLs all start with `https://www.` and never have a path, a shortcut
  the models would otherwise learn.
- Split 70/10/20 **by registered domain**, so no site is in both train and test.
- **Synthetic legit pages (train only):** the real datasets have almost no legit
  login/account pages, so the first models flagged `github.com/login` as phishing.
  `prepare_data.py` adds ~40k generated pages like `accounts.<top-domain>/signin?continue=…`
  on well-known domains (`--n-synthetic`, 0 to turn off). Val/test/external stay 100%
  real, and sanity-check domains are never used, so those scores stay honest.

## Final model
- **Soft vote** (plain average) of logreg + LightGBM + CNN. Random Forest is still
  trained and compared, but left out: its stacking weight was negative (it overlaps
  with LightGBM).
- **Threshold** tuned on the validation set for best F1 instead of a fixed 0.5.
- **Allowlist:** URLs on the top-10k Tranco domains are treated as legit, *except*
  shared platforms anyone can publish on (firebaseapp, github.io, sites.google.com,
  docs.google.com, S3, …), which still go through the models.

`compare_models.py` reports every model alone, all-model soft vote and stacking,
`final`, and `final+allowlist`, so you can show what each step adds.

## Outputs
```
artifacts/                  → for the Flask app (also zipped to outputs/phishing_models.zip)
  logreg_char.joblib  lightgbm.joblib  random_forest.joblib   sklearn pipelines: .predict_proba([url])
  char_cnn.onnx                                               run with onnxruntime (no PyTorch needed)
  char_cnn.pt                                                 PyTorch weights, for retraining only
  ensemble.json                                               which models to average + threshold
  allowlist.txt                                               well-known domains treated as legit
  url_features.py                                             required to load the .joblib files
  requirements.txt  metadata.json                             exact versions; metrics
outputs/reports/            → comparison.md/.csv, roc_curves.png, confusion_matrices.png,
                              lightgbm_feature_importance.png, sanity_check.csv
```

The app must use the **same library versions** as `artifacts/requirements.txt`
(pickled sklearn models don't reliably load across versions).
