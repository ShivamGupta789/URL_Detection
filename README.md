# PhishGuard: Phishing URL Detector

A Flask web app that checks whether a link is a phishing page, using three machine-learning
models trained in [`training/`](training/README.md).

| Page | What it shows |
|---|---|
| `/` Analyse a link | the whole analysis in six stages: input → DNS lookup (animated; live steps vs illustrations) → what each model reads → each model's score, time and status with its explanation → how the scores are combined → security report (verdict, ensemble score, warning signs, what to do, link anatomy, recent checks) |
| `/insights` Model insights | accuracy tiles (models alone and with the allowlist), model-by-model comparison (F1 / accuracy / precision / recall / ROC-AUC), what each step adds, data split, LightGBM feature importance read from the loaded model, the 22 hand-picked links run live through the app |
| `/dashboard` Dashboard | in plain words: how many phishing links it catches and how many safe links it wrongly flags (out of 100, on familiar and on unfamiliar data), how fast a check is, and why three models beat one. Under *Technical details*: live timings measured on this server (per stage and per model, median and 95th percentile, refreshed every 5 s), verdict counts, model status; ROC curves and confusion matrices of every model on internal and external test, the ensemble comparison with 95% intervals, and what the allowlist does |
| `/learn` How links work | interactive breakdown of a link's parts, and an animated DNS lookup (name → IP) that ends with a real lookup |

| Model | Looks at |
|---|---|
| Logistic Regression | character 3–5-grams of the URL |
| LightGBM | 41 hand-made URL features (length, brand names, risky TLDs, …) |
| Character CNN | the raw characters (deep learning, run with ONNX Runtime) |

**Final decision:** average of the three scores, flagged as phishing at the threshold tuned
during training (`artifacts/ensemble.json`). URLs on the 10,000 most visited domains are
treated as safe, except shared platforms where anyone can publish (sites.google.com,
github.io, firebaseapp.com, …). Official brand sites that aren't in the top 10,000, such as
hdfcbank.com, are listed in `allowlist_extra.txt` (one domain per line; edit to add more).
The page also lists **warning signs** found in the link
(look-alike brand names, IP addresses, risky TLDs, link shorteners, …).

Results on sites never seen in training (`reports/comparison.md`):

| | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Internal test, app (models + allowlist) | 0.9512 | 0.9526 | 0.8853 | 0.9177 | 0.9827 |
| Internal test, models alone | 0.9485 | 0.9416 | 0.8875 | 0.9137 | 0.9811 |
| External dataset, app (models + allowlist) | 0.7727 | 0.8775 | 0.6626 | 0.7551 | 0.9178 |
| External dataset, models alone | 0.7365 | 0.8014 | 0.6670 | 0.7280 | 0.8659 |

Internal test: 168,774 links on domains that never appear in training. External: 74,264 links
from a dataset never used in training (27% of them are on domains that also occur in training).

**Choosing the ensemble (Phase 5, `training/evaluate_ensembles.py`).** Hard voting, plain and
calibrated soft voting, and stacking were compared, all fitted on validation only (out-of-fold,
grouped by domain) with test and external scored once. Under a selection rule fixed in advance,
the plain average with the tuned threshold (0.36) ties with the best on validation and is the
simplest, so it stays. Stacking was 0.012 F1 better on the external set, but external isn't used
for choosing. The allowlist's gain is real, not an artefact of the Tranco links in the test set
(leaving those out changes F1 by about 0.002). On the external set it removes 2,861 false alarms
(false-positive rate 18.6% → 10.4%) and passes 173 phishing links hosted on allowlisted domains.

## Run it

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                      # http://127.0.0.1:8000
```

The models must be in `artifacts/`: after a new Colab run, unzip `phishing_models.zip` there, copy
`comparison.md` from `reports.zip` into `reports/`, and rebuild the dashboard data with
`python training/evaluate_ensembles.py validation_export.zip --publish reports` (see `training/README.md`).

**Production:** `gunicorn -w 2 -b 0.0.0.0:8000 "main:create_app()"`, or with Docker:
```bash
docker build -t phishing-detector . && docker run -p 8000:8000 phishing-detector
```

Settings (environment variables): `MODEL_DIR` (default `artifacts/`), `HOST`, `PORT`,
`FLASK_DEBUG=1` for development only.

## API

`POST /api/analyze` with `{"url": "paypal-secure-login.verify-account.xyz/signin"}` returns every
stage of the analysis:
```json
{
  "schema_version": 1,
  "verdict": "phishing",              // safe | suspicious ("Be careful") | phishing
  "probability": 0.993,               // final score (0 for well-known domains)
  "model_probability": 0.993,         // the models' average before the allowlist
  "threshold": 0.36,
  "models": [{"name": "logreg_char", "label": "...", "voting": true,
              "status": "ok", "probability": 1.0, "ms": 0.4}, ...],
  "aggregation": {"method": "soft_vote", "score": 0.993, "models_used": [...], "models_failed": [],
                  "degraded": false, "agreement": {"phishing": 3, "total": 3, ...},
                  "allowlist_override": false, "rule_override": false},
  "reasons": [{"level": "high", "text": "“paypal” is part of the domain ..."}, ...],
  "parts": [{"type": "domain", "text": "verify-account"}, ...],
  "timing": {"total_ms": 1.4, "models_ms": 1.1}
}
```
`POST /predict` is the original endpoint and returns the same fields without `schema_version`
and `timing`.

**Models fail independently.** Each model is loaded, warmed up and run on its own, with its
real inference time. `status` is `ok`, `error` (failed on this link) or `unavailable` (couldn't
be loaded at startup). If one model fails, the score is the average of the others and
`degraded` is `true` (the threshold was tuned for all three, so such a verdict is less
reliable). With fewer than two working models there is no verdict: `503` with
`{"code": "models_unavailable"}`. If none of the ensemble models load, the app doesn't start.
A recovered `artifacts/random_forest.joblib` is loaded automatically and shown with
`"voting": false`: it can't change the verdict until the ensemble is changed on purpose.

`agreement` counts how many models lean "phishing" on their own (each at 0.5). It is for
display only; the verdict comes from the average.

Before scoring, the input is put in a standard form (`checked` in the response): no trailing
`.`/`?`/`#`, no default port, non-ASCII path characters percent-encoded, so different spellings of
the same address get the same score.

**Errors** are always `{"error": "<message safe to show>", "code": "..."}`:
`invalid_url` (400: non-web schemes like `mailto:`, unknown domain endings, invisible
characters, more than 2,048 characters, …), `bad_request` (400), `not_found` (404),
`method_not_allowed` (405), `too_large` (413), `rate_limited` (429), `models_unavailable` (503),
`server_error` (500). Server paths and stack traces only go to the server log, and the log
records only the domain of a checked link, never the full link.

Other endpoints:
- `POST /api/anatomy {"url"}`: the link split into parts (scheme, subdomain, domain, suffix, port, path, query, fragment)
- `POST /api/dns {"url"}`: real DNS lookup of the link's host name (IPv4/IPv6 addresses) plus a
  hop-by-hop trace (root → TLD → the domain's nameservers, with server names, TTLs and times).
  Results are cached for 5 minutes (`cached`, `cached_age_s`), and each client may start 20
  new lookups per minute.
- `GET /health`: model status (`ok`, or `degraded` if an ensemble model isn't loaded) and test metrics
- `GET /api/metrics`: timings measured on this server since it started (per stage: runs, median,
  95th percentile, max), request and verdict counts. Only numbers, never links; kept in memory per
  process (with several gunicorn workers, each reports its own).
- `GET /api/evaluation`: `reports/evaluation.json`, the evaluation summary the dashboard draws

**Explanations** (`explanations` in `/api/analyze`, not in `/predict`) are computed from the
models themselves:

| Model | Method | What it returns |
|---|---|---|
| Logistic Regression | **exact**: TF-IDF weight × coefficient of every character n-gram | the n-grams that pushed the score up / down, a per-character heat map; they add up to the model's logit |
| LightGBM | **exact**: LightGBM's built-in TreeSHAP (`pred_contrib`) | all 41 feature values with their contribution; they add up to the raw score |
| Character CNN | **approximate**: occlusion (hide each character, re-run the model) | the change in log-odds per character; these don't add up to the score |

Contributions are in log-odds (positive = towards phishing). The tests check that the exact
ones reproduce each model's score, so an explanation can't drift away from the prediction.

A **look-alike rule** also flags domains made to imitate a brand (`g00gle.com`, `paypa1.com`,
`rnicrosoft.com`, `googel.com`, mixed Cyrillic/Latin letters) even when the models score them low;
`flagged_by_rule` is then `true`.

`suspicious` means the models scored it below the threshold but a strong warning sign was found
(e.g. a look-alike brand name).

## Tests

```bash
pip install pytest
python -m pytest -q
```

## Project layout

```
main.py               Flask app: pages, API, error handling, DNS endpoint
detector.py           PhishingDetector: ties the stages below together
phishguard/
  preprocess.py       stage 1: validate and standardize the input
  models.py           stage 4: load and run each model in isolation, with timing and status
  aggregate.py        stage 5: soft vote with the threshold from ensemble.json
  rules.py            warning signs and the look-alike rule
  anatomy.py          URL parts
  explain.py          per-model contributions (exact for LogReg/LightGBM, occlusion for the CNN)
  limits.py           DNS result cache and per-client rate limit
  sanity.py           the 22 hand-picked links, checked live for /insights
  telemetry.py        in-memory timings for /dashboard (numbers only)
dns_trace.py          hop-by-hop DNS trace (root -> TLD -> nameservers)
allowlist_extra.txt   extra official domains treated as legit
templates/            base.html + index (analysis), insights, dashboard, learn, _dns_stage (shared DNS animation)
static/css/app.css    all styles (dark theme, responsive)
static/js/            common.js (helpers), analyze.js (analysis page), dns.js (DNS animation), insights.js, dashboard.js (charts), learn.js
artifacts/            trained models + url_features.py (from Colab)
reports/              evaluation.json (read by /dashboard) + evaluation.md (Phase 5 report), training comparison table
training/             scripts to retrain the models on Colab
tests/                pytest tests
```

Library versions in `requirements.txt` must match `artifacts/requirements.txt`: the saved
scikit-learn models don't reliably load in other versions.
