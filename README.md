# PhishGuard: Phishing URL Detector

A Flask web app that checks whether a link is a phishing page, using three machine-learning
models trained in [`training/`](training/README.md).

| Page | What it shows |
|---|---|
| `/` Check a link | verdict, risk gauge, each model's score vs the threshold, the link's parts, warning signs, and a chart of your recent checks |
| `/insights` Model insights | accuracy tiles, model-by-model comparison (F1 / accuracy / precision / recall / ROC-AUC), what each step adds, data split, training figures |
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
| Internal test | 95.1% | 0.953 | 0.885 | 0.918 | 0.983 |
| External dataset | 77.3% | 0.878 | 0.663 | 0.755 | 0.918 |

## Run it

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                      # http://127.0.0.1:8000
```

The models must be in `artifacts/`: after a new Colab run, unzip `phishing_models.zip` there and
`reports.zip` into `reports/`.

**Production:** `gunicorn -w 2 -b 0.0.0.0:8000 "main:create_app()"`, or with Docker:
```bash
docker build -t phishing-detector . && docker run -p 8000:8000 phishing-detector
```

Settings (environment variables): `MODEL_DIR` (default `artifacts/`), `HOST`, `PORT`,
`FLASK_DEBUG=1` for development only.

## API

`POST /predict` with `{"url": "paypal-secure-login.verify-account.xyz/signin"}`:
```json
{
  "verdict": "phishing",              // safe | suspicious | phishing
  "is_phishing": true,
  "probability": 0.993,               // final risk (0 for well-known domains)
  "threshold": 0.36,
  "allowlisted": false,
  "models": [{"name": "logreg_char", "label": "...", "probability": 1.0}, ...],
  "reasons": [{"level": "high", "text": "“paypal” is part of the domain ..."}, ...]
}
```
Before scoring, the input is put in a standard form (`checked` in the response): no trailing
`.`/`?`/`#`, no default port, non-ASCII path characters percent-encoded, so different spellings of
the same address get the same score. Bad input (non-web schemes like `mailto:`, unknown domain
endings, invisible characters, more than 2,048 characters, …) returns `400` with `{"error": "..."}`.

Other endpoints:
- `POST /api/anatomy {"url"}`: the link split into parts (scheme, subdomain, domain, suffix, port, path, query, fragment)
- `POST /api/dns {"url"}`: real DNS lookup of the link's host name (IPv4/IPv6 addresses, time taken)
- `GET /health`: loaded models and their test metrics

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
main.py               Flask app: pages, API, error handling, DNS lookup
detector.py           loads the models, scores URLs, warning signs, link anatomy
allowlist_extra.txt   extra official domains treated as legit
templates/            base.html + index (checker), insights, learn
static/css/app.css    all styles (dark theme, responsive)
static/js/            common.js (helpers), check.js, insights.js (charts), learn.js (DNS animation)
artifacts/            trained models + url_features.py (from Colab)
reports/              training figures shown on /insights
training/             scripts to retrain the models on Colab
tests/                pytest tests
```

Library versions in `requirements.txt` must match `artifacts/requirements.txt`: the saved
scikit-learn models don't reliably load in other versions.
