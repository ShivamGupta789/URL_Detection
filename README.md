# PhishGuard: explainable phishing-link detection

Paste a link and PhishGuard tells you whether it's **Safe**, worth a **Be careful**, or **Malicious**,
and why. Three machine-learning models read the link in different ways and their votes are combined.
The answer comes first, in plain words: the real website behind the link, the main warning signs and
what to do. One click opens the detailed report: what each model saw, how much each part of the link
pushed the score, how the votes were combined, and a live DNS trace. The link itself is never opened.

**Live demo: [phishguard-detect.vercel.app](https://phishguard-detect.vercel.app/)**

![Checking a fake PayPal link: verdict Malicious, the real website, why, and what to do; the detailed report is one click away](docs/screenshots/analysis-verdict.png)

**On 168,774 test links from websites the models never saw while learning, PhishGuard catches about
9 in 10 phishing links and wrongly flags about 2 in 100 safe ones (accuracy 95.1%, ROC-AUC 0.983).**
On a completely different public dataset it catches about 7 in 10 (accuracy 77.3%).

## Highlights

- **Three models, one verdict.** Logistic Regression on character n-grams, LightGBM on 41 hand-made
  URL features, and a character-level CNN (exported to ONNX). Their average beats the best single
  model, and each model fails independently: if one breaks, the others still answer.
- **Explanations that add up.** For Logistic Regression and LightGBM the per-feature contributions
  are exact (TF-IDF × coefficient, TreeSHAP) and the tests check that they reproduce each model's
  score. The CNN's are measured by hiding one character at a time, and labelled as approximate.
- **A real DNS trace.** In the detailed report, the server walks root → TLD → the domain's own
  nameservers and animates it. Every step is tagged *live* (observed) or *illustration* (what normally
  happens). It only runs when someone opens the report.
- **Evaluation you can defend.** Train / validation / test are split by domain, so no website is in
  two of them. Everything tuned (threshold, ensemble choice) uses validation only, against a rule
  fixed in advance. Results are also reported on an external dataset, with 95% intervals.
  The split can be rebuilt exactly (the Tranco list of the training day is pinned).
- **Live, not static.** The dashboard shows timings measured on the running server, the insights page
  reads its charts from the loaded models, and the 22 hand-picked test links run through the live app.
- **Privacy and safety.** The link is never visited; logs keep only its domain; the dashboard stores
  timings, never links. Input is validated (length, schemes, invisible characters, look-alike
  alphabets). 295 automated tests.
- **Accessible on any screen.** Works with the keyboard alone (skip link, visible focus, arrow keys in
  tabs), with screen readers (every chart has a text equivalent; the verdict is announced once), and
  on phones down to 320 px. Text meets WCAG AA contrast, and nothing moves once a page has loaded.
  Lighthouse on the live site (1 Dec 2026, phone and desktop): 100 for accessibility, best practices and
  SEO on every page; performance 98–100.

## Screenshots

| Detailed report: each model's score, time and explanation | Detailed report: live hop-by-hop DNS trace |
|---|---|
| ![Three models with their scores and an exact explanation of the Logistic Regression score](docs/screenshots/analysis-models.png) | ![Animated DNS lookup: root, .ru registry, NXDOMAIN](docs/screenshots/dns-trace.png) |
| **Dashboard in plain words** | **Model insights** |
| ![Dashboard: about 9 in 10 phishing links caught, out-of-100 pictures, why three models](docs/screenshots/dashboard.png) | ![Insights: accuracy tiles and model-by-model comparison](docs/screenshots/insights.png) |

<details>
<summary>Detailed report: how the three scores become one verdict</summary>

![Each model's score on one scale against the threshold, with the averaging formula](docs/screenshots/analysis-aggregation.png)
</details>

## How it works

```mermaid
flowchart LR
  A["Link"] --> B["1. Validate and<br/>normalise"]
  B --> C["2. DNS trace<br/>(root → TLD → nameserver)"]
  B --> D["3. Features"]
  D --> E1["Logistic Regression<br/>character n-grams"]
  D --> E2["LightGBM<br/>41 URL features"]
  D --> E3["Character CNN<br/>ONNX Runtime"]
  E1 --> F["4–5. Average of the 3<br/>≥ 0.36 → phishing"]
  E2 --> F
  E3 --> F
  F --> G["Allowlist and<br/>look-alike rules"]
  G --> H["6. Safe · Be careful · Malicious<br/>+ explanations"]
```

1. **Input**: the link is validated and put in a standard form, so different spellings of the same
   address get the same score.
2. **DNS** (when the detailed report is opened): the server traces how a browser would find the site.
   A working DNS record is *not* a sign of safety; the page says so.
3. **Features**: each model gets its own input: character chunks, 41 measured features, or the raw
   characters.
4. **Models**: each runs on its own, with its real time and status.
5. **Aggregation**: the three probabilities are averaged and compared with the threshold 0.36, tuned
   on the validation set. Links on the 10,000 most visited domains are treated as safe (except shared
   platforms like github.io or sites.google.com), and a look-alike rule catches brand imitations such
   as `g00gle.com` or mixed Cyrillic/Latin letters.
6. **Report**: first the verdict, the real website, the main warning signs and what to do; the
   detailed report adds every warning sign, the score gauge and the link's anatomy.

## Tech stack

| | |
|---|---|
| Backend | Python 3.12, Flask, gunicorn, dnspython |
| Machine learning | scikit-learn, LightGBM, PyTorch (training) → ONNX Runtime (serving), TreeSHAP |
| Frontend | plain JavaScript and inline SVG (no framework), responsive, honours reduced motion |
| Training | Google Colab, pandas; data: PhiUSIIL (UCI), Phishing Site URLs (Kaggle), Tranco top sites, Malicious URLs (Kaggle, external test only) |
| Quality | pytest (295 tests), Docker |

## Results

| | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Internal test, app (models + allowlist) | 0.9512 | 0.9526 | 0.8853 | 0.9177 | 0.9827 |
| Internal test, models alone | 0.9485 | 0.9416 | 0.8875 | 0.9137 | 0.9811 |
| External dataset, app (models + allowlist) | 0.7727 | 0.8775 | 0.6626 | 0.7551 | 0.9178 |
| External dataset, models alone | 0.7365 | 0.8014 | 0.6670 | 0.7280 | 0.8659 |

Internal test: 168,774 links on domains that never appear in training. External: 74,264 links from a
dataset never used in training (27% of them are on domains that also occur in training).

**Choosing the ensemble.** Hard voting, plain and calibrated soft voting, and stacking were compared,
all fitted on validation only (out-of-fold, grouped by domain), with test and external scored once.
Under a selection rule fixed in advance, the plain average with the tuned threshold ties with the
best on validation and is the simplest, so it's the one used. The allowlist's gain is real, not an
artefact of the Tranco links in the test set (leaving those out changes F1 by about 0.002). On the
external set it removes 2,861 false alarms (false-positive rate 18.6% → 10.4%) but passes 173
phishing links hosted on allowlisted domains. Full report: [`reports/evaluation.md`](reports/evaluation.md).

**Limitations.** On data unlike its training data it catches about 7 in 10 phishing links, so it's
a second opinion, not a guarantee. Phishing pages hosted on popular platforms or compromised popular
domains can be passed as safe. It judges the link's text and DNS only, never the page's content.

## Run it

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py                      # http://127.0.0.1:8000
```

**Production:** `gunicorn -w 2 -b 0.0.0.0:8000 main:app`, or with Docker:
```bash
docker build -t phishguard . && docker run -p 8000:8000 phishguard
```

**Vercel:** import the GitHub repository in Vercel (no build settings needed). Vercel finds the
Flask `app` in `main.py`, installs `requirements.txt` on Python 3.12 (`.python-version`), and serves
`public/` from its CDN; `vercel.json` keeps tests, training and docs out of the function. Vercel's
runtime lacks `libgomp.so.1`, which LightGBM needs, so a checksummed copy from Amazon Linux 2023 is
shipped in `vendor/` and loaded only when the system has none (see `vendor/README.md`). On a
serverless platform each instance keeps its own live timings and DNS rate limit, and the first
request after a pause takes a few seconds while the models load.

Settings (environment variables): `MODEL_DIR` (default `artifacts/`), `HOST`, `PORT`,
`FLASK_DEBUG=1` for development only. Library versions in `requirements.txt` must match
`artifacts/requirements.txt`: the saved scikit-learn models don't reliably load in other versions.

**Retraining** happens on Colab with the scripts in [`training/`](training/README.md). Afterwards,
unzip `phishing_models.zip` into `artifacts/`, copy `comparison.md` from `reports.zip` into
`reports/`, and rebuild the dashboard data with
`python training/evaluate_ensembles.py validation_export.zip --publish reports`.

## Pages

| Page | What it shows |
|---|---|
| `/` Analyse a link | the verdict, the real website behind the link, the main warning signs and what to do. A *Detailed report* (closed until opened) has the full analysis: DNS trace → what each model reads → each model's score, time and explanation → how the scores are combined → every warning sign, the score gauge and the link's anatomy |
| `/dashboard` Dashboard | in plain words: phishing caught and safe links wrongly flagged (out of 100, on familiar and unfamiliar data), time per check, why three models beat one. *Technical details*: live timings per stage and model, ROC curves, confusion matrices, the ensemble comparison with 95% intervals (chart and table) and how the choice was made, the allowlist's effect |
| `/insights` Model insights | accuracy tiles, model-by-model comparison, what each step adds, data split, LightGBM feature importance read from the loaded model, the 22 hand-picked links run live |
| `/learn` How links work | an interactive breakdown of a link's parts and the animated DNS lookup |

## API

<details>
<summary><code>POST /api/analyze</code>: every stage of the analysis</summary>

`POST /api/analyze` with `{"url": "paypal-secure-login.verify-account.xyz/signin"}` returns:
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
  "explanations": {"logreg_char": {...}, "lightgbm": {...}, "char_cnn": {...}},
  "timing": {"total_ms": 1.4, "models_ms": 1.1, "explanations_ms": 12.0}
}
```
`POST /predict` is the original endpoint: the same fields without `schema_version`, `explanations`
and `timing`.

**Models fail independently.** `status` is `ok`, `error` (failed on this link) or `unavailable`
(couldn't be loaded at startup). If one model fails, the score is the average of the others and
`degraded` is `true`. With fewer than two working models there is no verdict (`503`,
`models_unavailable`); if none of the ensemble models load, the app doesn't start. A recovered
`artifacts/random_forest.joblib` would be loaded automatically with `"voting": false`.

**Explanations**, computed from the models themselves (in log-odds, positive = towards phishing):

| Model | Method | What it returns |
|---|---|---|
| Logistic Regression | exact: TF-IDF weight × coefficient of every character n-gram | the chunks that pushed the score up or down and a per-character heat map; they add up to the model's logit |
| LightGBM | exact: built-in TreeSHAP (`pred_contrib`) | all 41 feature values with their contribution; they add up to the raw score |
| Character CNN | approximate: occlusion (hide each character, re-run the model) | the change in log-odds per character |

**Errors** are always `{"error": "<message safe to show>", "code": "..."}`: `invalid_url` (400),
`bad_request` (400), `not_found` (404), `method_not_allowed` (405), `too_large` (413),
`rate_limited` (429), `models_unavailable` (503), `server_error` (500). Stack traces only go to the
server log, which records only the domain of a checked link.
</details>

Other endpoints:
- `POST /api/dns {"url"}`: the link's IP addresses plus the hop-by-hop trace, cached for 5 minutes,
  20 new lookups per client per minute
- `POST /api/anatomy {"url"}`: the link split into scheme, subdomain, domain, suffix, port, path,
  query, fragment
- `GET /api/metrics`: timings measured on this server (per stage: runs, median, 95th percentile,
  max) and request / verdict counts; numbers only, per process
- `GET /api/evaluation`: the evaluation summary the dashboard draws (`reports/evaluation.json`)
- `GET /health`: model status (`ok` or `degraded`) and test metrics

## Tests

```bash
pip install pytest
python -m pytest -q          # 295 tests
```

They cover the models and their explanations (exactness), failure isolation, input validation,
the DNS trace, the API and error codes, privacy of logs and metrics, and the evaluation scripts
(including that test labels can't influence anything tuned).

## Project layout

```
main.py               Flask app (`app`): pages, API, errors, security headers, DNS, live metrics
detector.py           PhishingDetector: ties the stages together
phishguard/
  preprocess.py       input validation and normalisation
  models.py           loads and runs each model in isolation, with timing and status
  aggregate.py        soft vote with the threshold from ensemble.json
  rules.py            warning signs and the look-alike rule
  anatomy.py          link parts
  explain.py          per-model explanations
  limits.py           DNS cache and rate limit
  sanity.py           the 22 hand-picked links, checked live
  telemetry.py        in-memory timings for the dashboard
dns_trace.py          hop-by-hop DNS trace
allowlist_extra.txt   extra official domains treated as safe
templates/            pages (Jinja)
public/static/        styles and plain-JavaScript charts (served by Flask locally, by the CDN on Vercel)
artifacts/            trained models + url_features.py (from Colab)
vendor/               libgomp for LightGBM on Vercel (source and checksum in vendor/README.md)
reports/              evaluation.json (dashboard data), evaluation.md, comparison.md
training/             data preparation, training, export and evaluation scripts (Colab)
docs/screenshots/     images for this README
tests/                pytest tests
```

## Licence

MIT, see [LICENSE](LICENSE). `vendor/linux-x86_64/libgomp.so.1` is GCC's OpenMP runtime, under
GPL-3.0 with the GCC Runtime Library Exception (see `vendor/README.md`).
