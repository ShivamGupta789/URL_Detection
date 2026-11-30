"""
Phase 5: compare ways of combining the models, using only the validation split to choose.

Reads the zip (or folder) written by export_predictions.py, so it never touches a model
and runs in a minute on a laptop. Needs only numpy and scikit-learn.

    python evaluate_ensembles.py outputs/validation_export.zip
    python evaluate_ensembles.py validation_export.zip --out ensemble_eval --bootstrap 1000

Strategies (each for the 3-model set and, when Random Forest predictions exist, the 4-model set):
    hard vote            each model votes at 0.5, majority wins (4 models: >=3, and >=2 with ties to phishing)
    soft vote            plain average, threshold 0.5 / threshold tuned on val (how the app's config was made)
    calibrated soft vote each model calibrated on val (Platt or isotonic), then averaged
    stacking             logistic regression on the models' log-odds, fit on val

How val, test and external are used. This is the point of the script:
    * Everything that is fitted or tuned (calibrators, stacking weights, thresholds) is fitted on
      val only. Test and external are only scored, once, with the frozen result.
    * Val numbers are OUT-OF-FOLD: val is split into 5 folds by domain, each fold is scored by a
      combiner fitted on the other 4. Otherwise any tuned strategy would look better on val
      simply because it was tuned there.
    * The recommendation is decided by a rule fixed in advance (SELECTION_RULE) on val numbers
      only. Test and external are reported next to it, never used to pick.
    * Confidence intervals: bootstrap that resamples whole domains, the unit the split was made on.

Allowlist: before any "+allowlist" number is reported, the overlap between the allowlist and
each test set is broken down by source and label (see ALLOWLIST_NOTE). Nothing here changes
artifacts/ensemble.json; the output is a report to review.

Output (default outputs/ensemble_evaluation/): report.md, results.csv, results.json.
With --publish DIR it also writes DIR/evaluation.json (a compact summary the app's /dashboard
draws: per-model confusion matrices and ROC curves, the strategy comparison, the allowlist's
effect) and DIR/evaluation.md (the report). The app ships with reports/ as DIR.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import warnings
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold

EPS = 1e-7
GRID = np.round(np.arange(0.05, 0.96, 0.01), 2)          # same threshold grid as compare_models.py
SPLITS = ("val", "test", "external")
THREE = ["logreg_char", "lightgbm", "char_cnn"]
FOUR = ["logreg_char", "lightgbm", "random_forest", "char_cnn"]
BASELINE = "three/soft_tuned"                             # how the app's current config was made
FAMILY_RANK = {"hard": 0, "soft": 1, "calibrated": 2, "stacking": 3}
F1_TOLERANCE = 0.002
SELECTION_RULE = (
    f"Fixed before looking at test or external: take the highest out-of-fold validation F1. Any "
    f"strategy within {F1_TOLERANCE} F1 of it counts as a tie, and among ties the simplest wins "
    f"(fewer models first; then hard < soft < calibrated < stacking; then a fixed threshold over a "
    f"tuned one). A strategy that needs a model whose file the app doesn't have (Random Forest) "
    f"can be best, but isn't recommended until that file is recovered.")
ALLOWLIST_NOTE = (
    "The allowlist is the top 10,000 Tranco domains, and the legit rows of train/val/test include "
    "the top 20,000 Tranco domains (source 'tranco'), labelled legit because they are on Tranco. "
    "On those rows the allowlist can only be 'right', by construction. Allowlist-enhanced numbers "
    "are therefore also shown without the tranco rows, and the models' own numbers on the rows the "
    "allowlist doesn't cover.")


# ------------------------------------------------------------------ loading
def _read_files(path: Path) -> dict:
    if path.is_dir():
        return {f.name: f.read_bytes() for f in path.iterdir() if f.is_file()}
    with zipfile.ZipFile(path) as z:
        return {Path(n).name: z.read(n) for n in z.namelist() if not n.endswith("/")}


def _bool(col):
    return np.array([v in ("True", "true", "1") for v in col], dtype=bool)


def load_export(path) -> dict:
    """{'manifest', 'models', 'splits': {split: {y, domain, source, allowlisted, ..., P: {model: p}}},
    'integrity': [...]}"""
    files = _read_files(Path(path))
    if "manifest.json" not in files:
        raise SystemExit(f"{path}: no manifest.json. Is this the zip from export_predictions.py?")
    manifest = json.loads(files["manifest.json"])
    integrity = []
    for name, digest in manifest.get("files", {}).items():
        if name not in files:
            if name.endswith(".joblib"):
                continue                        # large; checked separately if present
            integrity.append(f"missing file {name}")
        elif hashlib.sha256(files[name]).hexdigest() != digest:
            integrity.append(f"{name}: sha256 differs from manifest")
    models = [m for m in FOUR if m in manifest.get("models", [])]
    splits = {}
    for k in SPLITS:
        raw = files.get(f"predictions_{k}.csv.gz")
        if raw is None:
            raise SystemExit(f"predictions_{k}.csv.gz is missing from the export")
        rows = list(csv.reader(io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(raw)), encoding="utf-8")))
        head, body = rows[0], rows[1:]
        col = {h: [r[i] for r in body] for i, h in enumerate(head)}
        n = len(body)
        d = {
            "n": n,
            "sample_id": col.get("sample_id", [f"{k}:{i}" for i in range(n)]),
            "url": col["url"],
            "y": np.array(col["y"], dtype=int),
            "domain": np.array(col["domain"]) if col.get("domain") and any(col["domain"]) else
                      np.array([f"row{i}" for i in range(n)]),
            "source": np.array(col.get("source", [""] * n)),
            "allowlisted": _bool(col["allowlisted"]) if "allowlisted" in col else np.zeros(n, bool),
            "allowlist_domain": _bool(col["allowlist_domain"]) if "allowlist_domain" in col else None,
            "domain_in_train": _bool(col["domain_in_train"]) if "domain_in_train" in col else None,
            "P": {m: np.array(col[m], dtype=float) for m in models},
        }
        if set(np.unique(d["y"])) - {0, 1}:
            raise SystemExit(f"{k}: labels must be 0/1")
        for m, p in d["P"].items():
            if not np.all(np.isfinite(p)) or p.min() < 0 or p.max() > 1:
                raise SystemExit(f"{k}/{m}: probabilities outside [0, 1]")
        splits[k] = d
    app = json.loads(files["ensemble.json"]) if "ensemble.json" in files else None
    return {"manifest": manifest, "models": models, "splits": splits, "integrity": integrity,
            "app_ensemble": app, "has_rf_artifact": "random_forest.joblib" in files
            or bool(manifest.get("random_forest_artifact"))}


# --------------------------------------------------------------- strategies
def _logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _fit_nothing(P, y):
    return {}


def _fit_platt(P, y):
    a, b = [], []
    for j in range(P.shape[1]):
        lr = LogisticRegression(C=1e4, max_iter=1000).fit(_logit(P[:, j]).reshape(-1, 1), y)
        a.append(round(float(lr.coef_[0, 0]), 4))
        b.append(round(float(lr.intercept_[0]), 4))
    return {"slope": a, "intercept": b}


def _score_platt(params, P):
    return _sigmoid(_logit(P) * np.array(params["slope"]) + np.array(params["intercept"])).mean(axis=1)


def _fit_isotonic(P, y):
    return {"_models": [IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(P[:, j], y)
                        for j in range(P.shape[1])]}


def _score_isotonic(params, P):
    return np.column_stack([m.predict(P[:, j]) for j, m in enumerate(params["_models"])]).mean(axis=1)


def _fit_stack(P, y):
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(_logit(P), y)
    return {"weights": [round(float(w), 4) for w in lr.coef_[0]], "intercept": round(float(lr.intercept_[0]), 4),
            "_lr": lr}


def _score_stack(params, P):
    return params["_lr"].predict_proba(_logit(P))[:, 1]


@dataclass
class Strategy:
    key: str
    label: str
    family: str
    fit: Callable
    score: Callable
    threshold: float | None          # None: tuned on val for best F1
    probabilistic: bool = True       # are the scores probabilities (for Brier / ECE)?
    calibrated: bool = False


def strategies(n_models: int) -> list:
    need = n_models // 2 + 1                                # strict majority
    out = [Strategy("hard_majority", f"Hard vote (≥{need} of {n_models})", "hard", _fit_nothing,
                    lambda _, P: (P >= 0.5).mean(axis=1), (need - 0.5) / n_models, probabilistic=False)]
    if n_models % 2 == 0:
        half = n_models // 2
        out.append(Strategy("hard_tie_phishing", f"Hard vote (≥{half} of {n_models}, tie = phishing)", "hard",
                            _fit_nothing, lambda _, P: (P >= 0.5).mean(axis=1), (half - 0.5) / n_models,
                            probabilistic=False))
    mean = lambda _, P: P.mean(axis=1)
    out += [
        Strategy("soft_0.5", "Soft vote, threshold 0.5", "soft", _fit_nothing, mean, 0.5),
        Strategy("soft_tuned", "Soft vote, threshold tuned on val", "soft", _fit_nothing, mean, None),
        Strategy("platt_0.5", "Calibrated soft vote (Platt), 0.5", "calibrated", _fit_platt, _score_platt, 0.5,
                 calibrated=True),
        Strategy("platt_tuned", "Calibrated soft vote (Platt), tuned", "calibrated", _fit_platt, _score_platt,
                 None, calibrated=True),
        Strategy("isotonic_tuned", "Calibrated soft vote (isotonic), tuned", "calibrated", _fit_isotonic,
                 _score_isotonic, None, calibrated=True),
        Strategy("stack_0.5", "Stacking (logistic regression), 0.5", "stacking", _fit_stack, _score_stack, 0.5,
                 calibrated=True),
        Strategy("stack_tuned", "Stacking (logistic regression), tuned", "stacking", _fit_stack, _score_stack,
                 None, calibrated=True),
    ]
    return out


def best_f1_threshold(y, s) -> float:
    """The grid threshold with the best F1 (first one on ties), as in compare_models.py."""
    pos = y == 1
    best, best_t = -1.0, float(GRID[0])
    for t in GRID:
        pred = s >= t
        tp = np.sum(pred & pos)
        f1 = 2 * tp / (pred.sum() + pos.sum()) if (pred.sum() + pos.sum()) else 0.0
        if f1 > best + 1e-12:
            best, best_t = f1, float(t)
    return best_t


def fit_on(st: Strategy, P, y):
    """Fit a strategy (and its threshold) on the rows given. The only place anything is fitted."""
    params = st.fit(P, y)
    thr = st.threshold if st.threshold is not None else best_f1_threshold(y, st.score(params, P))
    return params, thr


def cross_fit(st: Strategy, P, y, groups, folds: int):
    """Out-of-fold scores and decisions on val: each fold judged by a combiner fitted without it."""
    score = np.zeros(len(y))
    pred = np.zeros(len(y), dtype=bool)
    thresholds = []
    for fit_idx, held_idx in GroupKFold(n_splits=folds).split(P, y, groups):
        params, thr = fit_on(st, P[fit_idx], y[fit_idx])
        score[held_idx] = st.score(params, P[held_idx])
        pred[held_idx] = score[held_idx] >= thr
        thresholds.append(thr)
    return score, pred, thresholds


# ------------------------------------------------------------------ metrics
def ece(y, p, bins: int = 15) -> float:
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def reliability(y, p, bins: int = 10) -> list:
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return [{"bin": [b / bins, (b + 1) / bins], "n": int((idx == b).sum()),
             "mean_score": round(float(p[idx == b].mean()), 4), "phishing_rate": round(float(y[idx == b].mean()), 4)}
            for b in range(bins) if (idx == b).any()]


def metrics(y, score, pred, probabilistic=True) -> dict:
    pos, neg = y == 1, y == 0
    tp, fp = int(np.sum(pred & pos)), int(np.sum(pred & neg))
    fn, tn = int(np.sum(~pred & pos)), int(np.sum(~pred & neg))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    out = {
        "n": int(len(y)), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": (tp + tn) / len(y) if len(y) else None,
        "precision": prec, "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else None,
        "roc_auc": None, "pr_auc": None, "brier": None, "log_loss": None, "ece": None,
    }
    if pos.any() and neg.any():
        out["roc_auc"] = float(roc_auc_score(y, score))
        out["pr_auc"] = float(average_precision_score(y, score))
    if probabilistic and len(y):
        p = np.clip(score, EPS, 1 - EPS)
        out["brier"] = float(np.mean((score - y) ** 2))
        out["log_loss"] = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        out["ece"] = ece(y, score)
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items()}


def cluster_bootstrap(y, preds: dict, groups, baseline: str | None, B: int, seed: int) -> dict:
    """95% intervals for precision / recall / F1, and the paired F1 difference against the
    baseline, resampling whole domains (the unit the data was split on)."""
    if B <= 0 or not preds:
        return {}
    codes = np.unique(groups, return_inverse=True)[1]
    G = int(codes.max()) + 1
    names = list(preds)
    pos = y == 1
    cols = []
    for nm in names:                                       # per-domain tp, fp, fn for each strategy
        pr = preds[nm]
        cols += [np.bincount(codes, weights=pr & pos, minlength=G),
                 np.bincount(codes, weights=pr & ~pos, minlength=G),
                 np.bincount(codes, weights=~pr & pos, minlength=G)]
    M = np.column_stack(cols)
    rng = np.random.default_rng(seed)
    f1s, precs, recs = (np.zeros((B, len(names))) for _ in range(3))
    for b in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        c = (w @ M).reshape(len(names), 3)
        tp, fp, fn = c[:, 0], c[:, 1], c[:, 2]
        with np.errstate(invalid="ignore", divide="ignore"):
            precs[b] = np.where(tp + fp > 0, tp / (tp + fp), 0)
            recs[b] = np.where(tp + fn > 0, tp / (tp + fn), 0)
            f1s[b] = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0)
    ci = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
    out = {}
    base_i = names.index(baseline) if baseline in names else None
    for i, nm in enumerate(names):
        out[nm] = {"f1_ci": ci(f1s[:, i]), "precision_ci": ci(precs[:, i]), "recall_ci": ci(recs[:, i])}
        if base_i is not None and i != base_i:
            d = f1s[:, i] - f1s[:, base_i]
            out[nm]["delta_f1_vs_baseline_ci"] = ci(d)
            out[nm]["delta_f1_better_share"] = round(float((d > 0).mean()), 3)
    return {"resamples": B, "unit": "domain", "domains": G, "per_strategy": out}


# ----------------------------------------------------------------- analysis
def data_checks(data) -> dict:
    s, man = data["splits"], data["manifest"]
    dom = {k: set(v["domain"]) for k, v in s.items()}
    urls = {k: set(v["url"]) for k, v in s.items()}
    out = {
        "integrity_problems": data["integrity"],
        "alignment": {m: a.get("status") for m, a in man.get("alignment", {}).items()},
        "manifest_domain_overlap": man.get("checks", {}).get("domain_overlap"),
        "grouping_ok_in_manifest": man.get("checks", {}).get("grouping_ok"),
        "domain_overlap": {"val&test": len(dom["val"] & dom["test"]),
                           "external&val": len(dom["external"] & dom["val"]),
                           "external&test": len(dom["external"] & dom["test"])},
        "url_overlap": {"val&test": len(urls["val"] & urls["test"]),
                        "external&val": len(urls["external"] & urls["val"]),
                        "external&test": len(urls["external"] & urls["test"])},
        "rows": {k: v["n"] for k, v in s.items()},
        "phishing_rate": {k: round(float(v["y"].mean()), 4) for k, v in s.items()},
        "external_rows_on_train_domains": (int(s["external"]["domain_in_train"].sum())
                                           if s["external"]["domain_in_train"] is not None else None),
        "models": data["models"],
        "random_forest_predictions": "random_forest" in data["models"],
        "random_forest_artifact": data["has_rf_artifact"],
    }
    problems = list(out["integrity_problems"])
    problems += [f"row alignment {m}: {a}" for m, a in out["alignment"].items() if a == "MISMATCH"]
    if out["domain_overlap"]["val&test"]:
        problems.append(f"{out['domain_overlap']['val&test']} domains are in both val and test")
    if out["grouping_ok_in_manifest"] is False:
        problems.append("manifest reports a domain overlap between train/val/test")
    out["problems"] = problems
    return out


def allowlist_overlap(split: dict) -> dict:
    al, y, src = split["allowlisted"], split["y"], split["source"]
    by = {}
    for s_ in sorted(set(src)):
        m = src == s_
        by[s_ or "(none)"] = {"rows": int(m.sum()), "allowlisted": int((m & al).sum()),
                             "allowlisted_phishing": int((m & al & (y == 1)).sum()),
                             "allowlisted_legit": int((m & al & (y == 0)).sum())}
    return {
        "rows": int(split["n"]), "allowlisted": int(al.sum()),
        "allowlisted_share": round(float(al.mean()), 4),
        "allowlisted_domains": int(len(set(split["domain"][al]))),
        "allowlisted_phishing": int((al & (y == 1)).sum()),
        "allowlisted_legit": int((al & (y == 0)).sum()),
        "allowlist_domain_rows": int(split["allowlist_domain"].sum()) if split["allowlist_domain"] is not None else None,
        "by_source": by,
    }


def allowlist_views(split: dict, score, pred, probabilistic) -> dict:
    """The same strategy's numbers with and without the allowlist, on the subsets that matter."""
    al, y = split["allowlisted"], split["y"]
    a_score, a_pred = np.where(al, 0.0, score), pred & ~al
    not_tranco = split["source"] != "tranco"
    out = {
        "models_only": metrics(y, score, pred, probabilistic),
        "with_allowlist": metrics(y, a_score, a_pred, probabilistic),
        "models_only_excl_tranco": metrics(y[not_tranco], score[not_tranco], pred[not_tranco], probabilistic),
        "with_allowlist_excl_tranco": metrics(y[not_tranco], a_score[not_tranco], a_pred[not_tranco], probabilistic),
        "models_only_not_allowlisted": metrics(y[~al], score[~al], pred[~al], probabilistic),
    }
    # What the allowlist itself changed on this split.
    out["allowlist_effect"] = {
        "false_positives_removed": int(np.sum(pred & al & (y == 0))),
        "phishing_hidden": int(np.sum(pred & al & (y == 1))),       # true positives turned into misses
        "phishing_on_allowlisted_missed_anyway": int(np.sum(~pred & al & (y == 1))),
    }
    return out


def _strip(params):
    return {k: v for k, v in params.items() if not k.startswith("_")}


def evaluate(data, folds: int = 5, bootstrap: int = 1000, seed: int = 42) -> dict:
    s = data["splits"]
    yv, gv = s["val"]["y"], s["val"]["domain"]
    configs = {"three": THREE}
    if all(m in data["models"] for m in FOUR):
        configs["four"] = FOUR
    if not all(m in data["models"] for m in THREE):
        raise SystemExit(f"the export needs {THREE}; it has {data['models']}")
    app = data["app_ensemble"] or {}
    app_thr = float(app["threshold"]) if "threshold" in app else None

    rows, fitted, decisions, reliab = [], {}, {k: {} for k in SPLITS}, {}
    for cfg, models in configs.items():
        Pv = np.column_stack([s["val"]["P"][m] for m in models])
        for st in strategies(len(models)):
            key = f"{cfg}/{st.key}"
            oof_score, oof_pred, fold_thr = cross_fit(st, Pv, yv, gv, folds)
            params, thr = fit_on(st, Pv, yv)                     # the frozen combiner: val only
            fitted[key] = {"threshold": thr, "fold_thresholds": fold_thr, **_strip(params)}
            per = {"val": metrics(yv, oof_score, oof_pred, st.probabilistic)}
            decisions["val"][key] = (oof_score, oof_pred, st.probabilistic)
            for k in ("test", "external"):
                P = np.column_stack([s[k]["P"][m] for m in models])
                sc = st.score(params, P)
                pr = sc >= thr
                per[k] = metrics(s[k]["y"], sc, pr, st.probabilistic)
                decisions[k][key] = (sc, pr, st.probabilistic)
            if st.probabilistic:
                reliab[key] = {"val_oof": reliability(yv, oof_score), "test": reliability(s["test"]["y"],
                               decisions["test"][key][0])}
            rows.append({"key": key, "config": cfg, "models": models, "strategy": st.key, "label": st.label,
                         "family": st.family, "threshold": thr, "threshold_tuned": st.threshold is None,
                         "probabilistic": st.probabilistic, "calibrated": st.calibrated, **{k: per[k] for k in per}})

    # The app as it is today, unchanged: its saved threshold (chosen on ALL of val, so its val
    # number would be in-sample and isn't reported; three/soft_tuned is its honest val estimate).
    if app_thr is not None:
        key = "three/app_current"
        row = {"key": key, "config": "three", "models": THREE, "strategy": "app_current",
               "label": f"App today: soft vote, threshold {app_thr} (saved)", "family": "soft",
               "threshold": app_thr, "threshold_tuned": True, "probabilistic": True, "calibrated": False,
               "val": None}
        for k in ("test", "external"):
            sc = np.column_stack([s[k]["P"][m] for m in THREE]).mean(axis=1)
            row[k] = metrics(s[k]["y"], sc, sc >= app_thr)
            decisions[k][key] = (sc, sc >= app_thr, True)
        rows.append(row)

    # Confidence intervals (domain-clustered) and paired differences against the baseline.
    boot = {k: cluster_bootstrap(s[k]["y"], {n: d[1] for n, d in decisions[k].items()}, s[k]["domain"],
                                 BASELINE, bootstrap, seed + i) for i, k in enumerate(SPLITS)}

    # Selection: validation only, rule fixed in advance.
    cand = [r for r in rows if r["val"] is not None]
    best = max(cand, key=lambda r: r["val"]["f1"])
    simplicity = lambda r: (len(r["models"]), FAMILY_RANK[r["family"]], r["threshold_tuned"])
    ties = [r for r in cand if r["val"]["f1"] >= best["val"]["f1"] - F1_TOLERANCE]
    deployable = lambda r: "random_forest" not in r["models"] or data["has_rf_artifact"]
    recommended = min(ties, key=simplicity)
    dep = [r for r in cand if deployable(r)]
    best_dep = max(dep, key=lambda r: r["val"]["f1"])
    recommended_dep = min([r for r in dep if r["val"]["f1"] >= best_dep["val"]["f1"] - F1_TOLERANCE],
                          key=simplicity)
    best_by_cfg = {cfg: max([r for r in cand if r["config"] == cfg], key=lambda r: r["val"]["f1"])["key"]
                   for cfg in configs}

    focus = list(dict.fromkeys(k for k in ["three/app_current", BASELINE, recommended["key"],
                                           recommended_dep["key"], best["key"],
                                           *best_by_cfg.values()] if k in decisions["test"]))
    allow = {"note": ALLOWLIST_NOTE,
             "overlap": {k: allowlist_overlap(s[k]) for k in SPLITS},
             "views": {k: {key: allowlist_views(s[k], *decisions[k][key]) for key in focus}
                       for k in ("test", "external")}}

    baseline_thr = fitted.get(BASELINE, {}).get("threshold")
    return {
        "selection_rule": SELECTION_RULE,
        "folds": folds, "seed": seed,
        "checks": {**data_checks(data),
                   "baseline_reproduces_app_threshold": (None if app_thr is None or baseline_thr is None
                                                         else abs(baseline_thr - app_thr) < 1e-9),
                   "app_threshold": app_thr, "baseline_threshold_refit_on_val": baseline_thr},
        "configs": configs,
        "rows": rows,
        "fitted_on_val": fitted,
        "bootstrap": boot,
        "selection": {"val_best": best["key"], "val_best_by_config": best_by_cfg,
                      "tied_with_best": [r["key"] for r in ties], "recommended": recommended["key"],
                      "recommended_is_deployable": deployable(recommended),
                      "recommended_deployable": recommended_dep["key"]},
        "allowlist": allow,
        "reliability": reliab,
        "caveats": [
            "LightGBM stopped adding trees, and the CNN kept its best epoch, by validation ROC-AUC, so "
            "their val probabilities are slightly optimistic; stacking may lean a little on them.",
            "Val numbers are out-of-fold (5 domain-grouped folds); test/external use one combiner "
            "fitted on all of val.",
            "The app's look-alike / mixed-alphabet rules and allowlist_extra.txt are not part of these "
            "numbers (as in training); they only add flags or a few brand domains on top.",
            "The shared-platform exceptions to the allowlist were chosen by looking at the datasets; "
            "whether test rows were part of that can't be checked from the export.",
        ],
    }


# ---------------------------------------------------------------- dashboard
MODEL_LABELS = {"logreg_char": "Logistic Regression", "lightgbm": "LightGBM", "random_forest": "Random Forest",
                "char_cnn": "Character CNN"}
# FPR grid for the ROC curves: dense where phishing detectors operate (low false-positive rates).
ROC_GRID = np.unique(np.round(np.concatenate([np.linspace(0, 0.1, 51), np.linspace(0.1, 1, 46)]), 4))


def roc_points(y, score) -> list:
    """The ROC curve sampled on ROC_GRID: [[fpr, tpr], ...], small enough to ship with the app."""
    fpr, tpr, _ = roc_curve(y, score)
    return [[float(f), round(float(t), 4)] for f, t in zip(ROC_GRID, np.interp(ROC_GRID, fpr, tpr))]


def _operating(y, score, pred, label, threshold, kind) -> dict:
    m = metrics(y, score, pred)
    return {"label": label, "kind": kind, "threshold": threshold, "roc_auc": m["roc_auc"],
            "confusion": {k: m[k] for k in ("tp", "fp", "tn", "fn")},
            "metrics": {k: m[k] for k in ("accuracy", "precision", "recall", "f1", "fpr")},
            "roc": roc_points(y, score)}


def dashboard_summary(data, res) -> dict:
    """Everything /dashboard shows, computed from the export: nothing typed in by hand."""
    s, app_thr = data["splits"], res["checks"]["app_threshold"]
    voting = (data["app_ensemble"] or {}).get("models", THREE)
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "source": {"rows": res["checks"]["rows"], "phishing_rate": res["checks"]["phishing_rate"],
                      "tranco_list": data["manifest"].get("tranco_list"),
                      "alignment": res["checks"]["alignment"], "models": data["models"],
                      "external_rows_on_train_domains": res["checks"]["external_rows_on_train_domains"]},
           "app": {"models": voting, "threshold": app_thr},
           "splits": {}}
    for k in ("test", "external"):
        d, y = s[k], s[k]["y"]
        rows = [_operating(y, d["P"][m], d["P"][m] >= 0.5, MODEL_LABELS.get(m, m), 0.5, "model")
                | {"name": m} for m in data["models"]]
        if app_thr is not None:
            ens = np.column_stack([d["P"][m] for m in voting]).mean(axis=1)
            rows.append(_operating(y, ens, ens >= app_thr, f"Ensemble (average of {len(voting)})", app_thr,
                                   "ensemble") | {"name": "ensemble"})
            al = d["allowlisted"]
            rows.append(_operating(y, np.where(al, 0.0, ens), (ens >= app_thr) & ~al, "App (ensemble + allowlist)",
                                   app_thr, "app") | {"name": "app"})
        out["splits"][k] = {"rows": int(d["n"]), "phishing": int(y.sum()), "models": rows}
    out["strategies"] = [{"key": r["key"], "label": r["label"], "family": r["family"], "config": r["config"],
                          "threshold": r["threshold"],
                          **{k: (None if r.get(k) is None else
                                 {"f1": r[k]["f1"], "precision": r[k]["precision"], "recall": r[k]["recall"],
                                  "fpr": r[k]["fpr"],
                                  "f1_ci": res["bootstrap"].get(k, {}).get("per_strategy", {}).get(r["key"], {})
                                  .get("f1_ci")}) for k in SPLITS}}
                         for r in res["rows"]]
    out["selection"] = {**res["selection"], "rule": res["selection_rule"], "baseline": BASELINE,
                        "folds": res["folds"]}
    out["allowlist"] = {"size_note": ALLOWLIST_NOTE, "overlap": res["allowlist"]["overlap"],
                        "effect": {k: {"before": v["three/app_current"]["models_only"],
                                       "after": v["three/app_current"]["with_allowlist"],
                                       "excl_tranco_before": v["three/app_current"]["models_only_excl_tranco"],
                                       "excl_tranco_after": v["three/app_current"]["with_allowlist_excl_tranco"],
                                       **v["three/app_current"]["allowlist_effect"]}
                                   for k, v in res["allowlist"]["views"].items() if "three/app_current" in v}}
    return out


# ------------------------------------------------------------------- output
def _f(v, nd=4):
    return "" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def _ci(b, key, split, field="f1_ci"):
    c = b.get(split, {}).get("per_strategy", {}).get(key, {}).get(field)
    return f"[{c[0]:.4f}, {c[1]:.4f}]" if c else ""


def _table(head, body):
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in body]
    return "\n".join(lines)


def _clean(o):
    """JSON-safe: numpy scalars to Python, NaN/inf to null."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.integer, np.bool_)):
        return o.item()
    return o


def write_report(res: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows, boot, chk, sel = res["rows"], res["bootstrap"], res["checks"], res["selection"]
    md = ["# Ensemble evaluation (Phase 5)", "",
          "All combiners, calibrators and thresholds were fitted on **validation only**. Validation numbers "
          f"are out-of-fold ({res['folds']} folds grouped by domain). Test and external were scored once with "
          "the frozen result. Intervals are 95% bootstrap intervals over domains. "
          "Nothing in `artifacts/` was changed.", ""]

    md += ["## 1. Data checks", ""]
    md.append("**Problems: none.**" if not chk["problems"] else
              "**Problems found:**\n" + "\n".join(f"- {p}" for p in chk["problems"]))
    md += ["", f"- Rows: {chk['rows']}; phishing share: {chk['phishing_rate']}",
           f"- Models in export: {', '.join(chk['models'])}. Random Forest predictions: "
           f"{'yes' if chk['random_forest_predictions'] else 'no'}; original `random_forest.joblib`: "
           f"{'yes' if chk['random_forest_artifact'] else 'no'}",
           f"- Row alignment against training metrics: {chk['alignment'] or 'not recorded'}",
           f"- Domain overlap train/val/test (from Colab): {chk['manifest_domain_overlap']}",
           f"- Domain overlap here: {chk['domain_overlap']}; identical URLs: {chk['url_overlap']}",
           f"- External rows whose domain is also in train: {chk['external_rows_on_train_domains']}",
           f"- Re-fitting the app's recipe (3-model soft vote, threshold tuned on all of val) gives threshold "
           f"{chk['baseline_threshold_refit_on_val']} (app: {chk['app_threshold']}): "
           f"{'reproduced' if chk['baseline_reproduces_app_threshold'] else 'NOT reproduced'}", ""]

    md += ["## 2. Selection (validation only)", "", res["selection_rule"], "",
           f"- Best validation F1: **{sel['val_best']}**",
           f"- Best per configuration: {sel['val_best_by_config']}",
           f"- Within {F1_TOLERANCE} of the best: {', '.join(sel['tied_with_best'])}",
           f"- **Recommended by the rule: {sel['recommended']}**"
           + ("" if sel["recommended_is_deployable"] else " (needs random_forest.joblib, which is missing)"),
           *([] if sel["recommended_is_deployable"] else
             [f"- **Recommended among what the app can run today: {sel['recommended_deployable']}**"]),
           "", "This is a recommendation for review. `artifacts/ensemble.json` is unchanged.", ""]

    for cfg, models in res["configs"].items():
        md += [f"## 3{'a' if cfg == 'three' else 'b'}. {len(models)}-model configuration ({', '.join(models)})", ""]
        sub = [r for r in rows if r["config"] == cfg]
        for split, title in [("val", "Validation (out-of-fold): the selection basis"),
                             ("test", "Internal test (unseen domains, same sources)"),
                             ("external", "External test (different dataset, never trained on)")]:
            body = []
            for r in sub:
                m = r.get(split)
                if m is None:
                    continue
                delta = _ci(boot, r["key"], split, "delta_f1_vs_baseline_ci")
                body.append([r["label"], _f(r["threshold"], 3), _f(m["f1"]), _ci(boot, r["key"], split),
                             delta or ("baseline" if r["key"] == BASELINE else ""),
                             _f(m["precision"]), _f(m["recall"]), _f(m["fpr"]), _f(m["roc_auc"]), _f(m["pr_auc"])])
            md += [f"### {title}", "", _table(["strategy", "thr", "F1", "F1 95% CI", "ΔF1 vs baseline 95% CI",
                                               "precision", "recall", "FPR", "ROC-AUC", "PR-AUC"], body), ""]
        body = [[r["label"], _f(r["val"]["brier"]), _f(r["val"]["ece"]), _f(r["test"]["brier"]),
                 _f(r["test"]["ece"]), _f(r["external"]["brier"]), _f(r["external"]["ece"])]
                for r in sub if r["probabilistic"] and r.get("val")]
        md += ["### Calibration of the scores (lower is better)", "",
               _table(["strategy", "val Brier", "val ECE", "test Brier", "test ECE", "external Brier",
                       "external ECE"], body), ""]

    md += ["## 4. Fitted on validation", ""]
    for key, p in res["fitted_on_val"].items():
        extra = {k: v for k, v in p.items() if k not in ("threshold", "fold_thresholds")}
        md.append(f"- `{key}`: threshold {p['threshold']} (per fold {p['fold_thresholds']})"
                  + (f"; {extra}" if extra else ""))
    md.append("")

    al = res["allowlist"]
    md += ["## 5. Allowlist overlap", "", al["note"], ""]
    body = []
    for split, o in al["overlap"].items():
        for src, b in o["by_source"].items():
            body.append([split, src, f"{b['rows']:,}", f"{b['allowlisted']:,}", f"{b['allowlisted_legit']:,}",
                         f"{b['allowlisted_phishing']:,}"])
    md += [_table(["split", "source", "rows", "allowlisted", "of which legit", "of which phishing"], body), ""]
    for split in ("test", "external"):
        body = []
        for key, v in al["views"][split].items():
            e = v["allowlist_effect"]
            fx = lambda m: f"{_f(m['f1'])} · {_f(m['fpr'])}"
            body.append([key, fx(v["models_only"]), fx(v["with_allowlist"]), fx(v["models_only_excl_tranco"]),
                         fx(v["with_allowlist_excl_tranco"]), fx(v["models_only_not_allowlisted"]),
                         e["false_positives_removed"], e["phishing_hidden"]])
        md += [f"### {split}: F1 · false-positive rate, with and without the allowlist", "",
               _table(["strategy", "models only", "+allowlist", "models only, no tranco rows",
                       "+allowlist, no tranco rows", "models only, rows not allowlisted",
                       "false alarms removed", "phishing hidden"], body), ""]

    md += ["## 6. Caveats", ""] + [f"- {c}" for c in res["caveats"]]
    (out / "report.md").write_text("\n".join(md) + "\n")

    with open(out / "results.csv", "w", newline="") as f:
        w = csv.writer(f)
        cols = ["precision", "recall", "f1", "fpr", "accuracy", "roc_auc", "pr_auc", "brier", "ece",
                "tp", "fp", "tn", "fn"]
        w.writerow(["key", "config", "strategy", "threshold", "split", *cols, "f1_ci_low", "f1_ci_high"])
        for r in rows:
            for split in SPLITS:
                m = r.get(split)
                if m is None:
                    continue
                c = boot.get(split, {}).get("per_strategy", {}).get(r["key"], {}).get("f1_ci", [None, None])
                w.writerow([r["key"], r["config"], r["strategy"], r["threshold"], split,
                            *[m[k] for k in cols], *c])

    (out / "results.json").write_text(json.dumps(_clean(res), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", help="validation_export.zip (or the unzipped folder)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "outputs" / "ensemble_evaluation"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--bootstrap", type=int, default=1000, help="resamples for the intervals (0 = none)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-problems", action="store_true", help="report even if the data checks fail")
    ap.add_argument("--publish", metavar="DIR", help="also write evaluation.json + evaluation.md for the app "
                                                     "(the app reads ../reports/)")
    args = ap.parse_args()

    # The local scikit-learn / SciPy pair warns about an unused solver option on every fit.
    warnings.filterwarnings("ignore", message="Unknown solver options")
    data = load_export(args.export)
    problems = data_checks(data)["problems"]
    if problems and not args.allow_problems:
        raise SystemExit("Data checks failed, nothing evaluated:\n  " + "\n  ".join(problems)
                         + "\n(--allow-problems to report anyway)")
    res = evaluate(data, args.folds, args.bootstrap, args.seed)
    write_report(res, Path(args.out))
    if args.publish:
        pub = Path(args.publish)
        pub.mkdir(parents=True, exist_ok=True)
        (pub / "evaluation.json").write_text(json.dumps(_clean(dashboard_summary(data, res)), separators=(",", ":")))
        (pub / "evaluation.md").write_text((Path(args.out) / "report.md").read_text())
        print(f"published: {pub / 'evaluation.json'}, {pub / 'evaluation.md'}")
    sel = res["selection"]
    print(f"configurations: {', '.join(res['configs'])}; strategies: {len(res['rows'])}")
    print(f"best on validation: {sel['val_best']}; recommended by the rule: {sel['recommended']}"
          f"; deployable today: {sel['recommended_deployable']}")
    print(f"report: {Path(args.out) / 'report.md'}")


if __name__ == "__main__":
    main()
