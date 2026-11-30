"""
Stage 3 + explanations: what each model actually saw, and what pushed its score.

Everything here is computed from the trained models themselves; nothing is estimated
by hand or made up:

  logreg_char  EXACT. The model's logit is intercept + sum(tfidf_j * coef_j) over the
               hashed character n-grams of the link. Each n-gram's share is its own term.
  lightgbm     EXACT. LightGBM's built-in TreeSHAP (pred_contrib=True) splits the raw
               score into one contribution per feature plus a base value.
  char_cnn     APPROXIMATE (occlusion). A neural network has no exact split, so each
               character is hidden in turn (replaced by the padding id 0) and the change
               in the model's log-odds is measured. These are real model runs, but the
               changes don't add up to the score, and characters can matter in combination.

Contributions of the two exact methods are in log-odds (the model's raw score before the
sigmoid): positive pushes towards "phishing", negative towards "legit".
"""
from __future__ import annotations

import logging
import math
import warnings
from collections import Counter, defaultdict

import numpy as np
from sklearn.utils import murmurhash3_32

log = logging.getLogger(__name__)

FEATURE_LABELS = {
    "url_len": "Link length", "host_len": "Host name length", "path_len": "Path length",
    "query_len": "Query length", "n_dots": "Dots", "n_hyphens": "Hyphens", "n_underscores": "Underscores",
    "n_slashes": "Slashes", "n_qmarks": "Question marks", "n_equals": "Equals signs", "n_at": "@ signs",
    "n_ampersands": "& signs", "n_percent": "% signs", "n_tildes": "~ signs", "n_digits": "Digits",
    "digit_ratio": "Share of digits", "n_special": "Special characters", "url_entropy": "Randomness of the link",
    "host_entropy": "Randomness of the host", "n_subdomains": "Subdomains", "host_hyphens": "Hyphens in host",
    "host_digits": "Digits in host", "domain_len": "Domain name length", "suffix_len": "Ending length",
    "suspicious_tld": "Cheap / abused ending", "is_ip": "Raw IP address", "has_port": "Explicit port",
    "is_shortener": "Link shortener", "free_hosting": "Free hosting platform", "has_punycode": "Punycode (xn--)",
    "www_inside": "'www' inside the link", "n_suspicious_words": "Phishing words (login, verify, ...)",
    "brand_outside_domain": "Brand name outside the domain", "brand_in_domain_not_exact": "Brand inside a longer domain",
    "brand_lookalike": "Brand with digit swaps", "path_depth": "Path depth", "double_slash_in_path": "'//' in the path",
    "script_extension": "Script / file extension", "n_tokens": "Words in the link",
    "longest_token": "Longest word", "mean_token_len": "Average word length",
}
BINARY_FEATURES = {"suspicious_tld", "is_ip", "has_port", "is_shortener", "free_hosting", "has_punycode",
                   "www_inside", "brand_outside_domain", "brand_in_domain_not_exact", "brand_lookalike",
                   "double_slash_in_path", "script_extension"}


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def _guard(name, fn, *args):
    """Run one explainer; a failure only affects that explainer."""
    try:
        return {"status": "ok", **fn(*args)}
    except Exception:                                   # noqa: BLE001 - isolate each explainer
        log.exception("explanation for %s failed", name)
        return {"status": "error", "error": "No explanation is available for this model on this link."}


# --------------------------------------------------------------- logreg_char
def explain_logreg(pipeline, url: str, top: int = 8) -> dict:
    steps = dict(pipeline.steps)
    normalizer, vec, clf = steps["normalize"], steps["ngrams"], steps["clf"]
    norm = normalizer.transform([url])[0]
    x = pipeline[:-1].transform([url]).tocsr()          # the exact vector the classifier sees
    coef, intercept = clf.coef_[0], float(clf.intercept_[0])
    contrib = {int(j): float(v) * float(coef[j]) for j, v in zip(x.indices, x.data)}
    logit = intercept + sum(contrib.values())

    # Map each hashed column back to the n-grams of this link that land in it (the same
    # murmurhash the HashingVectorizer uses; alternate_sign=False, so the sign is ignored).
    grams = vec.build_analyzer()(norm)
    counts = Counter(grams)
    n = vec.n_features
    col_grams = defaultdict(list)
    for g in counts:
        col_grams[abs(murmurhash3_32(g, seed=0)) % n].append(g)
    if set(col_grams) != set(contrib):
        raise RuntimeError("n-gram hashing doesn't match the model's vectorizer")

    rows = []
    for j, c in contrib.items():
        gs = col_grams[j]
        share = c / len(gs)                              # a rare hash collision: split evenly
        rows += [{"ngram": g, "count": counts[g], "contribution": round(share, 4)} for g in gs]
    rows.sort(key=lambda r: r["contribution"], reverse=True)

    # Per character: every n-gram's contribution spread evenly over the characters it covers.
    # (A display choice; the per-character values still add up to the n-gram total.)
    chars = np.zeros(len(norm))
    lo, hi = vec.ngram_range
    for size in range(lo, hi + 1):
        for i in range(len(norm) - size + 1):
            g = norm[i:i + size]
            j = abs(murmurhash3_32(g, seed=0)) % n
            chars[i:i + size] += contrib[j] / len(col_grams[j]) / counts[g] / size

    return {
        "method": "exact",
        "method_text": "Exact: TF-IDF weight × model coefficient for every character n-gram, in log-odds.",
        "input": norm,
        "ngram_range": [lo, hi],
        "hashed_columns": int(n),
        "ngrams_total": len(grams),
        "ngrams_distinct": len(counts),
        "intercept": round(intercept, 4),
        "logit": round(logit, 4),
        "probability": round(_sigmoid(logit), 4),
        "top_phishing": [r for r in rows if r["contribution"] > 0][:top],
        "top_legit": [r for r in reversed(rows) if r["contribution"] < 0][:top],
        "chars": [round(float(c), 4) for c in chars],
    }


# ------------------------------------------------------------------ lightgbm
def explain_lightgbm(pipeline, url: str, uf) -> dict:
    steps = dict(pipeline.steps)
    x = steps["features"].transform([url])             # the exact 41 values the trees see
    clf = steps["clf"]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names")
        contrib = clf.predict(x, pred_contrib=True)[0]
        raw = float(clf.predict(x, raw_score=True)[0])
    base, per_feature = float(contrib[-1]), contrib[:-1]
    names = list(uf.FEATURE_NAMES)
    features = [{"name": nm, "label": FEATURE_LABELS.get(nm, nm), "value": float(x[0, i]),
                 "binary": nm in BINARY_FEATURES, "contribution": round(float(per_feature[i]), 4)}
                for i, nm in enumerate(names)]
    features.sort(key=lambda f: abs(f["contribution"]), reverse=True)
    return {
        "method": "exact",
        "method_text": "Exact: LightGBM's built-in TreeSHAP values, in log-odds.",
        "base": round(base, 4),
        "logit": round(raw, 4),
        "probability": round(_sigmoid(raw), 4),
        "n_features": len(names),
        "features": [{**f, "value": round(f["value"], 3)} for f in features],
    }


# ------------------------------------------------------------------ char_cnn
def explain_cnn(session, url: str, uf, top: int = 8) -> dict:
    norm = uf.normalize_url(url)
    ids = uf.encode_chars([url])                       # (1, CNN_MAX_LEN), exactly the model input
    length = min(len(norm), uf.CNN_MAX_LEN)
    logits = lambda batch: session.run(None, {"chars": batch})[0].ravel().astype(float)
    z = float(logits(ids)[0])
    deltas = []
    if length:
        batch = np.repeat(ids, length, axis=0)
        batch[np.arange(length), np.arange(length)] = 0     # hide one character per row
        # Measured in log-odds, like the other two models: near 0% or 100% a probability
        # barely moves even when the model's evidence changes a lot.
        deltas = (z - logits(batch)).tolist()               # > 0: this character raised the score
    p = _sigmoid(z)
    order = sorted(range(length), key=lambda i: abs(deltas[i]), reverse=True)
    return {
        "method": "occlusion",
        "method_text": "Approximate: each character hidden in turn and the model re-run. Shows the change "
                       "in log-odds; the changes don't add up to the score.",
        "input": norm[:length],
        "max_len": uf.CNN_MAX_LEN,
        "length": length,
        "truncated": len(norm) > uf.CNN_MAX_LEN,
        "unknown_chars": int((ids[0, :length] == 1).sum()),
        "ids_preview": ids[0, :min(length, 24)].tolist(),
        "logit": round(z, 4),
        "probability": round(p, 4),
        "chars": [round(d, 4) for d in deltas],
        "top": [{"index": i, "char": norm[i], "delta": round(deltas[i], 4)} for i in order[:top]],
    }


# ------------------------------------------------------------------- driver
def explain(registry, url: str) -> dict:
    """Explanations for every loaded model that has an explainer."""
    out = {}
    m = registry.models
    if "logreg_char" in m:
        out["logreg_char"] = _guard("logreg_char", explain_logreg, m["logreg_char"], url)
    if "lightgbm" in m:
        out["lightgbm"] = _guard("lightgbm", explain_lightgbm, m["lightgbm"], url, registry.uf)
    if "char_cnn" in m:
        out["char_cnn"] = _guard("char_cnn", explain_cnn, m["char_cnn"], url, registry.uf)
    return out
