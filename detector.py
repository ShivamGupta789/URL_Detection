"""
Phishing URL detector: loads the models trained in training/ and scores URLs.

Final decision (same as training/compare_models.py, "final+allowlist"):
    1. URL on a well-known domain (allowlist.txt) and not a shared platform -> legit
    2. otherwise average P(phishing) of the models in ensemble.json
       (logreg_char, lightgbm, char_cnn) and compare it with the tuned threshold
    3. two rules (brand look-alike, mixed alphabets) can flag a URL the models missed

The work is split over the phishguard/ package, one module per stage:
    preprocess  input validation        models     loading + running each model
    aggregate   combining the scores    rules      warning signs
    anatomy     URL parts               explain    per-model contributions (XAI)
This class ties them together and keeps the interface the app and tests use.
"""
import importlib
import json
import logging
import sys
from pathlib import Path

from phishguard import anatomy as _anatomy
from phishguard import explain as _explain
from phishguard import preprocess, rules, sanity
from phishguard.aggregate import ModelsUnavailable, soft_vote
from phishguard.models import MODEL_INFO, ModelRegistry
from phishguard.preprocess import InvalidURL
from phishguard.rules import EXTRA_BRANDS

log = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_LABELS = {name: info["label"] for name, info in MODEL_INFO.items()}

__all__ = ["PhishingDetector", "InvalidURL", "ModelsUnavailable", "MODEL_LABELS"]


class PhishingDetector:
    def __init__(self, model_dir, extra_allowlist=None):
        self.model_dir = Path(model_dir)
        if not (self.model_dir / "ensemble.json").exists():
            raise FileNotFoundError(
                f"No models in {self.model_dir}. Unzip phishing_models.zip there (see README.md).")
        # The pickled pipelines refer to the module "url_features", so it must be
        # importable from the model folder (it is exported next to the models).
        if str(self.model_dir) not in sys.path:
            sys.path.insert(0, str(self.model_dir))
        self.uf = importlib.import_module("url_features")
        self.brands = tuple(dict.fromkeys((*self.uf.BRANDS, *EXTRA_BRANDS)))

        self.config = json.loads((self.model_dir / "ensemble.json").read_text())
        if self.config.get("method") != "soft_vote":
            raise ValueError(f"Unsupported ensemble method: {self.config.get('method')}")
        self.model_names = list(self.config["models"])
        self.threshold = float(self.config["threshold"])
        self.allowlist = frozenset((self.model_dir / self.config["allowlist"]).read_text().split())
        # Official sites of brands the models know (see url_features.BRANDS) that aren't in the
        # top-10k list, e.g. hdfcbank.com. Edit allowlist_extra.txt to add more.
        extra = Path(extra_allowlist) if extra_allowlist else BASE_DIR / "allowlist_extra.txt"
        if extra.exists():
            lines = (l.split("#", 1)[0].strip().lower() for l in extra.read_text().splitlines())
            self.allowlist |= frozenset(l for l in lines if l)
        meta_file = self.model_dir / "metadata.json"
        self.metadata = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        self._sanity = None

        self.registry = ModelRegistry(self.model_dir, self.model_names, self.uf)
        log.info("loaded models %s (threshold %.2f, %d allowlisted domains)%s",
                 [n for n in self.registry.names if n in self.registry.models], self.threshold,
                 len(self.allowlist),
                 f"; NOT loaded: {sorted(self.registry.load_errors)}" if self.registry.load_errors else "")

    # ------------------------------------------------------------------ input
    def clean(self, url) -> str:
        """Validate user input and rewrite it in a standard form (see phishguard.preprocess)."""
        return preprocess.clean(url, self.uf._extract)

    def dns_host(self, url) -> str:
        """The host name a browser would look up in DNS for this URL ('' for raw IP addresses)."""
        return preprocess.dns_host(self.clean(url))

    # ---------------------------------------------------------------- scoring
    def model_scores(self, urls) -> dict:
        """P(phishing) from each loaded model for a list of URLs: {name: array}."""
        return self.registry.scores(urls)

    def predict(self, url) -> dict:
        """Full analysis of one URL. Raises InvalidURL, or ModelsUnavailable if too few models work."""
        original = url.strip() if isinstance(url, str) else url
        url = self.clean(url)
        results = self.registry.run(url)
        agg = soft_vote(results, self.model_names, self.threshold)
        model_prob = agg["score"]
        allowlisted = self.uf.is_allowlisted(url, self.allowlist)
        probability = 0.0 if allowlisted else model_prob
        reasons = self.reasons(url, allowlisted)
        # Brand look-alikes and mixed alphabets are near-certain impersonation, so these rules
        # flag the URL even when the models' average is below the threshold.
        rule_flag = not allowlisted and any(r.get("rule") for r in reasons)
        is_phishing = probability >= self.threshold or rule_flag

        if is_phishing:
            verdict = "phishing"
        elif not allowlisted and any(r["level"] == "high" for r in reasons):
            verdict = "suspicious"      # models say legit, but there is a strong warning sign
        else:
            verdict = "safe"

        return {
            "url": original,
            "checked": url,
            "normalized": self.uf.normalize_url(url),
            "domain": self.uf.registered_domain(url),
            "verdict": verdict,
            "is_phishing": bool(is_phishing),
            "flagged_by_rule": bool(rule_flag and probability < self.threshold),
            "probability": round(probability, 4),
            "model_probability": round(model_prob, 4),
            "threshold": self.threshold,
            "allowlisted": bool(allowlisted),
            "models": [{**r, "probability": None if r["probability"] is None else round(r["probability"], 4)}
                       for r in results],
            "aggregation": {**agg, "score": round(agg["score"], 4),
                            "allowlist_override": bool(allowlisted),
                            "rule_override": bool(rule_flag and probability < self.threshold)},
            "reasons": reasons,
            "parts": self.anatomy(url),
        }

    # ------------------------------------------------------------ explanation
    def explain(self, url) -> dict:
        """What each model saw and what pushed its score (see phishguard.explain). Never raises
        for a model failure; each model's explanation has its own status."""
        return _explain.explain(self.registry, self.clean(url))

    def reasons(self, url, allowlisted=False) -> list:
        """Human-readable warning signs, most serious first. level: high | medium | info."""
        return rules.reasons(url, self.uf, self.brands, allowlisted)

    def anatomy(self, url) -> list:
        """Labelled URL parts that join back into the cleaned URL (see phishguard.anatomy)."""
        return _anatomy.anatomy(self.clean(url), self.uf._extract)

    # ------------------------------------------------------------------- info
    def info(self) -> dict:
        m = self.metadata.get("metrics", {})
        pick = lambda split, row: {k: m.get(split, {}).get(row, {}).get(k)
                                   for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}
        return {
            "models": [{"name": n, "label": MODEL_LABELS.get(n, n)} for n in self.model_names],
            "model_status": self.registry.status(),
            "threshold": self.threshold,
            "n_features": len(self.uf.FEATURE_NAMES),
            "allowlist_size": len(self.allowlist),
            "trained_at": self.metadata.get("trained_at"),
            "rows": self.metadata.get("rows", {}),
            "synthetic_train_rows": self.metadata.get("synthetic_train_rows"),
            # Models alone, and with the allowlist. The allowlist numbers are partly circular
            # (Tranco domains are both the allowlist and legit test rows), so the models-only
            # numbers are the headline. See training/evaluate_ensembles.py.
            "metrics": {"internal_test": pick("test", "final"), "external_test": pick("external", "final")},
            "metrics_with_allowlist": {"internal_test": pick("test", "final+allowlist"),
                                       "external_test": pick("external", "final+allowlist")},
        }

    def sanity_check(self) -> dict:
        """The hand-picked links through the live app. Computed once: the models don't change
        while the app runs."""
        if self._sanity is None:
            self._sanity = sanity.run(self)
        return self._sanity

    def feature_importance(self, top: int = 15) -> list:
        """LightGBM's total split gain per feature, read from the loaded model (share of all gain)."""
        model = self.registry.models.get("lightgbm")
        if model is None:
            return []
        gain = dict(model.steps)["clf"].booster_.feature_importance("gain")
        total = float(gain.sum()) or 1.0
        rows = [{"name": n, "label": _explain.FEATURE_LABELS.get(n, n), "share": round(float(g) / total, 4)}
                for n, g in zip(self.uf.FEATURE_NAMES, gain)]
        return sorted(rows, key=lambda r: r["share"], reverse=True)[:top]

    def report(self) -> dict:
        """Per-model test metrics from training (metadata.json), for the insights page."""
        m = self.metadata.get("metrics", {})
        order = ["logreg_char", "lightgbm", "random_forest", "char_cnn", "final", "final+allowlist"]
        labels = {**MODEL_LABELS, "random_forest": "Random Forest (not in final)",
                  "final": "Final: average of 3", "final+allowlist": "Final + allowlist (the app)"}
        keys = ("accuracy", "precision", "recall", "f1", "roc_auc")
        return {
            "models": [{"name": n, "label": labels.get(n, n),
                        "internal": {k: m.get("test", {}).get(n, {}).get(k) for k in keys},
                        "external": {k: m.get("external", {}).get(n, {}).get(k) for k in keys}}
                       for n in order if n in m.get("test", {})],
            "sanity": self.metadata.get("sanity_correct", {}),
        }
