"""
common.py: things every training script shares: paths, loading the data splits,
saving each model's predictions, metrics, and the sanity-check URLs.

Folder layout (all relative to this training/ folder):
    data/                 downloaded datasets + splits.pkl (made by prepare_data.py)
    artifacts/            trained models: what the Flask app needs
    outputs/predictions/  each model's probabilities on val/test/external (for comparing)
    outputs/reports/      comparison tables and plots
"""
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
SPLITS_FILE = DATA_DIR / "splits.pkl"
ALLOWLIST_FILE = DATA_DIR / "allowlist.txt"
ARTIFACTS_DIR = BASE / "artifacts"
PRED_DIR = BASE / "outputs" / "predictions"
REPORT_DIR = BASE / "outputs" / "reports"

SEED = 42
THRESHOLD = 0.5
EVAL_SPLITS = ("val", "test", "external")

# Hand-picked URLs: the ones that broke the old project, plus made-up phishing
# look-alikes. 0 = legit, 1 = phishing. Add your own.
SANITY = [
    ("google.com", 0), ("https://www.github.com/login", 0), ("flipkart.com", 0),
    ("https://accounts.google.com/signin/v2/identifier", 0), ("amazon.in/gp/cart/view.html", 0),
    ("https://en.wikipedia.org/wiki/Phishing", 0), ("stackoverflow.com/questions/231767", 0),
    ("https://docs.python.org/3/library/os.html", 0), ("youtube.com/watch?v=dQw4w9WgXcQ", 0),
    ("https://www.paypal.com/signin", 0), ("netflix.com/browse", 0), ("linkedin.com/in/someone", 0),
    ("paypal-secure-login.verify-account.xyz/signin", 1), ("http://192.168.13.7/bank/update.php", 1),
    ("appleid.apple.com.verify-session.top/login", 1), ("secure-chase-online.com.account-update.info", 1),
    ("login.microsoftonline.com.secure-auth.tk/owa", 1), ("netflix-billing-update.com/payment", 1),
    ("amaz0n-security-alert.com/verify?id=8823", 1), ("dropbox.com.file-share.ga/document.php", 1),
    ("xn--pple-43d.com/login", 1), ("caseid100893457.firebaseapp.com", 1),
]
SANITY_URLS = [u for u, _ in SANITY]


def load_splits() -> dict:
    """{'train'|'val'|'test'|'external': DataFrame[url, y, ...]}"""
    if not SPLITS_FILE.exists():
        raise SystemExit(f"{SPLITS_FILE} not found. Run `python prepare_data.py` first.")
    return pd.read_pickle(SPLITS_FILE)


def metric_row(y_true, p, thr: float = THRESHOLD) -> dict:
    pred = (np.asarray(p) >= thr).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, p),
    }


class Timer:
    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *exc):
        self.seconds = time.time() - self.start


def save_predictions(name: str, splits: dict, probs: dict, sanity_probs, train_seconds: float,
                     versions: dict, params: dict) -> None:
    """Store one model's outputs so compare_models.py can compare all models later.

    probs: {'val'|'test'|'external': array of P(phishing)}, aligned with splits[...] rows.
    """
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PRED_DIR / f"{name}.npz", sanity=np.asarray(sanity_probs, dtype=np.float32),
                        **{k: np.asarray(probs[k], dtype=np.float32) for k in EVAL_SPLITS})
    info = {
        "model": name,
        "train_seconds": round(train_seconds, 1),
        "rows": {k: len(v) for k, v in splits.items()},
        "metrics": {k: metric_row(splits[k]["y"].to_numpy(), probs[k]) for k in EVAL_SPLITS},
        "params": params,
        "versions": {**versions, "python": platform.python_version()},
    }
    (PRED_DIR / f"{name}.json").write_text(json.dumps(info, indent=2, default=str))

    m = info["metrics"]
    print(f"\n[{name}] trained in {train_seconds:.0f}s")
    print(pd.DataFrame(m).T.round(4).to_string())
