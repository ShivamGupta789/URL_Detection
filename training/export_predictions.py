"""
Export every model's probabilities on val / test / external, next to the true labels,
so the ensemble can be analysed outside Colab (hard vote, calibration, stacking, ...).

Run on Colab after the training cells (same /content/training folder):

    python export_predictions.py              # uses outputs/predictions/*.npz from training
    python export_predictions.py --recompute  # session was reset: predict again with the
                                              # saved models in artifacts/ (no training)

Writes outputs/validation_export.zip containing:
    predictions_val.csv.gz, predictions_test.csv.gz, predictions_external.csv.gz
        url, domain, source, allowlisted, y (1 = phishing), one probability column per model
    sanity.csv              the 22 hand-picked URLs with every model's probability
    manifest.json           row counts, label counts, metrics re-computed from the exported
                            probabilities (to prove the rows line up), versions, file hashes
    random_forest.joblib    the original Random Forest model, if it still exists here

Nothing is trained or changed. The script only reads existing files.
"""
import argparse
import hashlib
import json
import platform
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from common import (ALLOWLIST_FILE, ARTIFACTS_DIR, BASE, EVAL_SPLITS, PRED_DIR, SANITY, load_splits,
                    metric_row)
from url_features import is_allowlisted

MODELS = ["logreg_char", "lightgbm", "random_forest", "char_cnn"]
OUT_DIR = BASE / "outputs" / "validation_export"
ZIP_PATH = BASE / "outputs" / "validation_export.zip"
# Row counts of the training run the app's models come from (artifacts/metadata.json).
EXPECTED_ROWS = {"train": 557426, "val": 62622, "test": 168774, "external": 74264}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def saved_predictions(name, splits):
    """Probabilities the training script saved. None if the file is missing."""
    path = PRED_DIR / f"{name}.npz"
    if not path.exists():
        return None
    data = np.load(path)
    for k in EVAL_SPLITS:
        if len(data[k]) != len(splits[k]):
            raise SystemExit(f"{name}: {path.name} has {len(data[k])} {k} rows, splits.pkl has "
                             f"{len(splits[k])}. They come from different data preparations.")
    return {**{k: data[k] for k in EVAL_SPLITS}, "sanity": data["sanity"]}


def recomputed_predictions(name, splits):
    """Predict again with the saved model (no training). None if the model file is missing."""
    urls = {k: splits[k]["url"].tolist() for k in EVAL_SPLITS}
    urls["sanity"] = [u for u, _ in SANITY]
    if name == "char_cnn":
        path = ARTIFACTS_DIR / "char_cnn.onnx"
        if not path.exists():
            return None
        import onnxruntime as ort
        from url_features import onnx_cnn_proba
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return {k: np.concatenate([onnx_cnn_proba(session, u[i:i + 4096]).ravel()
                                   for i in range(0, len(u), 4096)]) for k, u in urls.items()}
    path = ARTIFACTS_DIR / f"{name}.joblib"
    if not path.exists():
        return None
    import joblib
    model = joblib.load(path)
    return {k: model.predict_proba(u)[:, 1] for k, u in urls.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true",
                    help="predict with the saved models instead of reading outputs/predictions/")
    args = ap.parse_args()

    splits = load_splits()
    rows = {k: len(v) for k, v in splits.items()}
    if rows != EXPECTED_ROWS:
        print(f"WARNING: row counts {rows} differ from the training run behind the app's models "
              f"{EXPECTED_ROWS}. The data was prepared differently (e.g. a dataset was updated), "
              f"so these predictions won't match the app's evaluation exactly.")

    probs, missing, origin = {}, [], {}
    for name in MODELS:
        p = None if args.recompute else saved_predictions(name, splits)
        origin[name] = "saved during training"
        if p is None:
            p = recomputed_predictions(name, splits)
            origin[name] = "re-predicted from the saved model"
        if p is None:
            missing.append(name)
            print(f"MISSING: {name}: no predictions in {PRED_DIR} and no model file in {ARTIFACTS_DIR}")
            continue
        probs[name] = p
        print(f"{name}: {origin[name]}")
    if not probs:
        raise SystemExit("No model predictions found. Run this in the folder where the models were trained.")

    allowlist = frozenset(ALLOWLIST_FILE.read_text().split()) if ALLOWLIST_FILE.exists() else frozenset()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"rows": rows, "expected_rows": EXPECTED_ROWS, "models": list(probs), "missing": missing,
                "origin": {m: origin[m] for m in probs}, "label_meaning": {"1": "phishing", "0": "legit"},
                "splits": {}, "files": {},
                "versions": {"python": platform.python_version(), "numpy": np.__version__,
                             "pandas": pd.__version__}}

    for k in EVAL_SPLITS:
        df = splits[k]
        out = pd.DataFrame({
            "url": df["url"].to_numpy(),
            "domain": df["group"].to_numpy() if "group" in df else "",
            "source": df["source"].to_numpy() if "source" in df else "",
            "allowlisted": [is_allowlisted(u, allowlist) for u in df["url"]] if allowlist else False,
            "y": df["y"].to_numpy().astype(int),
        })
        for name, p in probs.items():
            out[name] = np.round(np.asarray(p[k], dtype=float), 6)
        path = OUT_DIR / f"predictions_{k}.csv.gz"
        out.to_csv(path, index=False, compression="gzip")
        y = out["y"].to_numpy()
        manifest["splits"][k] = {
            "rows": len(out), "phishing": int(y.sum()), "legit": int((y == 0).sum()),
            "allowlisted": int(out["allowlisted"].sum()),
            # Re-computed from the exported columns. These must match the numbers in
            # outputs/predictions/<model>.json, which proves the rows are aligned with the labels.
            "metrics_at_0.5": {m: {key: round(float(v), 4) for key, v in metric_row(y, out[m]).items()}
                               for m in probs},
        }

    sanity = pd.DataFrame({"url": [u for u, _ in SANITY], "y": [y for _, y in SANITY]})
    for name, p in probs.items():
        sanity[name] = np.round(np.asarray(p["sanity"], dtype=float), 6)
    sanity.to_csv(OUT_DIR / "sanity.csv", index=False)

    for name in MODELS:
        info = PRED_DIR / f"{name}.json"
        if info.exists():
            manifest.setdefault("training_metrics", {})[name] = json.loads(info.read_text())["metrics"]

    rf = ARTIFACTS_DIR / "random_forest.joblib"
    manifest["random_forest_artifact"] = rf.exists()
    files = sorted(OUT_DIR.iterdir())
    for f in files:
        manifest["files"][f.name] = sha256(f)
    if rf.exists():
        manifest["files"]["random_forest.joblib"] = sha256(rf)
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))

    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT_DIR.iterdir()):
            z.write(f, f.name)
        if rf.exists():
            z.write(rf, rf.name)

    print(f"\nwrote {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1e6:.1f} MB)")
    for k, s in manifest["splits"].items():
        print(f"  {k:9s} {s['rows']:>7,} rows  ({s['phishing']:,} phishing, {s['allowlisted']:,} allowlisted)")
    print("  random_forest.joblib:", "INCLUDED (original artifact)" if rf.exists() else "NOT FOUND in this session")
    if missing:
        print("  missing models:", ", ".join(missing))


if __name__ == "__main__":
    main()
