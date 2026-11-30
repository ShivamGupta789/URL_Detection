"""
Export every model's probabilities on val / test / external, next to the true labels,
so the ensemble can be analysed outside Colab (evaluate_ensembles.py).

Run on Colab after the training cells (same /content/training folder):

    python export_predictions.py              # uses outputs/predictions/*.npz from training
    python export_predictions.py --recompute  # session was reset: predict again with the
                                              # saved models in artifacts/ (no training)

Writes outputs/validation_export.zip containing:
    predictions_val.csv.gz, predictions_test.csv.gz, predictions_external.csv.gz
        sample_id   "<split>:<row>", the row's position in data/splits.pkl (never reshuffled)
        url         the normalized URL the models scored
        domain      registered domain; val/test use the exact group the split was made on
        source      dataset the row came from (phiusiil, site_urls, tranco, malicious_urls)
        y           true label, 1 = phishing, 0 = legit
        allowlisted       the app's allowlist rule says "legit" (is_allowlisted)
        allowlist_domain  the registered domain is on the allowlist (before the exceptions)
        domain_in_train   the domain also appears in train (always False for val/test)
        <model>     P(phishing) from each model, one column per model
    train_domains.csv.gz    every train domain with its row / phishing / synthetic counts
                            (no URLs), to check overlap with the other splits
    sanity.csv              the 22 hand-picked URLs with every model's probability
    allowlist.txt, ensemble.json, metadata.json   the exact files behind the app's numbers
    manifest.json           row counts, domain-overlap and alignment checks, metrics recomputed
                            from the exported columns, versions, sha256 of every file
    random_forest.joblib    the original Random Forest model, if it still exists here

Nothing is trained or changed. The script only reads existing files. Train-split
predictions are deliberately NOT exported: nothing downstream may tune on them.
"""
import argparse
import hashlib
import json
import platform
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from common import (ALLOWLIST_FILE, ARTIFACTS_DIR, BASE, DATA_DIR, EVAL_SPLITS, PRED_DIR, SANITY, SEED, SPLITS_FILE,
                    load_splits, metric_row)
from url_features import is_allowlisted, registered_domain

MODELS = ["logreg_char", "lightgbm", "random_forest", "char_cnn"]
OUT_DIR = BASE / "outputs" / "validation_export"
ZIP_PATH = BASE / "outputs" / "validation_export.zip"
# Row counts of the training run the app's models come from (artifacts/metadata.json).
EXPECTED_ROWS = {"train": 557426, "val": 62622, "test": 168774, "external": 74264}
# Metrics recomputed from the export must match the ones saved at training time this closely,
# otherwise the probabilities and the labels are not in the same row order.
ALIGN_TOL = 1e-3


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


def domains_of(df) -> np.ndarray:
    """The split's own grouping column where it has one (val/test/train); computed otherwise."""
    if "group" in df:
        return df["group"].astype(str).to_numpy()
    return df["url"].map(registered_domain).astype(str).to_numpy()


def domain_checks(splits, dom) -> dict:
    """The split was made by registered domain: no domain may be in two of train/val/test."""
    sets = {k: set(v) for k, v in dom.items()}
    pairs = [("train", "val"), ("train", "test"), ("val", "test"),
             ("external", "train"), ("external", "val"), ("external", "test")]
    overlap = {f"{a}&{b}": len(sets[a] & sets[b]) for a, b in pairs}
    # Was the stored group really the registered domain of each URL? (spot check, fast)
    regroup = {}
    for k in ("val", "test"):
        df = splits[k]
        if "group" in df:
            sample = df.sample(min(len(df), 20_000), random_state=SEED)
            regroup[k] = int((sample["url"].map(registered_domain) != sample["group"]).sum())
    ok = all(overlap[f"{a}&{b}"] == 0 for a, b in pairs[:3])
    return {"domain_overlap": overlap, "domains": {k: len(s) for k, s in sets.items()},
            "group_mismatches_in_20k_sample": regroup, "grouping_ok": ok}


def alignment_check(name, out_by_split) -> dict:
    """Compare metrics recomputed from the export with those saved when the model was trained:
    outputs/predictions/<model>.json if this session trained it, otherwise the per-model test /
    external metrics in artifacts/metadata.json (threshold 0.5). A different split, or rows out of
    order, can't reproduce them."""
    info = PRED_DIR / f"{name}.json"
    meta = ARTIFACTS_DIR / "metadata.json"
    if info.exists():
        saved = json.loads(info.read_text())["metrics"]
    elif meta.exists():
        m = json.loads(meta.read_text()).get("metrics", {})
        saved = {k: m[k][name] for k in ("test", "external") if name in m.get(k, {})}
        saved = {k: {key: v[key] for key in ("accuracy", "precision", "recall", "f1", "roc_auc")}
                 for k, v in saved.items()}
    else:
        return {"status": "no training metrics to compare with"}
    if not saved:
        return {"status": "no training metrics to compare with"}
    diffs = {}
    for k, out in out_by_split.items():
        if k in saved:
            now = metric_row(out["y"].to_numpy(), out[name].to_numpy())
            diffs[k] = round(max(abs(now[m] - saved[k][m]) for m in now), 6)
    return {"status": "ok" if all(d <= ALIGN_TOL for d in diffs.values()) else "MISMATCH",
            "max_abs_diff": diffs}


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
    if not allowlist:
        print(f"WARNING: {ALLOWLIST_FILE} not found: the allowlist columns will all be False.")
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    dom = {k: domains_of(v) for k, v in splits.items()}
    train_domains = set(dom["train"])
    checks = domain_checks(splits, dom)
    manifest = {"rows": rows, "expected_rows": EXPECTED_ROWS, "models": list(probs), "missing": missing,
                "origin": {m: origin[m] for m in probs}, "label_meaning": {"1": "phishing", "0": "legit"},
                "seed": SEED, "splits_sha256": sha256(SPLITS_FILE), "checks": checks,
                "splits": {}, "alignment": {}, "files": {},
                "versions": {"python": platform.python_version(), "numpy": np.__version__,
                             "pandas": pd.__version__}}

    out_by_split = {}
    for k in EVAL_SPLITS:
        df = splits[k]
        out = pd.DataFrame({
            "sample_id": [f"{k}:{i}" for i in range(len(df))],
            "url": df["url"].to_numpy(),
            "domain": dom[k],
            "source": df["source"].to_numpy() if "source" in df else "",
            "y": df["y"].to_numpy().astype(int),
            "allowlisted": [is_allowlisted(u, allowlist) for u in df["url"]] if allowlist else False,
            "allowlist_domain": pd.Series(dom[k]).isin(allowlist).to_numpy(),
            "domain_in_train": pd.Series(dom[k]).isin(train_domains).to_numpy(),
        })
        for name, p in probs.items():
            out[name] = np.asarray(p[k], dtype=np.float64)
        out.to_csv(OUT_DIR / f"predictions_{k}.csv.gz", index=False, compression="gzip", float_format="%.8g")
        out_by_split[k] = out
        y = out["y"].to_numpy()
        manifest["splits"][k] = {
            "rows": len(out), "phishing": int(y.sum()), "legit": int((y == 0).sum()),
            "domains": int(out["domain"].nunique()),
            "allowlisted": int(out["allowlisted"].sum()),
            "allowlisted_by_source_and_label": {
                f"{s}|{'phishing' if l else 'legit'}": int(n)
                for (s, l), n in out[out["allowlisted"]].groupby(["source", "y"]).size().items()},
            "domain_in_train": int(out["domain_in_train"].sum()),
            "metrics_at_0.5": {m: {key: round(float(v), 4) for key, v in metric_row(y, out[m]).items()}
                               for m in probs},
        }

    for name in probs:
        manifest["alignment"][name] = alignment_check(name, out_by_split)

    tr = splits["train"]
    pd.DataFrame({"domain": dom["train"], "y": tr["y"].to_numpy().astype(int),
                  "synthetic": (tr["source"] == "synthetic_legit").to_numpy() if "source" in tr else False}
                 ).groupby("domain").agg(rows=("y", "size"), phishing=("y", "sum"), synthetic=("synthetic", "sum")
                 ).reset_index().to_csv(OUT_DIR / "train_domains.csv.gz", index=False, compression="gzip")

    sanity = pd.DataFrame({"url": [u for u, _ in SANITY], "y": [y for _, y in SANITY]})
    for name, p in probs.items():
        sanity[name] = np.asarray(p["sanity"], dtype=np.float64)
    sanity.to_csv(OUT_DIR / "sanity.csv", index=False, float_format="%.8g")

    for name in MODELS:
        info = PRED_DIR / f"{name}.json"
        if info.exists():
            manifest.setdefault("training_metrics", {})[name] = json.loads(info.read_text())["metrics"]
    if ALLOWLIST_FILE.exists():
        shutil.copy(ALLOWLIST_FILE, OUT_DIR / "allowlist.txt")
    for f in ("ensemble.json", "metadata.json"):
        if (ARTIFACTS_DIR / f).exists():
            shutil.copy(ARTIFACTS_DIR / f, OUT_DIR / f)

    tranco = DATA_DIR / "tranco_list.json"            # which Tranco list built this split
    if tranco.exists():
        manifest["tranco_list"] = json.loads(tranco.read_text())
    rf = ARTIFACTS_DIR / "random_forest.joblib"
    manifest["random_forest_artifact"] = rf.exists()
    for f in sorted(OUT_DIR.iterdir()):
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
        print(f"  {k:9s} {s['rows']:>7,} rows  {s['domains']:>7,} domains  ({s['phishing']:,} phishing, "
              f"{s['allowlisted']:,} allowlisted)")
    print("  domain overlap:", checks["domain_overlap"], "->", "OK" if checks["grouping_ok"] else "SPLIT LEAK")
    print("  row alignment:", {m: a["status"] for m, a in manifest["alignment"].items()})
    if any(a["status"] == "MISMATCH" for a in manifest["alignment"].values()):
        print("  -> MISMATCH: these rows are not the split the models were evaluated on. Don't use this export.")
    if "tranco_list" in manifest:
        print("  tranco list:", manifest["tranco_list"])
    print("  random_forest.joblib:", "INCLUDED (original artifact)" if rf.exists() else "NOT FOUND in this session")
    if "random_forest" in probs and not rf.exists():
        print("  (Random Forest predictions are included, so the 4-model comparison is possible, but the app "
              "cannot use the model without the .joblib file.)")
    if missing:
        print("  missing models:", ", ".join(missing))


if __name__ == "__main__":
    main()
