"""
Step 3: compare every trained model side by side, then build the final model.

Reads outputs/predictions/*.npz (written by the train_*.py scripts), so it never
retrains anything and runs in seconds.

    python compare_models.py
    python compare_models.py --final-models logreg_char lightgbm char_cnn   # (default)

Rows in the comparison:
    each model           alone, threshold 0.5
    soft_vote_all        average of all models, threshold 0.5
    stacking_all         logistic regression on all models (fit on val), threshold 0.5
    final                average of --final-models, threshold tuned on val for best F1
    final+allowlist      final, but URLs on well-known domains (data/allowlist.txt) are legit

Produces in outputs/reports/: comparison.md / .csv, roc_curves.png,
confusion_matrices.png, sanity_check.csv. In artifacts/: ensemble.json,
allowlist.txt, url_features.py, requirements.txt, metadata.json. All of artifacts/
is zipped to outputs/phishing_models.zip: everything the Flask app needs.
"""
import argparse
import json
import shutil
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score, roc_auc_score, roc_curve

from common import (ALLOWLIST_FILE, ARTIFACTS_DIR, BASE, EVAL_SPLITS, PRED_DIR, REPORT_DIR, SANITY,
                    SANITY_URLS, load_splits, metric_row)
from url_features import is_allowlisted

MODEL_ORDER = ["logreg_char", "lightgbm", "random_forest", "char_cnn"]
DEFAULT_FINAL = ["logreg_char", "lightgbm", "char_cnn"]   # Random Forest got a negative stacking weight


def markdown_table(df: pd.DataFrame) -> str:
    cells = [[str(c) for c in df.columns]] + [["" if pd.isna(v) else str(v) for v in row] for row in df.to_numpy()]
    lines = ["| " + " | ".join(r) + " |" for r in cells]
    lines.insert(1, "|" + "---|" * len(df.columns))
    return "\n".join(lines)


def load_predictions(names, splits):
    probs = {k: {} for k in [*EVAL_SPLITS, "sanity"]}
    info = {}
    for name in names:
        data = np.load(PRED_DIR / f"{name}.npz")
        for k in EVAL_SPLITS:
            if len(data[k]) != len(splits[k]):
                raise SystemExit(f"{name}: predictions don't match data/splits.pkl. "
                                 f"Re-run its train script after prepare_data.py.")
            probs[k][name] = data[k]
        probs["sanity"][name] = data["sanity"]
        info[name] = json.loads((PRED_DIR / f"{name}.json").read_text())
    return probs, info


def best_f1_threshold(y_true, p):
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    scores = [f1_score(y_true, p >= t) for t in grid]
    return float(grid[int(np.argmax(scores))])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final-models", nargs="+", default=DEFAULT_FINAL)
    args = ap.parse_args()

    names = [m for m in MODEL_ORDER if (PRED_DIR / f"{m}.npz").exists()]
    final_models = [m for m in args.final_models if m in names]
    if not names or not final_models:
        raise SystemExit("No trained models found in outputs/predictions/. Run the train_*.py scripts first.")
    print("models:", ", ".join(names), "| final =", " + ".join(final_models))

    splits = load_splits()
    y = {k: splits[k]["y"].to_numpy() for k in EVAL_SPLITS}
    y["sanity"] = np.array([l for _, l in SANITY])
    urls = {k: splits[k]["url"].tolist() for k in EVAL_SPLITS}
    urls["sanity"] = SANITY_URLS
    probs, info = load_predictions(names, splits)
    allowlist = set(ALLOWLIST_FILE.read_text().split())
    on_allowlist = {k: np.array([is_allowlisted(u, allowlist) for u in urls[k]]) for k in urls}
    all_keys = [*EVAL_SPLITS, "sanity"]

    # ---- combinations
    stack_in = lambda k, ms: np.column_stack([probs[k][m] for m in ms])
    meta = LogisticRegression(C=1.0, max_iter=1000).fit(stack_in("val", names), y["val"])
    for k in all_keys:
        probs[k]["soft_vote_all"] = stack_in(k, names).mean(axis=1)
        probs[k]["stacking_all"] = meta.predict_proba(stack_in(k, names))[:, 1]
        probs[k]["final"] = stack_in(k, final_models).mean(axis=1)
    threshold = best_f1_threshold(y["val"], probs["val"]["final"])
    for k in all_keys:
        probs[k]["final+allowlist"] = np.where(on_allowlist[k], 0.0, probs[k]["final"])
    thresholds = {m: (threshold if m.startswith("final") else 0.5) for m in probs["val"]}
    stack_weights = dict(zip(names, meta.coef_[0].round(3).tolist()))
    print(f"final threshold (best F1 on val): {threshold}")
    print("stacking weights (all models):", stack_weights)
    for k in ("test", "external"):
        print(f"{k}: {on_allowlist[k].mean():.1%} of URLs are on allowlisted domains "
              f"({y[k][on_allowlist[k]].mean() if on_allowlist[k].any() else 0:.1%} of those labelled phishing)")

    # ---- metrics table
    rows = []
    for split in ("test", "external"):
        for m, p in probs[split].items():
            rows.append({"split": split, "model": m, "threshold": thresholds[m],
                         **metric_row(y[split], p, thresholds[m]),
                         "train_seconds": info[m]["train_seconds"] if m in info else None})
    table = pd.DataFrame(rows).round(4)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORT_DIR / "comparison.csv", index=False)

    # ---- sanity check
    sanity = pd.DataFrame(probs["sanity"], index=SANITY_URLS)
    expected = y["sanity"].astype(bool)
    sanity_correct = {m: int(((sanity[m] >= thresholds[m]) == expected).sum()) for m in sanity.columns}
    sanity.insert(0, "expected", np.where(expected, "phishing", "legit"))
    sanity["allowlisted"] = on_allowlist["sanity"]
    sanity["ok_models_only"] = np.where((sanity["final"] >= threshold) == expected, "yes", "NO")
    sanity["ok_with_allowlist"] = np.where((sanity["final+allowlist"] >= threshold) == expected, "yes", "NO")
    sanity.round(3).to_csv(REPORT_DIR / "sanity_check.csv")

    # ---- report
    with open(REPORT_DIR / "comparison.md", "w") as f:
        f.write("# Model comparison\n\nRows: " + ", ".join(f"{k} {len(v):,}" for k, v in splits.items())
                + f". Final = average of {', '.join(final_models)}; threshold {threshold} (best F1 on val). "
                  f"Allowlist: {len(allowlist):,} well-known domains.\n\n")
        for split, title in [("test", "Internal test (same sources as training, unseen domains)"),
                             ("external", "External test (Malicious URLs dataset, never trained on)")]:
            f.write(f"## {title}\n\n")
            f.write(markdown_table(table[table.split == split].drop(columns="split")) + "\n\n")
        f.write(f"## Sanity check (hand-picked URLs correct, out of {len(SANITY)})\n\n")
        f.write("\n".join(f"- {m}: {c}/{len(SANITY)}" for m, c in sanity_correct.items()) + "\n\n")
        f.write(f"## Stacking weights (all models)\n\n{stack_weights}\n")

    # ---- plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, split in zip(axes, ("test", "external")):
        for m, p in probs[split].items():
            if m in ("soft_vote_all", "stacking_all"):
                continue
            fpr, tpr, _ = roc_curve(y[split], p)
            bold = m.startswith("final")
            ax.plot(fpr, tpr, lw=2 if bold else 1, ls="--" if m == "final+allowlist" else "-",
                    label=f"{m} ({roc_auc_score(y[split], p):.3f})")
        ax.plot([0, 1], [0, 1], "k:", lw=0.5)
        ax.set(title=f"ROC: {split}", xlabel="false positive rate", ylabel="true positive rate")
        ax.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "roc_curves.png", dpi=120)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, split in zip(axes, ("test", "external")):
        ConfusionMatrixDisplay(confusion_matrix(y[split], probs[split]["final+allowlist"] >= threshold),
                               display_labels=["legit", "phishing"]).plot(ax=ax, colorbar=False, values_format=",")
        ax.set_title(f"Final + allowlist: {split}")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrices.png", dpi=120)

    # ---- export for the Flask app
    ensemble = {"method": "soft_vote", "models": final_models, "threshold": threshold,
                "allowlist": "allowlist.txt", "label_meaning": {"1": "phishing", "0": "legit"}}
    (ARTIFACTS_DIR / "ensemble.json").write_text(json.dumps(ensemble, indent=2))
    (ARTIFACTS_DIR / "stacking.joblib").unlink(missing_ok=True)     # replaced by ensemble.json
    shutil.copy(ALLOWLIST_FILE, ARTIFACTS_DIR / "allowlist.txt")
    shutil.copy(BASE / "url_features.py", ARTIFACTS_DIR)             # the app needs only this .py file
    versions = {}
    for m in final_models:
        versions.update({k: v for k, v in info[m]["versions"].items() if k != "python"})
    (ARTIFACTS_DIR / "requirements.txt").write_text("".join(f"{k}=={v}\n" for k, v in sorted(versions.items())))
    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ensemble": ensemble,
        "rows": {k: len(v) for k, v in splits.items()},
        "synthetic_train_rows": int((splits["train"]["source"] == "synthetic_legit").sum()),
        # which Tranco list built the split (prepare_data.py --tranco-date rebuilds it)
        "tranco_list": (json.loads((BASE / "data" / "tranco_list.json").read_text())
                        if (BASE / "data" / "tranco_list.json").exists() else None),
        "metrics": {split: table[table.split == split].set_index("model").drop(columns="split").to_dict("index")
                    for split in ("test", "external")},
        "sanity_correct": sanity_correct,
        "stacking_weights_all_models": stack_weights,
        "per_model": {m: {"params": info[m]["params"], "versions": info[m]["versions"]} for m in names},
    }
    (ARTIFACTS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    zip_path = shutil.make_archive(str(BASE / "outputs" / "phishing_models"), "zip", ARTIFACTS_DIR)

    # ---- console summary
    pd.set_option("display.width", 200)
    for split in ("test", "external"):
        print(f"\n=== {split} ===")
        print(table[table.split == split].drop(columns="split").set_index("model").to_string())
    print("\nsanity check correct:", {m: f"{c}/{len(SANITY)}" for m, c in sanity_correct.items()})
    print(f"\nreports in {REPORT_DIR}\nmodels zipped to {zip_path}")


if __name__ == "__main__":
    main()
