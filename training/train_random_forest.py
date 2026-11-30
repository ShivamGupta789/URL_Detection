"""
Model 3: Random Forest on the same 41 hand-made URL features as LightGBM.

max_depth, min_samples_leaf and max_samples keep training time and the saved
file reasonable. An unlimited forest on this much data is several hundred MB.

    python train_random_forest.py [--n-trees 200] [--max-depth 24]
"""
import argparse

import joblib
import numpy as np
import sklearn
import tldextract
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from common import ARTIFACTS_DIR, EVAL_SPLITS, SANITY_URLS, SEED, Timer, load_splits, save_predictions
from url_features import URLFeatureExtractor

NAME = "random_forest"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-trees", type=int, default=200)
    ap.add_argument("--max-depth", type=int, default=24)
    ap.add_argument("--min-samples-leaf", type=int, default=3)
    args = ap.parse_args()

    splits = load_splits()
    model = Pipeline([
        ("features", URLFeatureExtractor()),
        ("clf", RandomForestClassifier(n_estimators=args.n_trees, max_depth=args.max_depth,
                                       min_samples_leaf=args.min_samples_leaf, max_features="sqrt",
                                       max_samples=0.5, n_jobs=-1, random_state=SEED)),
    ])
    with Timer() as t:
        model.fit(splits["train"]["url"].tolist(), splits["train"]["y"].to_numpy())

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ARTIFACTS_DIR / f"{NAME}.joblib", compress=3)

    probs = {k: model.predict_proba(splits[k]["url"].tolist())[:, 1] for k in EVAL_SPLITS}
    save_predictions(NAME, splits, probs, model.predict_proba(SANITY_URLS)[:, 1], t.seconds,
                     versions={"scikit-learn": sklearn.__version__, "numpy": np.__version__,
                               "joblib": joblib.__version__, "tldextract": tldextract.__version__},
                     params=vars(args))


if __name__ == "__main__":
    main()
