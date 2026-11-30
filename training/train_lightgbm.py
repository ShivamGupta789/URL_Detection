"""
Model 2: LightGBM (gradient-boosted trees) on the 41 hand-made URL features.

Stops adding trees once validation ROC-AUC hasn't improved for 100 rounds.
Also saves a feature-importance plot to outputs/reports/.

    python train_lightgbm.py [--learning-rate 0.05] [--num-leaves 127]
"""
import argparse

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import tldextract
from sklearn.pipeline import Pipeline

from common import ARTIFACTS_DIR, EVAL_SPLITS, REPORT_DIR, SANITY_URLS, SEED, Timer, load_splits, save_predictions
from url_features import FEATURE_NAMES, URLFeatureExtractor

NAME = "lightgbm"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learning-rate", type=float, default=0.05)
    ap.add_argument("--num-leaves", type=int, default=127)
    ap.add_argument("--max-trees", type=int, default=3000)
    args = ap.parse_args()

    splits = load_splits()
    fx = URLFeatureExtractor()
    X = {k: fx.transform(splits[k]["url"].tolist()) for k in ["train", *EVAL_SPLITS]}

    clf = lgb.LGBMClassifier(n_estimators=args.max_trees, learning_rate=args.learning_rate,
                             num_leaves=args.num_leaves, min_child_samples=40, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                             random_state=SEED, verbose=-1)
    with Timer() as t:
        clf.fit(X["train"], splits["train"]["y"].to_numpy(),
                eval_set=[(X["val"], splits["val"]["y"].to_numpy())], eval_metric="auc",
                callbacks=[lgb.early_stopping(100, verbose=False)])
    print(f"best iteration: {clf.best_iteration_}")

    # Wrap with the feature step so the saved model takes raw URLs, like the others.
    model = Pipeline([("features", URLFeatureExtractor()), ("clf", clf)])
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ARTIFACTS_DIR / f"{NAME}.joblib", compress=3)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    imp = pd.Series(clf.booster_.feature_importance("gain"), index=FEATURE_NAMES).sort_values()
    imp.tail(20).plot.barh(figsize=(7, 6), title="LightGBM: top 20 features (gain)")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "lightgbm_feature_importance.png", dpi=120)

    probs = {k: clf.predict_proba(X[k])[:, 1] for k in EVAL_SPLITS}
    save_predictions(NAME, splits, probs, model.predict_proba(SANITY_URLS)[:, 1], t.seconds,
                     versions={"lightgbm": lgb.__version__, "scikit-learn": sklearn.__version__,
                               "numpy": np.__version__, "joblib": joblib.__version__,
                               "tldextract": tldextract.__version__},
                     params={**vars(args), "best_iteration": clf.best_iteration_})


if __name__ == "__main__":
    main()
