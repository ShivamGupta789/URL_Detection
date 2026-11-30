"""
Model 1: Logistic Regression on character 3-5-gram TF-IDF.

The URL is cut into overlapping 3, 4 and 5-character pieces ('pay', 'payp',
'aypal', ...). Each piece is weighted with TF-IDF and a linear model learns
which pieces suggest phishing. HashingVectorizer stores no vocabulary, so the
model stays small, and character pieces still work on URLs never seen before.

    python train_logreg.py [--C 4.0]
"""
import argparse

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from common import ARTIFACTS_DIR, EVAL_SPLITS, SANITY_URLS, Timer, load_splits, save_predictions
from url_features import URLNormalizer

NAME = "logreg_char"


def build_model(C: float) -> Pipeline:
    return Pipeline([
        ("normalize", URLNormalizer()),
        ("ngrams", HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=2**20,
                                     alternate_sign=False, norm=None, lowercase=False, dtype=np.float32)),
        ("tfidf", TfidfTransformer(sublinear_tf=True)),
        ("clf", LogisticRegression(C=C, solver="liblinear", max_iter=1000)),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--C", type=float, default=4.0, help="inverse regularization strength")
    args = ap.parse_args()

    splits = load_splits()
    model = build_model(args.C)
    with Timer() as t:
        model.fit(splits["train"]["url"].tolist(), splits["train"]["y"].to_numpy())

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ARTIFACTS_DIR / f"{NAME}.joblib", compress=3)

    probs = {k: model.predict_proba(splits[k]["url"].tolist())[:, 1] for k in EVAL_SPLITS}
    save_predictions(NAME, splits, probs, model.predict_proba(SANITY_URLS)[:, 1], t.seconds,
                     versions={"scikit-learn": sklearn.__version__, "numpy": np.__version__,
                               "joblib": joblib.__version__},
                     params={"C": args.C, "ngram_range": [3, 5], "n_features": 2**20})


if __name__ == "__main__":
    main()
