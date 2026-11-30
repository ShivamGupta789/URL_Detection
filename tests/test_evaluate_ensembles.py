"""
Phase 5 evaluation (training/evaluate_ensembles.py), on small synthetic exports.

The property that matters most: nothing about test or external can influence what is
fitted, tuned or recommended. Only validation may.
"""
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))

import evaluate_ensembles as ev  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:Unknown solver options")
MODELS4 = ["logreg_char", "lightgbm", "random_forest", "char_cnn"]


def make_export(folder: Path, n=(1500, 2000, 1200), rf=True, seed=0, app_threshold=0.36, rf_file=False):
    """A folder laid out like export_predictions.py's zip, with informative random probabilities."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    models = MODELS4 if rf else [m for m in MODELS4 if m != "random_forest"]
    files = {}
    for split, rows in zip(ev.SPLITS, n):
        y = (rng.random(rows) < 0.4).astype(int)
        dom = [f"{split}{rng.integers(0, rows // 3)}.com" for _ in range(rows)]
        src = ["tranco" if (split != "external" and yy == 0 and rng.random() < 0.2) else
               ("malicious_urls" if split == "external" else "phiusiil") for yy in y]
        allow = [s == "tranco" and rng.random() < 0.6 for s in src]
        allow = [a or (split == "external" and rng.random() < 0.05) for a in allow]
        cols = {m: 1 / (1 + np.exp(-((2 * y - 1) * 2 + rng.normal(0, 1.4 + 0.2 * i, rows))))
                for i, m in enumerate(models)}
        name = f"predictions_{split}.csv.gz"
        with gzip.open(folder / name, "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(["sample_id", "url", "domain", "source", "y", "allowlisted", "allowlist_domain",
                        "domain_in_train", *models])
            for i in range(rows):
                w.writerow([f"{split}:{i}", f"{dom[i]}/p{i}", dom[i], src[i], y[i], allow[i], allow[i], False,
                            *[f"{cols[m][i]:.8g}" for m in models]])
        files[name] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    (folder / "ensemble.json").write_text(json.dumps({"method": "soft_vote", "models": ev.THREE,
                                                      "threshold": app_threshold}))
    files["ensemble.json"] = hashlib.sha256((folder / "ensemble.json").read_bytes()).hexdigest()
    manifest = {"models": models, "files": files, "random_forest_artifact": rf_file,
                "checks": {"domain_overlap": {"train&val": 0, "train&test": 0, "val&test": 0},
                           "grouping_ok": True},
                "alignment": {m: {"status": "ok"} for m in models}}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    return folder


@pytest.fixture(scope="module")
def export4(tmp_path_factory):
    return make_export(tmp_path_factory.mktemp("exp4"))


@pytest.fixture(scope="module")
def result4(export4):
    return ev.evaluate(ev.load_export(export4), folds=5, bootstrap=200, seed=1)


def _with_shuffled_labels(data, splits, seed=7):
    rng = np.random.default_rng(seed)
    for k in splits:
        data["splits"][k]["y"] = rng.permutation(data["splits"][k]["y"])
    return data


def test_runs_both_configurations_and_every_strategy(result4):
    assert set(result4["configs"]) == {"three", "four"}
    keys = {r["key"] for r in result4["rows"]}
    for cfg in ("three", "four"):
        for s in ("hard_majority", "soft_0.5", "soft_tuned", "platt_0.5", "platt_tuned", "isotonic_tuned",
                  "stack_0.5", "stack_tuned"):
            assert f"{cfg}/{s}" in keys
    assert "four/hard_tie_phishing" in keys and "three/app_current" in keys
    for r in result4["rows"]:
        assert r["test"]["n"] == 2000 and r["external"]["n"] == 1200


def test_three_model_only_when_random_forest_missing(tmp_path):
    res = ev.evaluate(ev.load_export(make_export(tmp_path / "e", rf=False)), bootstrap=0)
    assert set(res["configs"]) == {"three"}
    assert all("random_forest" not in r["models"] for r in res["rows"])


def test_test_and_external_labels_cannot_change_anything_fitted(export4, result4):
    """Shuffling the test and external labels must leave every fitted parameter, every validation
    number and the recommendation exactly as they were."""
    shuffled = ev.evaluate(_with_shuffled_labels(ev.load_export(export4), ("test", "external")),
                           folds=5, bootstrap=0)
    assert shuffled["fitted_on_val"] == result4["fitted_on_val"]
    assert shuffled["selection"] == result4["selection"]
    assert [r["val"] for r in shuffled["rows"]] == [r["val"] for r in result4["rows"]]


def test_validation_labels_do_drive_the_fit(export4, result4):
    shuffled = ev.evaluate(_with_shuffled_labels(ev.load_export(export4), ("val",)), folds=5, bootstrap=0)
    assert shuffled["fitted_on_val"]["three/stack_0.5"] != result4["fitted_on_val"]["three/stack_0.5"]


def test_val_numbers_are_out_of_fold(export4):
    """A tuned threshold scored on the rows it was tuned on would look better than it is."""
    data = ev.load_export(export4)
    v = data["splits"]["val"]
    P = np.column_stack([v["P"][m] for m in ev.THREE])
    st = next(s for s in ev.strategies(3) if s.key == "stack_tuned")
    score, pred, thresholds = ev.cross_fit(st, P, v["y"], v["domain"], 5)
    assert len(thresholds) == 5
    params, thr = ev.fit_on(st, P, v["y"])
    in_sample = ev.metrics(v["y"], st.score(params, P), st.score(params, P) >= thr)
    assert ev.metrics(v["y"], score, pred)["f1"] <= in_sample["f1"] + 1e-9


def test_folds_never_split_a_domain(export4):
    from sklearn.model_selection import GroupKFold
    v = ev.load_export(export4)["splits"]["val"]
    for fit_idx, held_idx in GroupKFold(5).split(v["y"], v["y"], v["domain"]):
        assert not set(v["domain"][fit_idx]) & set(v["domain"][held_idx])


def test_hard_vote_thresholds_count_votes():
    P = np.array([[0.9, 0.9, 0.1, 0.1], [0.9, 0.9, 0.9, 0.1], [0.9, 0.1, 0.1, 0.1]])
    s4 = {s.key: s for s in ev.strategies(4)}
    votes = s4["hard_majority"].score({}, P)
    assert list(votes >= s4["hard_majority"].threshold) == [False, True, False]          # >= 3 of 4
    assert list(votes >= s4["hard_tie_phishing"].threshold) == [True, True, False]       # >= 2 of 4
    s3 = {s.key: s for s in ev.strategies(3)}
    v3 = s3["hard_majority"].score({}, P[:, :3])
    assert list(v3 >= s3["hard_majority"].threshold) == [True, True, False]              # >= 2 of 3


def test_metrics_match_scikit_learn():
    from sklearn.metrics import f1_score, precision_score, recall_score
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 500)
    s = np.clip(y * 0.6 + rng.random(500) * 0.5, 0, 1)
    m = ev.metrics(y, s, s >= 0.5)
    assert m["f1"] == pytest.approx(f1_score(y, s >= 0.5), abs=1e-5)
    assert m["precision"] == pytest.approx(precision_score(y, s >= 0.5), abs=1e-5)
    assert m["recall"] == pytest.approx(recall_score(y, s >= 0.5), abs=1e-5)
    assert m["tp"] + m["fp"] + m["tn"] + m["fn"] == 500


def test_bootstrap_interval_contains_the_estimate(result4):
    for r in result4["rows"]:
        lo, hi = result4["bootstrap"]["test"]["per_strategy"][r["key"]]["f1_ci"]
        assert lo - 1e-9 <= r["test"]["f1"] <= hi + 1e-9
    assert result4["bootstrap"]["test"]["unit"] == "domain"


def test_baseline_reproduces_the_app_threshold(tmp_path):
    folder = make_export(tmp_path / "e", rf=False)
    data = ev.load_export(folder)
    v = data["splits"]["val"]
    thr = ev.best_f1_threshold(v["y"], np.column_stack([v["P"][m] for m in ev.THREE]).mean(axis=1))
    data["app_ensemble"]["threshold"] = thr
    assert ev.evaluate(data, bootstrap=0)["checks"]["baseline_reproduces_app_threshold"] is True


def test_selection_prefers_deployable_when_random_forest_file_missing(result4):
    sel = result4["selection"]
    assert "random_forest" not in next(r for r in result4["rows"] if r["key"] == sel["recommended_deployable"])["models"]
    assert sel["recommended"] in sel["tied_with_best"]


def test_allowlist_views_force_allowlisted_rows_to_legit(export4):
    t = ev.load_export(export4)["splits"]["test"]
    score = np.ones(t["n"])
    v = ev.allowlist_views(t, score, score >= 0.5, True)
    al = t["allowlisted"]
    assert v["with_allowlist"]["tp"] + v["with_allowlist"]["fp"] == int((~al).sum())
    assert v["models_only_not_allowlisted"]["n"] == int((~al).sum())
    assert v["models_only_excl_tranco"]["n"] == int((t["source"] != "tranco").sum())
    assert v["allowlist_effect"]["false_positives_removed"] == int((al & (t["y"] == 0)).sum())


def test_allowlist_overlap_breaks_down_by_source(result4):
    o = result4["allowlist"]["overlap"]["test"]
    assert "tranco" in o["by_source"]
    assert sum(b["allowlisted"] for b in o["by_source"].values()) == o["allowlisted"]


def test_integrity_problems_are_reported(tmp_path):
    folder = make_export(tmp_path / "e", rf=False)
    with gzip.open(folder / "predictions_test.csv.gz", "at") as f:
        f.write("test:x,evil.com/x,evil.com,phiusiil,1,False,False,False,0.5,0.5,0.5\n")
    checks = ev.data_checks(ev.load_export(folder))
    assert any("sha256" in p for p in checks["problems"])


def test_alignment_mismatch_is_a_problem(tmp_path):
    folder = make_export(tmp_path / "e", rf=False)
    m = json.loads((folder / "manifest.json").read_text())
    m["alignment"]["lightgbm"] = {"status": "MISMATCH"}
    (folder / "manifest.json").write_text(json.dumps(m))
    assert any("alignment" in p for p in ev.data_checks(ev.load_export(folder))["problems"])


def test_reads_the_zip_and_writes_the_report(tmp_path, export4):
    import zipfile
    z = tmp_path / "validation_export.zip"
    with zipfile.ZipFile(z, "w") as f:
        for p in export4.iterdir():
            f.write(p, p.name)
    res = ev.evaluate(ev.load_export(z), bootstrap=50)
    ev.write_report(res, tmp_path / "out")
    report = (tmp_path / "out" / "report.md").read_text()
    for heading in ("Data checks", "Selection (validation only)", "Allowlist overlap", "External test"):
        assert heading in report
    json.loads((tmp_path / "out" / "results.json").read_text())
    with open(tmp_path / "out" / "results.csv") as f:
        assert len(list(csv.reader(f))) > 40


def test_app_artifacts_are_not_touched(result4):
    """The evaluation only reports; the app's ensemble config stays as it is."""
    cfg = json.loads((ROOT / "artifacts" / "ensemble.json").read_text())
    assert cfg["models"] == ev.THREE and cfg["threshold"] == 0.36


def test_dashboard_summary_is_computed_from_the_export(export4, result4):
    data = ev.load_export(export4)
    d = ev.dashboard_summary(data, result4)
    t = d["splits"]["test"]
    assert [m["name"] for m in t["models"]] == MODELS4 + ["ensemble", "app"]
    for m in t["models"]:
        assert sum(m["confusion"].values()) == t["rows"] == 2000
        assert m["roc"][0][0] == 0 and m["roc"][-1] == [1.0, 1.0]
        assert all(a[1] <= b[1] + 1e-9 for a, b in zip(m["roc"], m["roc"][1:]))      # TPR never falls
    app = next(m for m in t["models"] if m["name"] == "app")
    al = data["splits"]["test"]["allowlisted"]
    assert app["confusion"]["tp"] + app["confusion"]["fp"] <= int((~al).sum())
    assert d["selection"]["recommended"] == result4["selection"]["recommended"]
    json.dumps(ev._clean(d))
