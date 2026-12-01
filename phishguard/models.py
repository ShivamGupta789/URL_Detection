"""
Stage 4: load each trained model once and run it, each one isolated from the others.

Every model is loaded, warmed up and run inside its own try/except, so one broken model
file or one failing prediction never takes down the others. Each run reports its real
wall-clock time and a status:

    ok           the model answered
    error        the model is loaded but failed on this input (details only in the server log)
    unavailable  the model could not be loaded at startup

The models get the URL exactly as before; their training-time preprocessing lives inside
their own pipelines (url_features.py), which this module does not touch.
"""
from __future__ import annotations

import ctypes
import logging
import math
import platform
import sys
import time
import warnings
from pathlib import Path

import joblib
import onnxruntime as ort

log = logging.getLogger(__name__)

MODEL_INFO = {
    "logreg_char": {"label": "Logistic Regression (character n-grams)", "short": "Logistic Regression",
                    "file": "logreg_char.joblib",
                    "input": "Overlapping 3 to 5 character chunks of the link, hashed and TF-IDF weighted"},
    "lightgbm": {"label": "LightGBM (41 URL features)", "short": "LightGBM", "file": "lightgbm.joblib",
                 "input": "41 measured features: lengths, counts, brand words, TLD, entropy, ..."},
    "random_forest": {"label": "Random Forest (41 URL features)", "short": "Random Forest",
                      "file": "random_forest.joblib",
                      "input": "The same 41 measured features as LightGBM"},
    "char_cnn": {"label": "Character CNN (deep learning)", "short": "Character CNN", "file": "char_cnn.onnx",
                 "input": "The first 200 characters, each turned into a number"},
}
# Models that are loaded if their file exists, even when they aren't part of the ensemble.
# They are shown next to the others but don't vote, so they can't change the verdict.
OPTIONAL_MODELS = ("random_forest",)
WARMUP_URL = "example.com/login"
VENDORED_LIBGOMP = Path(__file__).resolve().parent.parent / "vendor" / "linux-x86_64" / "libgomp.so.1"


def ensure_openmp(vendored: Path = VENDORED_LIBGOMP) -> str:
    """Make sure libgomp.so.1 (GCC's OpenMP runtime) can be found before LightGBM is imported.

    LightGBM's Linux library links against it. Vercel's serverless runtime doesn't have it,
    so the copy in vendor/ is loaded first; once a library with that name is loaded, LightGBM
    uses it. Returns what happened: "not-needed", "system" or "vendored".
    """
    if sys.platform != "linux" or platform.machine() != "x86_64":
        return "not-needed"
    try:
        ctypes.CDLL("libgomp.so.1")
        return "system"
    except OSError:
        ctypes.CDLL(str(vendored), mode=ctypes.RTLD_GLOBAL)
        return "vendored"


class ModelRegistry:
    def __init__(self, model_dir, voting: list[str], uf):
        self.model_dir = Path(model_dir)
        self.uf = uf
        self.voting = list(voting)
        extra = [m for m in OPTIONAL_MODELS
                 if m not in self.voting and (self.model_dir / MODEL_INFO[m]["file"]).exists()]
        self.names = self.voting + extra            # display order: voting models first
        self.models: dict[str, object] = {}
        self.load_errors: dict[str, str] = {}
        try:
            log.info("OpenMP runtime: %s", ensure_openmp())
        except OSError:
            log.exception("libgomp.so.1 could not be loaded; LightGBM will probably be unavailable")
        for name in self.names:
            try:
                self.models[name] = self._load(name)
                self._predict(name, [WARMUP_URL])     # proves the model works, and warms it up
            except Exception:                         # noqa: BLE001 - any load failure is isolated
                log.exception("model %s could not be loaded; it will be shown as unavailable", name)
                self.models.pop(name, None)
                self.load_errors[name] = "could not be loaded"
        if not any(n in self.models for n in self.voting):
            raise RuntimeError(f"None of the ensemble models could be loaded from {self.model_dir}.")

    # ----------------------------------------------------------------- loading
    def _load(self, name):
        path = self.model_dir / MODEL_INFO.get(name, {}).get("file", f"{name}.joblib")
        if path.suffix == ".onnx":
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        return joblib.load(path)

    def _predict(self, name, urls):
        model = self.models[name]
        if name == "char_cnn":
            return self.uf.onnx_cnn_proba(model, urls).ravel()
        with warnings.catch_warnings():
            # LightGBM was fitted on a DataFrame; the pipeline passes a plain array.
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            return model.predict_proba(urls)[:, 1]

    # --------------------------------------------------------------- inference
    def run(self, url: str) -> list[dict]:
        """Run every model on one URL. Never raises; failures are reported per model."""
        out = []
        for name in self.names:
            info = MODEL_INFO.get(name, {})
            row = {"name": name, "label": info.get("label", name), "voting": name in self.voting,
                   "status": "ok", "probability": None, "ms": None}
            if name not in self.models:
                row.update(status="unavailable", error="This model could not be loaded on the server.")
                out.append(row)
                continue
            start = time.perf_counter()
            try:
                p = float(self._predict(name, [url])[0])
                if not (0.0 <= p <= 1.0) or math.isnan(p):
                    raise ValueError(f"probability out of range: {p!r}")
                row["probability"] = p
            except Exception:                         # noqa: BLE001 - isolate each model
                log.exception("model %s failed on a request", name)
                row.update(status="error", error="This model failed on this link.")
            row["ms"] = round((time.perf_counter() - start) * 1000, 2)
            out.append(row)
        return out

    def scores(self, urls) -> dict:
        """{name: array of P(phishing)} for a batch of URLs, for the loaded models (batch use, tests)."""
        return {name: self._predict(name, urls) for name in self.names if name in self.models}

    def status(self) -> list[dict]:
        return [{"name": n, "label": MODEL_INFO.get(n, {}).get("label", n), "voting": n in self.voting,
                 "loaded": n in self.models, "input": MODEL_INFO.get(n, {}).get("input", "")}
                for n in self.names]
