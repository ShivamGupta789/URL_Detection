"""
Hand-picked sanity links, checked live by the running app.

The same 22 links as training/common.py SANITY (a test keeps the two lists identical):
the links that broke the old project plus made-up look-alikes. Training scored them with
the models alone; here they go through the full app (allowlist, rules, verdict levels),
so the insights page shows what the deployed app actually does with them today.
"""
from __future__ import annotations

import time

# 0 = legit, 1 = phishing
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


def run(detector) -> dict:
    """Score every sanity link with the live detector. A link counts as correct when the app's
    phishing decision matches the label ("Be careful" on a legit link counts as not phishing)."""
    started = time.perf_counter()
    rows = []
    for url, label in SANITY:
        r = detector.predict(url)
        rows.append({"url": url, "expected": "phishing" if label else "legit", "verdict": r["verdict"],
                     "score": r["model_probability"], "allowlisted": r["allowlisted"],
                     "flagged_by_rule": r["flagged_by_rule"], "correct": r["is_phishing"] == bool(label)})
    return {"rows": rows, "correct": sum(r["correct"] for r in rows), "total": len(rows),
            "ms": round((time.perf_counter() - started) * 1000, 1)}
