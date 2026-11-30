"""
Stage 5: combine the models' outputs into one score.

The method is the one chosen on the validation set during training (ensemble.json):
a soft vote, i.e. the plain average of the voting models' P(phishing), compared with
the threshold tuned on validation for the best F1 (0.36). This module only applies it.
Comparing other strategies (hard vote, calibration, stacking) is a separate analysis
on the exported validation predictions; nothing here is tuned.
"""
from __future__ import annotations

MIN_MODELS = 2          # fewer working models than this -> no verdict at all
VOTE_THRESHOLD = 0.5    # each model's own cut-off, as it was evaluated on its own


class ModelsUnavailable(RuntimeError):
    """Too few models answered to give a verdict. The message is safe to show the user."""


def soft_vote(results: list[dict], voting: list[str], threshold: float) -> dict:
    """Average the voting models that answered. Raises ModelsUnavailable if too few did."""
    by_name = {r["name"]: r for r in results}
    used = [n for n in voting if by_name.get(n, {}).get("status") == "ok"]
    if len(used) < MIN_MODELS:
        raise ModelsUnavailable("Not enough models are working right now to check this link "
                                "reliably. Please try again later.")
    probs = [by_name[n]["probability"] for n in used]
    score = sum(probs) / len(probs)
    flagged = [n for n in used if by_name[n]["probability"] >= VOTE_THRESHOLD]
    return {
        "method": "soft_vote",
        "description": f"Average of {len(used)} models' phishing probabilities, flagged as phishing "
                       f"from {threshold:.0%} (threshold tuned on the validation set for the best F1).",
        "threshold": threshold,
        "score": score,
        "models_used": used,
        "models_failed": [n for n in voting if n not in used],
        "degraded": len(used) < len(voting),
        # For display only: how many models lean "phishing" on their own (each at 0.5, the
        # cut-off it was evaluated with). The verdict comes from the average, not from this count.
        "agreement": {"phishing": len(flagged), "legit": len(used) - len(flagged), "total": len(used),
                      "unanimous": len(flagged) in (0, len(used)), "vote_threshold": VOTE_THRESHOLD},
    }
