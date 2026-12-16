"""Phase 5 - Feedback loop: analyst verdicts -> allowlist, threshold re-tuning, retraining and drift checks."""

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from .intel_products import INTEL_DIR

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")  # quieter output when src.modeling (MLflow) is imported
FEEDBACK_PATH = INTEL_DIR / "feedback.csv"
COLUMNS = ["time", "domain_id", "item_id", "score", "verdict", "source"]
# verdict: 1 = confirmed threat (true positive / missed threat), 0 = benign (false alarm / site broken)


def record_feedback(
    domain_id: str, item_id: str, score: float, verdict: int, source: str = "analyst", path: Path = FEEDBACK_PATH
) -> None:
    """Append one verdict."""
    path.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame(
        [
            [
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                domain_id,
                item_id,
                float(score),
                int(verdict),
                source,
            ]
        ],
        columns=COLUMNS,
    )
    row.to_csv(path, mode="a", header=not path.exists(), index=False)


def load_feedback(domain_id: Optional[str] = None, path: Path = FEEDBACK_PATH) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=COLUMNS)
    fb = pd.read_csv(path)
    fb = fb.drop_duplicates(subset=["domain_id", "item_id"], keep="last")  # last verdict wins
    return fb if domain_id is None else fb[fb["domain_id"] == domain_id]


def allowlist(fb: pd.DataFrame) -> List[str]:
    """Domains reported as breaking a website: never blocked again.
    (A 'correctly allowed' audit verdict is benign, but is not reason to allowlist forever.)"""
    benign = fb["verdict"] == 0
    if "source" in fb.columns:
        benign &= fb["source"] == "user_report"
    return fb.loc[benign, "item_id"].astype(str).tolist()


def retune_threshold(
    fb: pd.DataFrame, cost_fp: float, cost_fn: float, current: float, min_items: int = 30
) -> Dict[str, Any]:
    """Re-run the Phase 4 cost-based threshold search on the analyst-labelled items.

    Analysts only see alerts, which can only tell us about false alarms. That is why the
    feedback also contains a small random AUDIT of non-alerted items (reveals missed threats)"""
    from .modeling import best_threshold  # same function as Phase 4 = shared code

    n = len(fb)
    n_threat = int((fb["verdict"] == 1).sum())
    n_benign = n - n_threat
    missing = []
    if n < min_items:
        missing.append(f"{min_items - n} more verdicts")
    if n_threat == 0:
        missing.append("at least one 'threat' verdict")
    if n_benign == 0:
        missing.append("at least one 'benign / false alarm' verdict")
    if missing:
        return {
            "old": current,
            "new": current,
            "n_feedback": n,
            "changed": False,
            "reason": f"not enough feedback ({n_threat} threat, {n_benign} benign): needs " + " and ".join(missing),
        }
    new = best_threshold(fb["verdict"].astype(int).values, fb["score"].values, cost_fp, cost_fn)
    return {
        "old": current,
        "new": round(new, 2),
        "n_feedback": n,
        "changed": abs(new - current) >= 0.01,
        "reason": "cost-based threshold recomputed on analyst-labelled items",
    }


def retrain_check(fb: pd.DataFrame, n_needed: int = 500, drift: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Retrain when enough new labels exist, or when the incoming data has drifted."""
    drifted = [] if drift is None else drift.loc[drift["psi"] > 0.25, "feature"].tolist()
    return {
        "new_labels": len(fb),
        "labels_needed": n_needed,
        "drifted_features": drifted,
        "retrain": len(fb) >= n_needed or len(drifted) > 0,
    }


def psi(expected: Iterable[float], actual: Iterable[float], bins: int = 10) -> float:
    """Population Stability Index: how much a feature's distribution moved.
    < 0.1 stable, 0.1-0.25 moderate change, > 0.25 significant drift (common rule of thumb)."""
    e = pd.Series(expected).dropna().to_numpy(dtype=float)
    a = pd.Series(actual).dropna().to_numpy(dtype=float)
    if len(e) == 0 or len(a) == 0:
        return float("nan")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:  # (almost) constant column: compare the share of the most common value instead
        v = pd.Series(e).mode().iloc[0]
        edges = np.array([-np.inf, v - 1e-9, v + 1e-9, np.inf])
    else:
        edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, edges)[0] / len(e)
    pa = np.histogram(a, edges)[0] / len(a)
    pe, pa = np.clip(pe, 1e-4, None), np.clip(pa, 1e-4, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def drift_report(X_ref: pd.DataFrame, X_new: pd.DataFrame, features: Iterable[str]) -> pd.DataFrame:
    rows = [{"feature": f, "psi": round(psi(X_ref[f], X_new[f]), 4)} for f in features]
    df = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    df["status"] = pd.cut(df["psi"], [-np.inf, 0.1, 0.25, np.inf], labels=["stable", "moderate", "drift"])
    return df


def simulate_feedback(
    domain_id: str,
    ids: Iterable[str],
    scores: np.ndarray,
    y_true: Iterable[int],
    threshold: float,
    audit_rate: float = 0.10,
    seed: int = 42,
) -> pd.DataFrame:
    """Demo only: pretend analysts reviewed every alert + random audit of non-alerts.
    The 'verdict' is the true label from the dataset."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"item_id": list(ids), "score": scores, "verdict": np.asarray(list(y_true), dtype=int)})
    alerted = df["score"] >= threshold
    audited = (~alerted) & (rng.random(len(df)) < audit_rate)
    out = df[alerted | audited].copy()
    out["source"] = np.where(alerted[alerted | audited], "alert_review", "random_audit")
    out["domain_id"] = domain_id
    out["time"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return out[COLUMNS].reset_index(drop=True)
