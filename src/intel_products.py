"""Phase 5 - Intelligence production: turn model scores into products people and tools can act on.

Domain 1 (trackers)   -> blocklist (uBlock / hosts format) + STIX indicators + short report
Domain 2 (PDF malware) -> SOC alerts (JSON) with reasons, severity and ATT&CK mapping + STIX bundle
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "outputs" / "models"
INTEL_DIR = PROJECT_ROOT / "outputs" / "intel"


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")  # "Z" = UTC, the format STIX expects


# ---------------------------------------------------------------- shared: model + scoring


def load_model(domain_id: str):
    """Load the Phase 4 model, after checking that the file has not been modified.
    (Loading a .joblib file can run code, so we verify its SHA-256 first.)"""
    folder = MODELS_DIR / domain_id
    meta = json.loads((folder / "selected_model_meta.json").read_text())
    raw = (folder / "selected_model.joblib").read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["model_sha256"]:
        raise RuntimeError(f"{domain_id}: model file does not match its recorded hash, refusing to load.")
    return joblib.load(folder / "selected_model.joblib"), meta


def score(model, meta: Dict[str, Any], X: pd.DataFrame) -> np.ndarray:
    """Probability that each row is a threat (tracker / malicious PDF)."""
    return model.predict_proba(X[meta["input_columns"]])[:, 1]


def severity(p: float, threshold: float) -> Optional[str]:
    """Severity bands. Below the threshold chosen in Phase 4 there is no alert."""
    if p < threshold:
        return None
    if p >= 0.9:
        return "high"
    if p >= 0.5:
        return "medium"
    return "low"  # above the alert threshold, but the model is unsure


def confidence_label(p: float) -> str:
    """Words for the confidence level, close to intelligence-community wording."""
    if p >= 0.9:
        return "high (model score >= 0.90)"
    if p >= 0.5:
        return "moderate (model score 0.50-0.90)"
    return "low (model score below 0.50; flagged only because missing a threat is costly)"


class Explainer:
    """Top reasons behind one prediction, using SHAP.

    Works with any model Phase 4 may select:
    - tree models (random forest, gradient boosting) -> TreeExplainer (fast, exact)
    - linear models (logistic regression)            -> LinearExplainer
    - anything else (MLP, KNN, SVM...)                -> generic PermutationExplainer (slower)
    `background` = some training rows (raw features), needed for linear and generic explainers."""

    def __init__(self, model, background: Optional[pd.DataFrame] = None):
        import shap

        self.prep = model.named_steps["prep"]
        self.clf = model.named_steps["clf"]
        bg = None
        if background is not None:
            bg = self.prep.transform(background.sample(min(200, len(background)), random_state=42))
        if hasattr(self.clf, "coef_") and bg is not None:
            self.kind, self.shap = "linear", shap.LinearExplainer(self.clf, bg)
            return
        try:
            self.kind, self.shap = "tree", shap.TreeExplainer(self.clf)
        except Exception:
            if bg is None:
                raise ValueError(f"{type(self.clf).__name__} is not a tree model: pass background=<training X>")
            self.kind = "generic"
            self.shap = shap.Explainer(lambda a: self.clf.predict_proba(a)[:, 1], bg)

    def _values(self, xp: pd.DataFrame) -> np.ndarray:
        if self.kind == "generic":
            return np.asarray(self.shap(xp).values).reshape(-1)
        sv = np.asarray(self.shap.shap_values(xp))
        return sv[0, :, 1] if sv.ndim == 3 else sv.reshape(-1)[: xp.shape[1]]

    def top_reasons(self, row: pd.DataFrame, k: int = 3) -> List[Dict[str, Any]]:
        xp = self.prep.transform(row)  # exactly the preprocessing used in training
        sv = self._values(xp)
        order = np.argsort(-sv)[:k]  # features that pushed hardest towards "threat"
        reasons = []
        for i in order:
            name = str(xp.columns[i])
            raw_value = row[name].iloc[0] if name in row.columns else None  # engineered features have no raw value
            if name.startswith("missingindicator_"):  # flag added by SimpleImputer(add_indicator=True)
                name = f"{name.removeprefix('missingindicator_')} is missing / unreadable"
            reasons.append(
                {
                    "feature": name,
                    "raw_value": None if raw_value is None or pd.isna(raw_value) else float(raw_value),
                    "shap_push": round(float(sv[i]), 3),
                }
            )
        return reasons


# ---------------------------------------------------------------- product cards (required by the brief)

PRODUCT_CARDS = {
    "domain2_pdf_malware": {
        "product": "SOC alert per suspicious PDF (JSON) + STIX 2.1 bundle",
        "consumer": "SOC L1 analyst (triage), email gateway / EDR (automatic blocking by hash)",
        "level": "tactical",
        "delivery": "SOC dashboard (stand-in for a SIEM / ticketing queue); STIX bundle for TAXII sharing",
        "recommended_action": "Quarantine the attachment, search mail and endpoint logs for the SHA-256, "
        "detonate in a sandbox if severity is low or medium.",
        "limitations": [
            "Static structural features only: the file is never executed.",
            "Trained on one public dataset (CIC-Evasive-PDFMal2022) and one parser; real-world accuracy will be lower.",
            "Attackers can pad files with benign structure to lower the score (adversarial evasion).",
            "Scores are model probabilities, not calibrated certainties.",
        ],
    },
    "domain1_tracker_radar": {
        "product": "Domain blocklist (uBlock Origin + hosts format) + STIX 2.1 indicators + summary report",
        "consumer": "Browser-extension / web-proxy team (policy update), privacy officer (report)",
        "level": "operational",
        "delivery": "Blocklist file loaded by the browser extension or DNS/proxy; report for the privacy officer",
        "recommended_action": "Add domains to the blocklist; domains reported as breaking sites go to the allowlist.",
        "limitations": [
            "Benign labels in the training data are inferred, not verified.",
            "Single US snapshot of Tracker Radar: new or rotated tracker domains may be missed.",
            "Part of the performance comes from ownership metadata (known companies), see Phase 4 ablation.",
            "CNAME cloaking and first-party proxying hide trackers behind the site's own domain.",
        ],
    },
}


# ---------------------------------------------------------------- Domain 2: PDF malware

ATTACK = {
    "T1566.001": "Phishing: Spearphishing Attachment",
    "T1204.002": "User Execution: Malicious File",
    "T1059.007": "Command and Scripting Interpreter: JavaScript",
    "T1027": "Obfuscated Files or Information",
    "T1203": "Exploitation for Client Execution",
}


def _val(row: pd.Series, col: str) -> float:
    """Value of one column, with -1 (parser could not read it) treated as unknown."""
    v = row.get(col, np.nan)
    return np.nan if pd.isna(v) or v == -1 else float(v)


def pdf_attack_mapping(row: pd.Series) -> List[Dict[str, str]]:
    """Map what the PDF contains to MITRE ATT&CK techniques (rule-based, explained in the notebook)."""
    ids = ["T1566.001", "T1204.002"]  # a malicious attachment that the user must open
    if _val(row, "JS") > 0 or _val(row, "Javascript") > 0:
        ids.append("T1059.007")
    # malformed structure = obfuscation: parser failure (-1 in many columns) or unmatched tags
    parse_failed = int((pd.to_numeric(row, errors="coerce") == -1).sum()) >= 5
    stream_gap = _val(row, "Endstream") - _val(row, "Stream")
    obj_gap = _val(row, "Endobj") - _val(row, "Obj")
    if parse_failed or abs(np.nan_to_num(stream_gap)) > 0 or abs(np.nan_to_num(obj_gap)) > 0:
        ids.append("T1027")
    if _val(row, "JBIG2Decode") > 0:
        ids.append("T1203")
    return [{"id": t, "name": ATTACK[t]} for t in dict.fromkeys(ids)]


def build_pdf_alerts(
    X: pd.DataFrame, ids: Iterable[str], proba: np.ndarray, meta: Dict[str, Any], explainer: Explainer
) -> List[Dict[str, Any]]:
    """One alert per file scored above the threshold."""
    card = PRODUCT_CARDS["domain2_pdf_malware"]
    ids = list(ids)
    X = X.reset_index(drop=True)
    alerts = []
    for i in np.where(proba >= meta["threshold"])[0]:
        row = X.iloc[[i]]
        p = float(proba[i])
        alerts.append(
            {
                "alert_id": f"PDF-{len(alerts) + 1:05d}",
                "created": now_iso(),
                "domain": meta["domain_id"],
                # FileName in the dataset is the file's SHA-256 = the IOC (11 names end in ".json": strip it)
                "sha256": str(ids[i]).lower().removesuffix(".json"),
                "score": round(p, 4),
                "severity": severity(p, meta["threshold"]),
                "confidence": confidence_label(p),
                "reasons": explainer.top_reasons(row[meta["input_columns"]]),
                "attack_techniques": pdf_attack_mapping(row.iloc[0]),
                "recommended_action": card["recommended_action"],
                "model": {"name": meta["model"], "threshold": meta["threshold"], "sha256": meta["model_sha256"][:12]},
                "limitations": card["limitations"],
                "status": "open",
            }
        )
    return alerts


def pdf_stix_bundle(alerts: List[Dict[str, Any]]):
    """STIX 2.1: one Indicator per file hash, linked to a Malware object and to ATT&CK techniques."""
    import stix2

    malware = stix2.Malware(name="Malicious PDF document", is_family=False, malware_types=["dropper", "exploit-kit"])
    patterns = {
        t: stix2.AttackPattern(
            name=name,
            external_references=[{"source_name": "mitre-attack", "external_id": t}],
        )
        for t, name in ATTACK.items()
    }
    objects, used = [malware], set()
    for a in alerts:
        ind = stix2.Indicator(
            name=f"Malicious PDF {a['sha256'][:12]}",
            description=f"ML detection ({a['model']['name']}), severity {a['severity']}. "
            f"Top reasons: {', '.join(r['feature'] for r in a['reasons'])}.",
            pattern=f"[file:hashes.'SHA-256' = '{a['sha256']}']",
            pattern_type="stix",
            indicator_types=["malicious-activity"],
            confidence=int(round(a["score"] * 100)),
            valid_from=a["created"],
        )
        objects += [ind, stix2.Relationship(ind, "indicates", malware)]
        used.update(t["id"] for t in a["attack_techniques"])
    for t in sorted(used):
        objects += [patterns[t], stix2.Relationship(malware, "uses", patterns[t])]
    return stix2.Bundle(objects=objects, allow_custom=False)


# ---------------------------------------------------------------- Domain 1: trackers


def build_tracker_decisions(ids: Iterable[str], proba: np.ndarray, meta: Dict[str, Any]) -> pd.DataFrame:
    df = pd.DataFrame({"domain": list(ids), "score": np.round(proba, 4)})
    df["severity"] = [severity(p, meta["threshold"]) for p in proba]
    df["block"] = np.asarray(proba) >= meta["threshold"]  # compare the unrounded score
    return df.sort_values("score", ascending=False).reset_index(drop=True)


def write_blocklist(
    decisions: pd.DataFrame, allowlist: Iterable[str] = (), out_dir: Path = INTEL_DIR
) -> Dict[str, Any]:
    """Write the blocklist in two formats. Allowlisted domains (reported as breaking sites) are skipped."""
    out_dir.mkdir(parents=True, exist_ok=True)
    allow = set(allowlist)
    blocked = [d for d in decisions.loc[decisions["block"], "domain"] if d not in allow]
    header = [
        "! Title: adblock-premium-plus ML tracker blocklist",
        f"! Updated: {now_iso()}",
        f"! Entries: {len(blocked)} (allowlisted and skipped: {len(allow & set(decisions['domain']))})",
        "! Source: Tracker Radar ML model, see project report for confidence and limitations",
    ]
    (out_dir / "tracker_blocklist.txt").write_text("\n".join(header + [f"||{d}^" for d in blocked]) + "\n")
    (out_dir / "tracker_hosts.txt").write_text(
        "\n".join(["# " + h[2:] for h in header] + [f"0.0.0.0 {d}" for d in blocked]) + "\n"
    )
    return {"blocked": len(blocked), "allowlisted": len(allow)}


def tracker_stix_bundle(decisions: pd.DataFrame, top_n: int = 200):
    """STIX indicators for the highest-scoring domains (not all of them: keep the feed useful)."""
    import stix2

    objects = []
    for _, r in decisions[decisions["block"]].head(top_n).iterrows():
        objects.append(
            stix2.Indicator(
                name=f"Tracking domain {r['domain']}",
                description="Third-party domain classified as tracker/advertising by behaviour model.",
                pattern=f"[domain-name:value = '{r['domain']}']",
                pattern_type="stix",
                indicator_types=["anomalous-activity"],
                confidence=int(round(r["score"] * 100)),
                valid_from=now_iso(),
            )
        )
    return stix2.Bundle(objects=objects)


def tracker_report(decisions: pd.DataFrame, meta: Dict[str, Any]) -> str:
    """Short human-readable report for the privacy officer (Markdown)."""
    card = PRODUCT_CARDS["domain1_tracker_radar"]
    sev = decisions["severity"].value_counts()
    top = decisions[decisions["block"]].head(15)
    lines = [
        "# Tracker intelligence report",
        f"_Generated {now_iso()} by model `{meta['model']}` (threshold {meta['threshold']})_",
        "",
        f"- Domains analysed: **{len(decisions)}**",
        f"- Domains to block: **{int(decisions['block'].sum())}** "
        f"(high: {sev.get('high', 0)}, medium: {sev.get('medium', 0)}, low: {sev.get('low', 0)})",
        f"- Expected quality (Phase 4 test set): precision {meta['test_metrics']['precision']:.0%}, "
        f"recall {meta['test_metrics']['recall']:.0%}, false-positive rate {meta['test_metrics']['fpr']:.1%}",
        "",
        "## Highest-confidence tracking domains",
        "| Domain | Score | Severity |",
        "|---|---|---|",
        *[f"| {r.domain} | {r.score:.3f} | {r.severity} |" for r in top.itertuples()],
        "",
        "## Confidence and limitations",
        *[f"- {x}" for x in card["limitations"]],
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------- writing


def write_jsonl(records: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, default=str) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
