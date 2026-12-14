"""Unit tests for Phase 5 (no dataset or model needed)."""

import numpy as np
import pandas as pd

from src.feedback import allowlist, psi, retune_threshold
from src.intel_products import build_tracker_decisions, pdf_attack_mapping, severity, write_blocklist


def test_severity_bands():
    assert severity(0.02, 0.04) is None
    assert severity(0.10, 0.04) == "low"
    assert severity(0.70, 0.04) == "medium"
    assert severity(0.95, 0.04) == "high"


def test_pdf_attack_mapping_rules():
    clean = pd.Series({"JS": 0, "Javascript": 0, "Stream": 3, "Endstream": 3, "Obj": 9, "Endobj": 9, "JBIG2Decode": 0})
    ids = [t["id"] for t in pdf_attack_mapping(clean)]
    assert ids == ["T1566.001", "T1204.002"]

    nasty = clean.copy()
    nasty[["JS", "Endstream", "JBIG2Decode"]] = [2, 5, 1]
    ids = [t["id"] for t in pdf_attack_mapping(nasty)]
    assert {"T1059.007", "T1027", "T1203"} <= set(ids)


def test_blocklist_skips_allowlisted(tmp_path):
    meta = {"threshold": 0.5}
    dec = build_tracker_decisions(["a.com", "b.com", "c.com"], np.array([0.9, 0.8, 0.1]), meta)
    out = write_blocklist(dec, allowlist=["b.com"], out_dir=tmp_path)
    text = (tmp_path / "tracker_blocklist.txt").read_text()
    assert out["blocked"] == 1
    assert "||a.com^" in text and "b.com^" not in text and "c.com" not in text


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 5000)) < 0.1
    assert psi(ref, rng.normal(2, 1, 5000)) > 0.25


def test_feedback_helpers():
    fb = pd.DataFrame({"item_id": ["x", "y"], "score": [0.9, 0.6], "verdict": [1, 0]})
    assert allowlist(fb) == ["y"]
    r = retune_threshold(fb, cost_fp=1, cost_fn=1, current=0.5, min_items=30)
    assert r["changed"] is False and r["new"] == 0.5  # too little feedback: keep the threshold
