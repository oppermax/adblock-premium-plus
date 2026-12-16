"""Model lifecycle automation used by the GitHub Actions workflows.

    python scripts/ml_lifecycle.py train --mode check   [--domain pdf_malware]   # PR gate: fail on regression
    python scripts/ml_lifecycle.py train --mode promote                          # retrain: overwrite champion if better
    python scripts/ml_lifecycle.py drift [--current new.parquet]                 # PSI drift + retrain trigger
    python scripts/ml_lifecycle.py status                                        # reports/status.md from the above

The champion is the committed ``outputs/models/<domain_id>/selected_model_meta.json``.
Markdown reports go to ``reports/`` (and to the GitHub step summary when available).
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.data_processor import DataProcessor  # noqa: E402
from src.feature_engineering import make_splits  # noqa: E402
from src.feedback import drift_report, load_feedback, retrain_check  # noqa: E402

REPORT_DIR = ROOT / "reports"
# Regression gate: how much worse than the champion a candidate may be before CI fails.
MAX_PR_AUC_DROP = 0.02
MAX_RECALL_DROP = 0.05
MAX_COST_INCREASE = 0.10  # relative
# Promotion: a candidate must be at least this much cheaper than the champion.
MIN_COST_IMPROVEMENT = 0.02  # relative
PSI_DRIFT = 0.25


def load_config() -> Dict[str, Any]:
    cfg = yaml.safe_load((ROOT / "configs" / "domains.yaml").read_text())
    for d in cfg["domains"].values():  # paths in the YAML are relative to notebooks/
        d["raw_path"] = str((ROOT / "notebooks" / d["raw_path"]).resolve())
    return cfg


def select_domains(cfg: Dict[str, Any], name: str) -> Dict[str, Dict[str, Any]]:
    domains = cfg["domains"]
    return domains if name == "all" else {name: domains[name]}


def prepare_splits(domain_cfg: Dict[str, Any], seed: int):
    processor = DataProcessor(domain_cfg)
    X, y, ids, _ = processor.process(processor.load())
    return make_splits(X, y, ids, domain_cfg.get("preparation", {}), seed)


def champion_meta(domain_cfg: Dict[str, Any]) -> Dict[str, Any]:
    path = ROOT / "outputs" / "models" / domain_cfg["domain_id"] / "selected_model_meta.json"
    return json.loads(path.read_text()) if path.exists() else {}


def regressions(champ: Dict[str, float], cand: Dict[str, float]) -> List[str]:
    problems = []
    if cand["pr_auc"] < champ["pr_auc"] - MAX_PR_AUC_DROP:
        problems.append(f"PR-AUC {champ['pr_auc']:.4f} -> {cand['pr_auc']:.4f} (max drop {MAX_PR_AUC_DROP})")
    if cand["recall"] < champ["recall"] - MAX_RECALL_DROP:
        problems.append(f"recall {champ['recall']:.4f} -> {cand['recall']:.4f} (max drop {MAX_RECALL_DROP})")
    if cand["cost_per_1k"] > champ["cost_per_1k"] * (1 + MAX_COST_INCREASE):
        problems.append(
            f"cost/1k {champ['cost_per_1k']:.1f} -> {cand['cost_per_1k']:.1f} (max +{MAX_COST_INCREASE:.0%})"
        )
    return problems


def emit(name: str, text: str) -> None:
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / name).write_text(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(text + "\n")
    print(text)


def cmd_train(args) -> int:
    from src.modeling import ModelTrainer  # heavy import (MLflow, SHAP deps)

    cfg = load_config()
    seed = cfg.get("random_seed", 42)
    rows = [
        "| domain | model | PR-AUC | recall | FPR | cost/1k | champion cost/1k | verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    failed, promoted = False, []
    for key, dcfg in select_domains(cfg, args.domain).items():
        splits = prepare_splits(dcfg, seed)
        trainer = ModelTrainer(dcfg, cfg["mlflow"], seed)
        trainer.run(splits)
        cand = trainer.results[trainer.best_name]["test"]
        champ = champion_meta(dcfg).get("test_metrics")
        verdict = "no champion"
        if champ:
            problems = regressions(champ, cand)
            better = cand["cost_per_1k"] <= champ["cost_per_1k"] * (1 - MIN_COST_IMPROVEMENT)
            if problems:
                failed = failed or args.mode == "check"
                verdict = "REGRESSION: " + "; ".join(problems)
            elif args.mode == "promote":
                verdict = "promoted" if better else "kept champion (no meaningful improvement)"
                if better:
                    promoted.append(key)
            else:
                verdict = "ok"
        elif args.mode == "promote":
            promoted.append(key)
        if args.mode == "promote" and key in promoted:
            trainer.save_selected(splits)
        rows.append(
            f"| {key} | {trainer.best_name} | {cand['pr_auc']:.4f} | {cand['recall']:.4f} | {cand['fpr']:.4f} "
            f"| {cand['cost_per_1k']:.1f} | {champ['cost_per_1k'] if champ else float('nan'):.1f} | {verdict} |"
        )
    emit(f"train_{args.mode}.md", f"### Model {args.mode}\n\n" + "\n".join(rows))
    if args.mode == "promote":
        (REPORT_DIR / "promoted.txt").write_text(",".join(promoted))
    return 1 if failed else 0


def cmd_drift(args) -> int:
    cfg = load_config()
    seed = cfg.get("random_seed", 42)
    lines, retrain = ["### Drift & retraining check", ""], False
    for key, dcfg in select_domains(cfg, args.domain).items():
        splits = prepare_splits(dcfg, seed)
        ref = splits["train"]["X"]
        if args.current:  # fresh data in the same raw format
            cur, _, _, _ = DataProcessor(dcfg).process(pd.read_parquet(args.current))
        else:  # smoke mode: no production data yet, compare against the held-out split
            cur = splits["test"]["X"]
        numeric = [c for c in ref.columns if pd.api.types.is_numeric_dtype(ref[c]) and c in cur.columns]
        report = drift_report(ref, cur, numeric)
        fb = load_feedback(dcfg["domain_id"])
        decision = retrain_check(fb, drift=report)
        retrain = retrain or decision["retrain"]
        top = "```\n" + report.head(5).to_string(index=False) + "\n```"
        lines += [
            f"**{key}**: {len(decision['drifted_features'])} drifted features (PSI > {PSI_DRIFT}), "
            f"{decision['new_labels']}/{decision['labels_needed']} new labels -> "
            f"{'**retrain**' if decision['retrain'] else 'no action'}",
            "",
            top,
            "",
        ]
        REPORT_DIR.mkdir(exist_ok=True)
        report.to_csv(REPORT_DIR / f"drift_{key}.csv", index=False)
    emit("drift.md", "\n".join(lines))
    (REPORT_DIR / "retrain_needed.txt").write_text(str(retrain).lower())
    return 0


def cmd_status(args) -> int:
    """Assemble reports/status.md from the champion metadata and the latest check/drift reports."""
    from datetime import datetime, timezone

    cfg = load_config()
    rows = [
        "| domain | model | threshold | PR-AUC | recall | FPR | cost/1k | model SHA-256 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, dcfg in cfg["domains"].items():
        m = champion_meta(dcfg)
        t = m["test_metrics"]
        rows.append(
            f"| {key} | {m['model']} | {m['threshold']:.2f} | {t['pr_auc']:.4f} | {t['recall']:.4f} "
            f"| {t['fpr']:.4f} | {t['cost_per_1k']:.1f} | `{m['model_sha256'][:12]}` |"
        )

    def section(name: str, fallback: str) -> str:
        path = REPORT_DIR / name
        return path.read_text().replace("### ", "#### ", 1) if path.exists() else fallback

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    text = "\n\n".join(
        [
            "# Model status",
            f"_Generated {now}_",
            "## Champion models (committed, test split)",
            "\n".join(rows),
            "## Re-evaluation (fresh retrain vs. champion)",
            section("train_check.md", "_not run_"),
            "## Drift & retraining trigger",
            section("drift.md", "_not run_"),
        ]
    )
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "status.md").write_text(text + "\n")
    print(text)
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--mode", choices=["check", "promote"], default="check")
    t.add_argument("--domain", default="all")
    t.set_defaults(fn=cmd_train)
    d = sub.add_parser("drift")
    d.add_argument("--domain", default="all")
    d.add_argument("--current", help="parquet with fresh raw data (default: held-out test split)")
    d.set_defaults(fn=cmd_drift)
    st = sub.add_parser("status")
    st.set_defaults(fn=cmd_status)
    args = p.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
