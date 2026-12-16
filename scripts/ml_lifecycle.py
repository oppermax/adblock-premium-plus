# ruff: noqa: E501  (embedded HTML/CSS)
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
    failed, promoted, results = False, [], []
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
        results.append(
            {
                "domain": key,
                "model": trainer.best_name,
                "metrics": {k: float(cand[k]) for k in ("pr_auc", "recall", "fpr", "cost_per_1k")},
                "champion_cost_per_1k": float(champ["cost_per_1k"]) if champ else None,
                "verdict": verdict,
                "ok": not verdict.startswith("REGRESSION"),
            }
        )
        rows.append(
            f"| {key} | {trainer.best_name} | {cand['pr_auc']:.4f} | {cand['recall']:.4f} | {cand['fpr']:.4f} "
            f"| {cand['cost_per_1k']:.1f} | {champ['cost_per_1k'] if champ else float('nan'):.1f} | {verdict} |"
        )
    emit(f"train_{args.mode}.md", f"### Model {args.mode}\n\n" + "\n".join(rows))
    (REPORT_DIR / f"train_{args.mode}.json").write_text(json.dumps(results, indent=2))
    if args.mode == "promote":
        (REPORT_DIR / "promoted.txt").write_text(",".join(promoted))
    return 1 if failed else 0


def cmd_drift(args) -> int:
    cfg = load_config()
    seed = cfg.get("random_seed", 42)
    lines, retrain, summary = ["### Drift & retraining check", ""], False, []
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
        summary.append(
            {
                "domain": key,
                "n_features": len(report),
                "n_drifted": len(decision["drifted_features"]),
                "n_moderate": int((report["status"] == "moderate").sum()),
                "new_labels": decision["new_labels"],
                "labels_needed": decision["labels_needed"],
                "retrain": bool(decision["retrain"]),
                "top": [
                    {"feature": r.feature, "psi": float(r.psi), "status": str(r.status)}
                    for r in report.head(8).itertuples()
                ],
            }
        )
    emit("drift.md", "\n".join(lines))
    (REPORT_DIR / "drift.json").write_text(json.dumps(summary, indent=2))
    (REPORT_DIR / "retrain_needed.txt").write_text(str(retrain).lower())
    return 0


DASHBOARD_CSS = """
:root{--ok:#1a7f4b;--warn:#b7791f;--bad:#c0392b;--ink:#1f2937;--mute:#6b7280;--line:#e5e7eb;--bg:#f6f7f9}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,sans-serif;color:var(--ink);background:var(--bg)}
header{background:#111827;color:#fff;padding:1.4rem 1rem}header>div,main{max-width:64rem;margin:0 auto;padding:0 1rem}
h1{margin:0;font-size:1.5rem}header p{margin:.2rem 0 0;color:#9ca3af;font-size:.85rem}
.banner{display:inline-block;margin-top:.8rem;padding:.25rem .8rem;border-radius:99px;font-weight:600;font-size:.85rem}
.ok{background:#d1fae5;color:var(--ok)}.warn{background:#fef3c7;color:var(--warn)}.bad{background:#fee2e2;color:var(--bad)}
h2{margin:2rem 0 .8rem;font-size:1.1rem}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(20rem,1fr));gap:1rem}
.card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:1rem 1.2rem}
.card h3{margin:0 0 .2rem;font-size:1rem}.sub{color:var(--mute);font-size:.8rem;margin-bottom:.8rem}
.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:.5rem}.kpi b{display:block;font-size:1.25rem}.kpi span{color:var(--mute);font-size:.75rem}
table{width:100%;border-collapse:collapse;background:#fff;border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{padding:.5rem .7rem;text-align:left;border-bottom:1px solid var(--line);font-size:.9rem}th{background:#f9fafb;color:var(--mute);font-weight:600}
.pill{padding:.1rem .6rem;border-radius:99px;font-size:.78rem;font-weight:600}.bar{height:8px;border-radius:4px;background:#e5e7eb;min-width:6rem}
.bar i{display:block;height:100%;border-radius:4px}code{font-size:.8rem;color:var(--mute)}footer{color:var(--mute);font-size:.8rem;margin:2rem 0}
"""


def build_dashboard(cfg: Dict[str, Any], generated: str) -> str:
    """Self-contained HTML page (no external assets) with champion cards, regression check and drift bars."""
    from html import escape as e

    def load(name):
        path = REPORT_DIR / name
        return json.loads(path.read_text()) if path.exists() else None

    train, drift = load("train_check.json"), load("drift.json")
    regressed = bool(train) and any(not r["ok"] for r in train)
    drifted = bool(drift) and any(d["retrain"] for d in drift)
    if regressed:
        state = ("bad", "Regression detected")
    elif drifted:
        state = ("warn", "Retraining recommended")
    elif train is None and drift is None:
        state = ("warn", "No checks run yet")
    else:
        state = ("ok", "All checks passing")

    cards = ""
    for key, dcfg in cfg["domains"].items():
        m = champion_meta(dcfg)
        t = m["test_metrics"]
        kpis = "".join(
            f'<div class="kpi"><b>{v}</b><span>{k}</span></div>'
            for k, v in [
                ("PR-AUC", f"{t['pr_auc']:.4f}"),
                ("recall", f"{t['recall']:.4f}"),
                ("FPR", f"{t['fpr']:.4f}"),
                ("cost / 1k", f"{t['cost_per_1k']:.0f}"),
            ]
        )
        cards += (
            f'<div class="card"><h3>{e(dcfg["title"])}</h3>'
            f'<div class="sub">{e(m["model"])} &middot; threshold {m["threshold"]:.2f} &middot; '
            f'<code>{e(m["model_sha256"][:12])}</code></div><div class="kpis">{kpis}</div></div>'
        )

    check = ""
    for r in train or []:
        cls = "ok" if r["ok"] else "bad"
        champ = r["champion_cost_per_1k"]
        check += (
            f"<tr><td>{e(r['domain'])}</td><td>{r['metrics']['pr_auc']:.4f}</td><td>{r['metrics']['recall']:.4f}</td>"
            f"<td>{r['metrics']['cost_per_1k']:.1f}</td><td>{'-' if champ is None else f'{champ:.1f}'}</td>"
            f'<td><span class="pill {cls}">{e(r["verdict"])}</span></td></tr>'
        )
    check_html = (
        "<table><tr><th>Domain</th><th>PR-AUC</th><th>Recall</th><th>Cost/1k</th><th>Champion cost/1k</th>"
        f"<th>Verdict</th></tr>{check}</table>"
        if check
        else "<p>Not run.</p>"
    )

    color = {"stable": "#1a7f4b", "moderate": "#b7791f", "drift": "#c0392b"}
    drift_html = ""
    for d in drift or []:
        rows = "".join(
            f"<tr><td>{e(x['feature'])}</td><td>{x['psi']:.4f}</td>"
            f'<td><div class="bar"><i style="width:{min(x["psi"] / 0.5, 1) * 100:.0f}%;background:{color.get(x["status"], "#999")}">'
            f"</i></div></td></tr>"
            for x in d["top"]
        )
        pill = "bad" if d["retrain"] else "ok"
        drift_html += (
            f'<div class="card"><h3>{e(d["domain"])}</h3><div class="sub">'
            f'<span class="pill {pill}">{"retrain recommended" if d["retrain"] else "no action"}</span> '
            f"{d['n_drifted']} drifted / {d['n_moderate']} moderate of {d['n_features']} features &middot; "
            f"{d['new_labels']}/{d['labels_needed']} feedback labels</div>"
            f"<table><tr><th>Top features</th><th>PSI</th><th>(0 &ndash; 0.5)</th></tr>{rows}</table></div>"
        )

    return (
        "<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
        f"<title>Model Monitoring Dashboard</title><style>{DASHBOARD_CSS}</style>"
        f"<header><div><h1>Model Monitoring Dashboard</h1><p>adblock-premium-plus &middot; generated {e(generated)}</p>"
        f'<span class="banner {state[0]}">{state[1]}</span></div></header><main>'
        f"<h2>Champion models</h2><div class=grid>{cards}</div>"
        f"<h2>Regression check (fresh retrain vs. champion)</h2>{check_html}"
        f"<h2>Data drift &amp; retraining trigger</h2><div class=grid>{drift_html or '<p>Not run.</p>'}</div>"
        "<footer>PSI &lt; 0.1 stable, 0.1&ndash;0.25 moderate, &gt; 0.25 drift. Drift is measured against the held-out "
        "split until production data is available. History is not kept: each run replaces this page.</footer></main></html>"
    )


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
            "# Model Monitoring Dashboard",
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
    (REPORT_DIR / "index.html").write_text(build_dashboard(cfg, now))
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
