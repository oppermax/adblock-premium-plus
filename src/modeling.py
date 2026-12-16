"""Phase 4 - Modeling: train, tune, pick cost-based thresholds, evaluate, log to MLflow."""

import hashlib
import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from .feature_engineering import build_preprocessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # don't send usage data to MLflow's servers


def get_model_zoo(seed: int) -> Dict[str, Dict[str, Any]]:
    """The four models, each with a small grid of settings to try."""
    return {
        "logistic_regression": {
            "estimator": LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed),
            "grid": {"clf__C": [0.01, 0.1, 1.0, 10.0]},
            "scale": True,
        },
        "random_forest": {
            "estimator": RandomForestClassifier(
                n_estimators=300, class_weight="balanced_subsample", n_jobs=-1, random_state=seed
            ),
            "grid": {"clf__max_depth": [None, 20], "clf__min_samples_leaf": [1, 3]},
            "scale": False,
        },
        "hist_gradient_boosting": {
            "estimator": HistGradientBoostingClassifier(class_weight="balanced", random_state=seed),
            "grid": {"clf__learning_rate": [0.05, 0.1], "clf__max_leaf_nodes": [15, 31]},
            "scale": False,
        },
        "knn": {
            "estimator": KNeighborsClassifier(n_jobs=-1),
            "grid": {"clf__n_neighbors": [5, 15, 31], "clf__weights": ["uniform", "distance"]},
            "scale": True,  # distance-based, so features must be on the same scale
        },
    }


def compute_metrics(y_true, proba, threshold: float, cost_fp: float, cost_fn: float) -> Dict[str, float]:
    """Evaluate predictions using classification metrics and error costs.

    Computes accuracy, precision, recall, F1, AUC, confusion
    matrix counts, and the weighted cost per 1,000 predictions.
    """
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,  # share of benign items wrongly flagged
        "fnr": fn / (fn + tp) if (fn + tp) else 0.0,  # share of threats missed
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "cost_per_1k": 1000 * (cost_fp * fp + cost_fn * fn) / len(y_true),
    }


def best_threshold(y_true, proba, cost_fp: float, cost_fn: float) -> float:
    """Try thresholds 0.01..0.99 and keep the one with the lowest total cost."""
    grid = np.linspace(0.01, 0.99, 99)
    y = np.asarray(y_true)
    costs = [cost_fp * np.sum((proba >= t) & (y == 0)) + cost_fn * np.sum((proba < t) & (y == 1)) for t in grid]
    return float(grid[int(np.argmin(costs))])


def dataset_fingerprint(X: pd.DataFrame, y) -> str:
    """SHA-256 of the exact training data, to prove later which data a model was trained on."""
    h = hashlib.sha256(pd.util.hash_pandas_object(X, index=False).values.tobytes())
    h.update(np.asarray(y).tobytes())
    return h.hexdigest()


def trusted_skops_types(model) -> List[str]:
    """MLflow 3 saves sklearn models with skops instead of pickle (pickle can run code when loaded).
    We explicitly trust only our own transformers + sklearn/numpy internals."""
    import skops.io as sio

    found = sio.get_untrusted_types(data=sio.dumps(model))
    return [t for t in found if t.startswith(("src.feature_engineering.", "sklearn.", "numpy."))]


class ModelTrainer:
    """Train, compare, evaluate, and track ML models for one domain."""

    def __init__(self, domain_cfg: Dict[str, Any], mlflow_cfg: Dict[str, Any], seed: int = 42):
        self.cfg = domain_cfg
        self.mcfg = domain_cfg.get("modeling", {})
        self.domain_id = domain_cfg["domain_id"]
        self.title = domain_cfg["title"]
        self.seed = seed
        self.cost_fp = float(self.mcfg.get("cost_fp", 1))
        self.cost_fn = float(self.mcfg.get("cost_fn", 1))
        self.fig_dir = PROJECT_ROOT / "outputs" / "figures" / self.domain_id
        self.model_dir = PROJECT_ROOT / "outputs" / "models" / self.domain_id
        self.fig_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.results: Dict[str, Dict[str, Any]] = {}

        # MLflow: a local sqlite database + one experiment per domain
        mlflow.set_tracking_uri(f"sqlite:///{PROJECT_ROOT / mlflow_cfg.get('tracking_db', 'mlflow.db')}")
        exp_name = f"{mlflow_cfg.get('experiment_prefix', 'pipeline')}/{self.domain_id}"
        if mlflow.get_experiment_by_name(exp_name) is None:
            mlflow.create_experiment(
                exp_name, artifact_location=(PROJECT_ROOT / mlflow_cfg.get("artifact_dir", "mlruns")).as_uri()
            )
        mlflow.set_experiment(exp_name)

    def run(self, splits: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
        """Train and compare candidate models using the provided data splits.

        Performs cross-validation on training data, selects thresholds
        using validation costs, evaluates on test data, and logs
        experiments and the selected model to MLflow.

        Returns:
            DataFrame comparing model performance and error costs.
        """
        X_tr, y_tr = splits["train"]["X"], splits["train"]["y"]
        X_va, y_va = splits["val"]["X"], splits["val"]["y"]
        X_te, y_te = splits["test"]["X"], splits["test"]["y"]
        zoo = get_model_zoo(self.seed)
        cv = StratifiedKFold(n_splits=self.mcfg.get("cv_folds", 5), shuffle=True, random_state=self.seed)
        scoring = self.mcfg.get("cv_scoring", "average_precision")

        with mlflow.start_run(run_name=f"{self.domain_id}_comparison") as parent:
            self.parent_run_id = parent.info.run_id
            mlflow.set_tags(
                {"domain": self.domain_id, "phase": "4", "train_data_sha256": dataset_fingerprint(X_tr, y_tr)}
            )
            mlflow.log_params(
                {
                    "seed": self.seed,
                    "cost_fp": self.cost_fp,
                    "cost_fn": self.cost_fn,
                    "n_train": len(y_tr),
                    "n_val": len(y_va),
                    "n_test": len(y_te),
                    **{f"prep_{k}": v for k, v in self.cfg.get("preparation", {}).items()},
                }
            )

            for name in self.mcfg.get("models", list(zoo)):
                spec = zoo[name]
                # 1) preprocessing + model in ONE pipeline
                pipe = Pipeline(
                    [("prep", build_preprocessor(self.cfg, scale=spec["scale"])), ("clf", clone(spec["estimator"]))]
                )
                # 2) tune with 5-fold CV on TRAIN; the whole pipeline is refitted in every fold
                search = GridSearchCV(pipe, spec["grid"], cv=cv, n_jobs=-1, scoring=scoring)
                with mlflow.start_run(run_name=name, nested=True):
                    search.fit(X_tr, y_tr)
                    model = search.best_estimator_
                    p_va = model.predict_proba(X_va)[:, 1]
                    p_te = model.predict_proba(X_te)[:, 1]
                    # 3) threshold chosen on VALIDATION, then reported on TEST
                    thr = best_threshold(y_va, p_va, self.cost_fp, self.cost_fn)
                    m_va = compute_metrics(y_va, p_va, thr, self.cost_fp, self.cost_fn)
                    m_te = compute_metrics(y_te, p_te, thr, self.cost_fp, self.cost_fn)
                    m_te_05 = compute_metrics(y_te, p_te, 0.5, self.cost_fp, self.cost_fn)
                    # 4) log everything
                    mlflow.set_tag("model_family", name)
                    mlflow.log_params({k.replace("clf__", ""): v for k, v in search.best_params_.items()})
                    mlflow.log_params(
                        {
                            "threshold": thr,
                            "n_features_after_prep": len(model.named_steps["prep"].get_feature_names_out()),
                        }
                    )
                    mlflow.log_metric(f"cv_{scoring}", search.best_score_)
                    mlflow.log_metrics({f"val_{k}": v for k, v in m_va.items()})
                    mlflow.log_metrics({f"test_{k}": v for k, v in m_te.items()})
                    mlflow.log_metric("test_cost_per_1k_at_0.5", m_te_05["cost_per_1k"])

                self.results[name] = {
                    "model": model,
                    "threshold": thr,
                    "cv_score": search.best_score_,
                    "best_params": search.best_params_,
                    "val": m_va,
                    "test": m_te,
                    "test_at_0.5": m_te_05,
                    "p_test": p_te,
                }

            # 5) select the model with the lowest VALIDATION cost (ties -> higher PR-AUC)
            self.best_name = min(
                self.results,
                key=lambda n: (round(self.results[n]["val"]["cost_per_1k"], 6), -self.results[n]["val"]["pr_auc"]),
            )
            mlflow.set_tag("selected_model", self.best_name)
            table = self.comparison_table()
            mlflow.log_table(table.reset_index(), "model_comparison.json")
            best = self.results[self.best_name]
            kwargs = dict(
                name="selected_model",
                input_example=X_tr.head(5),
                registered_model_name=f"{self.domain_id}_classifier",
                pyfunc_predict_fn="predict_proba",
                metadata={"threshold": best["threshold"], "positive_class": 1},
                signature=mlflow.models.infer_signature(X_tr.head(5), best["model"].predict_proba(X_tr.head(5))),
            )
            try:
                mlflow.sklearn.log_model(
                    best["model"], skops_trusted_types=trusted_skops_types(best["model"]), **kwargs
                )
            except (TypeError, ImportError):  # older MLflow without skops support
                mlflow.sklearn.log_model(best["model"], **kwargs)
        return table

    def comparison_table(self) -> pd.DataFrame:
        """Summarize model metrics and rank candidates by validation cost.

        Returns:
            DataFrame containing cross-validation scores, selected
            thresholds, test metrics, and model selection status.
        """
        rows = {}
        for name, r in self.results.items():
            rows[name] = {
                "cv_pr_auc": r["cv_score"],
                "threshold": r["threshold"],
                "val_cost_per_1k": r["val"]["cost_per_1k"],
                **{
                    f"test_{k}": r["test"][k]
                    for k in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "fpr", "fnr", "cost_per_1k"]
                },
                "test_cost_per_1k_at_0.5": r["test_at_0.5"]["cost_per_1k"],
                "selected": name == getattr(self, "best_name", None),
            }
        return pd.DataFrame(rows).T.sort_values("val_cost_per_1k")

    def latency_table(self, splits, n_single: int = 100) -> pd.DataFrame:
        """Scoring speed and in-memory size of every trained model, on the same test data.

        'one item' = scoring requests one by one (a browser asking about one domain);
        'per item in a batch' = scoring the whole test set at once (a gateway scanning a queue).
        """
        X = splits["test"]["X"]
        if len(X) == 0:
            raise ValueError("latency_table requires a nonempty test split")
        if n_single <= 0:
            raise ValueError("n_single must be positive")
        n_single = min(n_single, len(X))
        rows = {}
        for name, r in self.results.items():
            model = r["model"]
            model.predict_proba(X.iloc[[0]])  # warm-up call, not timed
            t0 = time.perf_counter()
            model.predict_proba(X)
            batch_ms = (time.perf_counter() - t0) / len(X) * 1000
            t0 = time.perf_counter()
            for i in range(n_single):
                model.predict_proba(X.iloc[[i]])
            single_ms = (time.perf_counter() - t0) / n_single * 1000
            rows[name] = {
                "one item (ms)": single_ms,
                "per item in a batch (ms)": batch_ms,
                "model size (KB)": len(pickle.dumps(model)) / 1024,  # KNN stores the whole training set
            }
        return pd.DataFrame(rows).T.sort_values("one item (ms)").round(3)

        # ---------- plots ----------

    def plot_curves(self, splits):
        y_te = splits["test"]["y"]
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for name, r in self.results.items():
            RocCurveDisplay.from_predictions(y_te, r["p_test"], name=name, ax=axes[0])
            PrecisionRecallDisplay.from_predictions(y_te, r["p_test"], name=name, ax=axes[1])
        axes[0].set_title(f"ROC curve (test) - {self.title}", fontweight="bold")
        axes[1].set_title("Precision-Recall curve (test)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(self.fig_dir / "roc_pr_curves.png", dpi=200)
        self._log_to_parent(fig, "roc_pr_curves.png")
        return fig

    def plot_confusion_matrices(self, splits):
        y_te = splits["test"]["y"]
        fig, axes = plt.subplots(1, len(self.results), figsize=(5 * len(self.results), 4))
        for ax, (name, r) in zip(np.atleast_1d(axes), self.results.items()):
            ConfusionMatrixDisplay.from_predictions(
                y_te,
                (r["p_test"] >= r["threshold"]).astype(int),
                display_labels=["Benign", "Threat"],
                cmap="Blues",
                colorbar=False,
                ax=ax,
            )
            tag = "  [SELECTED]" if name == self.best_name else ""
            ax.set_title(f"{name}\nthreshold={r['threshold']:.2f}{tag}", fontweight="bold")
        fig.tight_layout()
        fig.savefig(self.fig_dir / "confusion_matrices.png", dpi=200)
        self._log_to_parent(fig, "confusion_matrices.png")
        return fig

    def plot_threshold_cost(self, splits):
        """Expected cost for every threshold, for the selected model, on validation."""
        r = self.results[self.best_name]
        y_va = splits["val"]["y"]
        p_va = r["model"].predict_proba(splits["val"]["X"])[:, 1]
        grid = np.linspace(0.01, 0.99, 99)
        costs = [compute_metrics(y_va, p_va, t, self.cost_fp, self.cost_fn)["cost_per_1k"] for t in grid]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(grid, costs, color="#2b5c8f")
        ax.axvline(r["threshold"], color="#c0392b", ls="--", label=f"chosen = {r['threshold']:.2f}")
        ax.axvline(0.5, color="grey", ls=":", label="default 0.5")
        ax.set_xlabel("Decision threshold")
        ax.set_ylabel("Cost per 1,000 decisions")
        ax.set_title(f"Threshold vs. cost (validation)  FP={self.cost_fp:g}, FN={self.cost_fn:g}", fontweight="bold")
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.fig_dir / "threshold_cost.png", dpi=200)
        self._log_to_parent(fig, "threshold_cost.png")
        return fig

    # ---------- interpretability ----------
    def permutation_importance_table(self, splits, top_k: int = 15) -> pd.DataFrame:
        """Shuffle one column at a time on TEST; a big drop in PR-AUC = the model relies on it."""
        r = self.results[self.best_name]
        X_te, y_te = splits["test"]["X"], splits["test"]["y"]
        imp = permutation_importance(
            r["model"], X_te, y_te, scoring="average_precision", n_repeats=5, random_state=self.seed, n_jobs=-1
        )
        df = (
            pd.DataFrame(
                {
                    "feature": X_te.columns,
                    "importance_mean": imp.importances_mean,
                    "importance_std": imp.importances_std,
                }
            )
            .sort_values("importance_mean", ascending=False)
            .head(top_k)
            .reset_index(drop=True)
        )
        fig, ax = plt.subplots(figsize=(8, 0.4 * top_k + 1))
        sns.barplot(data=df, y="feature", x="importance_mean", color="#2b5c8f", ax=ax)
        ax.set_title(f"Permutation importance - {self.best_name} (drop in PR-AUC)", fontweight="bold")
        fig.tight_layout()
        fig.savefig(self.fig_dir / "permutation_importance.png", dpi=200)
        self._log_to_parent(fig, "permutation_importance.png")
        plt.show()
        return df

    def shap_summary(self, splits, n_samples: int = 500):
        """SHAP: how much each feature pushed each prediction towards 'threat' or 'benign'."""
        import shap

        model = self.results[self.best_name]["model"]
        prep, clf = model.named_steps["prep"], model.named_steps["clf"]
        X_s = prep.transform(
            splits["test"]["X"].sample(min(n_samples, len(splits["test"]["X"])), random_state=self.seed)
        )
        if self.best_name == "logistic_regression":
            explainer = shap.LinearExplainer(clf, prep.transform(splits["train"]["X"]))
        elif self.best_name == "knn":
            # KNN has no fast explainer: use the model-agnostic one on a small background/sample
            background = shap.kmeans(prep.transform(splits["train"]["X"]), 25)
            X_s = X_s[:100]
            explainer = shap.KernelExplainer(clf.predict_proba, background)
        else:
            explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X_s)
        if isinstance(sv, list):
            sv = sv[1]
        if np.ndim(sv) == 3:
            sv = sv[:, :, 1]
        plt.figure()
        shap.summary_plot(sv, X_s, max_display=15, show=False)
        fig = plt.gcf()
        fig.suptitle(f"SHAP summary - {self.best_name} ({self.domain_id})", fontweight="bold")
        fig.tight_layout()
        fig.savefig(self.fig_dir / f"shap_summary_{self.best_name}.png", dpi=200, bbox_inches="tight")
        self._log_to_parent(fig, f"shap_summary_{self.best_name}.png")
        plt.show()

    def _log_to_parent(self, fig, artifact_name):
        with mlflow.start_run(run_id=self.parent_run_id):
            mlflow.log_figure(fig, artifact_name)

    # ---------- export for Phase 5 ----------
    def save_selected(self, splits) -> Dict[str, Any]:
        """Export the selected model and its metadata for Phase 5.

        Saves the trained pipeline and a JSON file containing
        its threshold, evaluation metrics, and SHA-256 hashes.

        Returns:
            Dictionary containing the exported model metadata.
        """
        r = self.results[self.best_name]
        path = self.model_dir / "selected_model.joblib"
        joblib.dump(r["model"], path)
        meta = {
            "domain_id": self.domain_id,
            "model": self.best_name,
            "threshold": r["threshold"],
            "cost_fp": self.cost_fp,
            "cost_fn": self.cost_fn,
            "input_columns": list(splits["train"]["X"].columns),
            "test_metrics": {k: float(v) for k, v in r["test"].items()},
            "train_data_sha256": dataset_fingerprint(splits["train"]["X"], splits["train"]["y"]),
            "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),  # check before loading!
            "mlflow_run_id": self.parent_run_id,
        }
        (self.model_dir / "selected_model_meta.json").write_text(json.dumps(meta, indent=2))
        return meta
