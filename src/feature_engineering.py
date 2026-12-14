"""Phase 3 - Data preparation and feature engineering (shared by both domains)."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def make_splits(X, y, ids, prep_cfg: Dict[str, Any], seed: int) -> Dict[str, Dict[str, Any]]:
    """Stratified train / validation / test split (60/20/20)."""
    test_size = prep_cfg.get("test_size", 0.2)
    val_size = prep_cfg.get("val_size", 0.2)

    # 1) cut the test set first: it stays untouched until the very end
    X_tmp, X_test, y_tmp, y_test, id_tmp, id_test = train_test_split(
        X, y, ids, test_size=test_size, stratify=y, random_state=seed
    )
    # 2) cut validation from what is left. val_size is a share of the WHOLE dataset,
    #    so 0.20 of everything = 0.20 / 0.80 = 0.25 of the remaining part
    rel_val = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val, id_train, id_val = train_test_split(
        X_tmp, y_tmp, id_tmp, test_size=rel_val, stratify=y_tmp, random_state=seed
    )
    splits = {
        "train": {"X": X_train, "y": y_train, "ids": id_train},
        "val": {"X": X_val, "y": y_val, "ids": id_val},
        "test": {"X": X_test, "y": y_test, "ids": id_test},
    }
    check_no_leakage(splits)
    return splits


def check_no_leakage(splits) -> pd.DataFrame:
    """Fail loudly if the same id or the same feature row appears in two splits."""
    names = list(splits)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared_ids = len(set(splits[a]["ids"]) & set(splits[b]["ids"]))
            ha = pd.util.hash_pandas_object(splits[a]["X"], index=False)
            hb = pd.util.hash_pandas_object(splits[b]["X"], index=False)
            shared_rows = len(set(ha) & set(hb))
            rows.append({"pair": f"{a}-{b}", "shared_ids": shared_ids, "shared_feature_rows": shared_rows})
    report = pd.DataFrame(rows)
    assert (report[["shared_ids", "shared_feature_rows"]] == 0).all().all(), f"Leakage!\n{report}"
    return report


def split_summary(splits) -> pd.DataFrame:
    return pd.DataFrame(
        {
            name: {
                "rows": len(s["y"]),
                "positives": int(s["y"].sum()),
                "positive_rate_pct": round(float(s["y"].mean() * 100), 2),
            }
            for name, s in splits.items()
        }
    ).T


class DomainFeatureBuilder(BaseEstimator, TransformerMixin):
    """Adds engineered features that need domain knowledge (selected by parser_mode)."""

    PDF_ACTIVE_COLS = [
        "JS",
        "Javascript",
        "AA",
        "OpenAction",
        "Launch",
        "EmbeddedFile",
        "RichMedia",
        "XFA",
        "Acroform",
        "JBIG2Decode",
    ]

    def __init__(self, mode: Optional[str] = None):
        self.mode = mode

    def fit(self, X, y=None):
        # nothing to learn; just remember the output column names
        self.feature_names_out_ = self._build(X.head(2)).columns.to_numpy()
        return self

    def transform(self, X):
        return self._build(X)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_

    def _build(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if self.mode == "pdf_static":
            num = X.select_dtypes(include=[np.number]).columns
            # the PDF parser writes -1 in (almost) every column when it can't read a file
            X["parse_failed"] = (X[num] == -1).sum(axis=1).ge(5).astype(int)
            X[num] = X[num].mask(X[num] == -1)  # -1 means "unknown", not a real count
            X["stream_gap"] = X["Endstream"] - X["Stream"]  # every opening tag should close
            X["obj_gap"] = X["Endobj"] - X["Obj"]
            active = [c for c in self.PDF_ACTIVE_COLS if c in X.columns]
            X["active_content"] = (X[active].fillna(0) > 0).sum(axis=1)
            X["objects_per_page"] = X["Obj"] / X["Pages"].clip(lower=1)
        elif self.mode == "web_tracker":
            X["fp_intensity"] = X["weighted_fp_score"] / (X["total_api_calls"] + 1)
            X["cookies_per_site"] = X["total_cookies_sent"] / (X["sites"] + 1)
            X["api_diversity"] = X["distinct_api_count"] / (X["total_api_calls"] + 1)
        return X


class NearZeroVarianceFilter(BaseEstimator, TransformerMixin):
    """Drop columns where ONE value covers more than max_dominant_freq of the TRAIN rows.
    Dropped columns starting with aggregate_prefix are summarised in one counter."""

    def __init__(self, max_dominant_freq: float = 0.995, aggregate_prefix: Optional[str] = None):
        self.max_dominant_freq = max_dominant_freq
        self.aggregate_prefix = aggregate_prefix

    def fit(self, X: pd.DataFrame, y=None):
        # share of rows taken by the most common value of each column
        dominant = X.apply(lambda s: s.value_counts(normalize=True, dropna=False).iloc[0])
        self.dropped_ = dominant[dominant > self.max_dominant_freq].index.tolist()
        self.aggregated_ = (
            [c for c in self.dropped_ if c.startswith(self.aggregate_prefix)] if self.aggregate_prefix else []
        )
        self.kept_ = [c for c in X.columns if c not in self.dropped_]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[self.kept_].copy()
        if self.aggregated_:
            # how many of the rare APIs does this row use?
            hits = X[self.aggregated_].fillna(0) > 0
            if self.aggregate_prefix == "api_":
                hits.columns = hits.columns.str.replace(r"^api_count_", "api_", regex=True)
            out[f"rare_{self.aggregate_prefix}hits"] = hits.T.groupby(level=0, sort=False).any().sum(axis=0)
        return out

    def get_feature_names_out(self, input_features=None):
        extra = [f"rare_{self.aggregate_prefix}hits"] if self.aggregated_ else []
        return np.array(self.kept_ + extra, dtype=object)


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """For each pair with |Spearman| > threshold (on TRAIN), drop the column less related to y."""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X: pd.DataFrame, y=None):
        ranks = X.rank()  # Spearman = Pearson correlation of the ranks
        corr = ranks.corr().abs()
        if y is not None:
            target_corr = ranks.corrwith(pd.Series(np.asarray(y), index=X.index).rank()).abs().fillna(0)
        else:
            target_corr = pd.Series(0, index=X.columns)
        # look only at the upper triangle so each pair is checked once
        upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
        dropped: List[str] = []
        for a, b in upper.stack().loc[lambda s: s > self.threshold].index:
            if a in dropped or b in dropped:  # one of them is already gone
                continue
            dropped.append(a if target_corr[a] < target_corr[b] else b)
        self.dropped_ = dropped
        self.kept_ = [c for c in X.columns if c not in dropped]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.kept_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.kept_, dtype=object)


def signed_log1p(X):
    """log(1+|x|) keeping the sign: tames huge counts, works for negative 'gap' features."""
    return np.sign(X) * np.log1p(np.abs(X))


def build_preprocessor(domain_cfg: Dict[str, Any], scale: bool) -> Pipeline:
    """Same recipe for both domains; only the config values differ."""
    prep = domain_cfg.get("preparation", {})
    steps = [
        ("domain_features", DomainFeatureBuilder(mode=domain_cfg.get("parser_mode"))),
        (
            "nzv_filter",
            NearZeroVarianceFilter(
                max_dominant_freq=prep.get("nzv_max_dominant_freq", 0.995),
                aggregate_prefix=prep.get("nzv_aggregate_prefix"),
            ),
        ),
        # median: robust to outliers. add_indicator: adds a 0/1 "was missing" column
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        # after imputation, so identical "was missing" columns are de-duplicated too
        ("corr_filter", CorrelationFilter(threshold=prep.get("corr_threshold", 0.95))),
    ]
    if prep.get("log_transform", True):
        steps.append(("log", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")))
    if scale:  # only for linear models; trees don't care about scale
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps).set_output(transform="pandas")


def preparation_report(pre: Pipeline, X_train: pd.DataFrame) -> Dict[str, Any]:
    """What the fitted preprocessor did, in numbers."""
    built = pre.named_steps["domain_features"].transform(X_train.head(2))
    nzv, corr = pre.named_steps["nzv_filter"], pre.named_steps["corr_filter"]
    return {
        "input_features": X_train.shape[1],
        "engineered_features_added": built.shape[1] - X_train.shape[1],
        "nzv_dropped": len(nzv.dropped_),
        "nzv_aggregated_into_counter": len(nzv.aggregated_),
        "corr_dropped": len(corr.dropped_),
        "final_features": len(pre.get_feature_names_out()),
    }


def save_splits(splits: Dict[str, Dict[str, Any]], out_dir, domain_id: str) -> None:
    """One parquet file per split: the features + __target__ (label) + __id__ (domain/FileName)."""
    from pathlib import Path

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, s in splits.items():
        df = s["X"].copy()
        df["__target__"] = s["y"].values
        df["__id__"] = s["ids"].values
        df.to_parquet(out_dir / f"{domain_id}_{name}.parquet", index=False)


def load_splits(in_dir, domain_id: str) -> Dict[str, Dict[str, Any]]:
    """Read the three files back into the same structure make_splits returns."""
    from pathlib import Path

    splits = {}
    for name in ["train", "val", "test"]:
        df = pd.read_parquet(Path(in_dir) / f"{domain_id}_{name}.parquet")
        splits[name] = {
            "X": df.drop(columns=["__target__", "__id__"]),
            "y": df["__target__"].astype(int),
            "ids": df["__id__"],
        }
    return splits
