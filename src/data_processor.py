from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from datasets import load_dataset


class DataProcessor:
    """Load and clean datasets using domain-specific configurations."""

    def __init__(self, domain_cfg: Dict[str, Any]):
        self.cfg = domain_cfg
        self.domain_id = domain_cfg["domain_id"]
        self.title = domain_cfg["title"]

    def load(self) -> pd.DataFrame:
        """Load dataset (from .parquet or huggingface)"""
        source_type = self.cfg["source_type"]

        if source_type == "huggingface":
            ds = load_dataset(self.cfg["dataset_name"])
            df = ds[self.cfg["split"]].to_pandas()
        elif source_type == "parquet":
            df = pd.read_parquet(self.cfg["raw_path"])
        else:
            raise ValueError(f"source_type no válido: {source_type}")

        df.columns = [str(c).strip() for c in df.columns]
        return df

    def _apply_domain_coercion(self, X: pd.DataFrame) -> pd.DataFrame:
        """Applies different types of cleaning, depending on data type"""
        mode = self.cfg.get("parser_mode")  # parse_mode is defined in domains.yaml
        X_out = X.copy()

        if mode == "pdf_static":  # domain 2
            # this part is explained in the README.md
            if "Header" in X_out.columns:
                header_str = X_out["Header"].astype(str).str.strip()
                X_out["has_valid_header"] = header_str.str.contains(r"%PDF-1\.[0-7]", regex=True, na=False).astype(int)
                X_out = X_out.drop(columns=["Header"])

            # convert any non-numeric column to lowercase and remove unnecesary spaces, ignore parenthesis, etc.

            # bool_map = {"yes": 1.0, "no": 0.0, "true": 1.0, "false": 0.0}

            # Map to the strings "1"/"0", not floats: .str.replace() below only works on text,
            # so floats were turned into NaN. "unclear" stays NaN on purpose (imputed in Phase 3).
            bool_map = {"yes": "1", "no": "0", "true": "1", "false": "0"}

            for col in X_out.columns:
                if not pd.api.types.is_numeric_dtype(X_out[col]):
                    cleaned = (
                        X_out[col]
                        .astype(str)
                        .str.strip()
                        .str.lower()
                        .replace(bool_map)
                        .str.replace(r"\(.*\)", "", regex=True)
                    )
                    X_out[col] = pd.to_numeric(cleaned, errors="coerce")
        # change True/False in 1/0
        elif mode == "web_tracker":  # domain 1
            for col in X_out.columns:
                if pd.api.types.is_bool_dtype(X_out[col]):
                    X_out[col] = X_out[col].astype(int)

        return X_out

    def process(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series, Dict[str, Any]]:
        """Prepare a dataset for subsequent feature engineering.

        Encodes binary labels, separates identifiers, removes
        leakage-prone columns, and cleans redundant or invalid data.

        Returns:
            Cleaned features, labels, sample IDs, and an audit report.
        """
        target_col = self.cfg["target_col"]
        id_col = self.cfg.get("id_col")
        leakage_cols = [c for c in self.cfg.get("leakage_cols", []) if c in df.columns]

        # modify target so it's binary
        pos_set = {str(v).strip().lower() for v in self.cfg["positive_labels"]}
        y = df[target_col].astype(str).str.strip().str.lower().isin(pos_set).astype(int)

        # remove from X identifiers (we will use them in phase 5)
        sample_ids = df[id_col].copy() if (id_col and id_col in df.columns) else pd.Series(df.index, index=df.index)

        # create characteristic matrix removing target, ID and leakage
        cols_to_drop = [c for c in [target_col, id_col] + leakage_cols if c and c in df.columns]
        X = df.drop(columns=cols_to_drop).copy()

        X = self._apply_domain_coercion(X)

        # remove NaN, duplicates, etc.
        inf_count = int(np.isinf(X.select_dtypes(include=[np.number])).sum().sum())
        X = X.replace([np.inf, -np.inf], np.nan)

        full_temp = X.copy()
        full_temp["__y__"] = y
        full_temp["__id__"] = sample_ids
        before_dedup = len(full_temp)
        full_temp = full_temp.dropna(how="all").drop_duplicates(subset=X.columns.tolist())
        duplicates_removed = int(before_dedup - len(full_temp))

        y_clean = full_temp["__y__"].astype(int).reset_index(drop=True)
        ids_clean = full_temp["__id__"].reset_index(drop=True)
        X_clean = full_temp.drop(columns=["__y__", "__id__"]).reset_index(drop=True)

        # remove constant columns
        nunique = X_clean.nunique(dropna=True)
        constant_cols = nunique[nunique <= 1].index.tolist()
        X_clean = X_clean.drop(columns=constant_cols)

        # dispersion audit (>99% zeros) and nulls following coercion
        num_cols = X_clean.select_dtypes(include=[np.number]).columns
        zero_pct = (X_clean[num_cols] == 0).mean() * 100
        sparse_cols_count = int((zero_pct > 99).sum())

        audit_report = {
            "domain": self.title,
            "source_type": self.cfg.get("source_type"),
            "raw_shape": df.shape,
            "clean_shape": X_clean.shape,
            "dropped_leakage_cols": leakage_cols,
            "id_col_preserved": id_col,
            "infinites_replaced": inf_count,
            "duplicates_removed": duplicates_removed,
            "constant_cols_removed": len(constant_cols),
            "post_coercion_nulls": int(X_clean.isna().sum().sum()),
            "highly_sparse_features_gt99pct": sparse_cols_count,
            "class_distribution": {
                "benign_0": int((y_clean == 0).sum()),
                "malicious_or_tracker_1": int((y_clean == 1).sum()),
                "positive_rate_pct": round(float(y_clean.mean() * 100), 2),
            },
        }
        return X_clean, y_clean, ids_clean, audit_report
