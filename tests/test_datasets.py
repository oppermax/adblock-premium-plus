"""Data-quality checks on the committed raw datasets and the domain config."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.data_processor import DataProcessor

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/domains.yaml").read_text())
PARQUET_DOMAINS = {k: v for k, v in CONFIG["domains"].items() if v["source_type"] == "parquet"}

pytestmark = pytest.mark.data


def _load(cfg):
    # raw_path is relative to notebooks/, so resolve it from there
    return pd.read_parquet((ROOT / "notebooks" / cfg["raw_path"]).resolve())


@pytest.mark.parametrize("name", CONFIG["domains"])
def test_config_has_required_keys(name):
    cfg = CONFIG["domains"][name]
    for key in ("domain_id", "title", "source_type", "target_col", "positive_labels", "parser_mode"):
        assert key in cfg, f"{name} missing {key}"


@pytest.mark.parametrize("name", PARQUET_DOMAINS)
def test_raw_dataset_schema_and_quality(name):
    cfg = PARQUET_DOMAINS[name]
    df = _load(cfg)
    assert len(df) > 5000
    assert cfg["target_col"] in df.columns
    assert cfg["id_col"] in df.columns
    assert df[cfg["target_col"]].notna().all()
    assert df[cfg["target_col"]].nunique() == 2


@pytest.mark.parametrize("name", PARQUET_DOMAINS)
def test_pipeline_output_on_real_data(name):
    cfg = PARQUET_DOMAINS[name]
    df = _load(cfg)
    X, y, ids, audit = DataProcessor(cfg).process(df)
    assert len(X) == len(y) == len(ids) > 0
    assert cfg["target_col"] not in X.columns
    assert not set(cfg["leakage_cols"]) & set(X.columns)
    assert X.shape[1] > 0
    assert all(pd.api.types.is_numeric_dtype(X[c]) for c in X.columns)
    assert set(y.unique()) == {0, 1}
    # both classes must be reasonably represented
    assert 35 <= audit["class_distribution"]["positive_rate_pct"] <= 75
    # coercion should not wipe out the data
    assert audit["post_coercion_nulls"] / X.size < 0.06
