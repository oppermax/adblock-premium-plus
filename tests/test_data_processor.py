import numpy as np
import pandas as pd
import pytest

from src.data_processor import DataProcessor

PDF_CFG = {
    "domain_id": "d2",
    "title": "pdf",
    "source_type": "parquet",
    "target_col": "Class",
    "positive_labels": ["Malicious", 1],
    "id_col": "FileName",
    "leakage_cols": [],
    "parser_mode": "pdf_static",
}
TRACKER_CFG = {
    "domain_id": "d1",
    "title": "tracker",
    "source_type": "huggingface",
    "target_col": "label",
    "positive_labels": [1, "1", True],
    "id_col": "domain",
    "leakage_cols": ["label_source"],
    "parser_mode": "web_tracker",
}


def test_pdf_process_cleans_and_encodes():
    df = pd.DataFrame(
        {
            "FileName": ["a", "b", "c", "d"],
            "Header": ["%PDF-1.4", "%PDF-1.7", "garbage", "%PDF-1.4"],
            "pages": ["3", "5", "yes", "3"],
            "size": [1.0, np.inf, 3.0, 1.0],
            "const": [1, 1, 1, 1],
            "Class": ["Malicious", "Benign", "Benign", "Malicious"],
        }
    )
    X, y, ids, audit = DataProcessor(PDF_CFG).process(df)

    assert "Header" in df.columns and "has_valid_header" in X.columns
    assert "Class" not in X.columns and "FileName" not in X.columns
    assert "const" not in X.columns  # constant column removed
    assert audit["infinites_replaced"] == 1
    assert audit["duplicates_removed"] == 1  # row d duplicates row a
    assert len(X) == len(y) == len(ids) == 3
    assert set(y) <= {0, 1}
    assert not np.isinf(X.select_dtypes("number")).any().any()
    assert all(pd.api.types.is_numeric_dtype(X[c]) for c in X.columns)


def test_tracker_process_drops_leakage_and_casts_bools():
    df = pd.DataFrame(
        {
            "domain": ["a.com", "b.com", "c.com"],
            "label": [1, 0, 1],
            "label_source": ["x", "y", "z"],
            "flag": [True, False, False],
            "n": [1, 2, 3],
        }
    )
    X, y, ids, audit = DataProcessor(TRACKER_CFG).process(df)
    assert "label_source" not in X.columns
    assert audit["dropped_leakage_cols"] == ["label_source"]
    assert X["flag"].dtype.kind == "i"
    assert y.tolist() == [1, 0, 1]
    assert ids.tolist() == ["a.com", "b.com", "c.com"]


def test_load_rejects_unknown_source():
    with pytest.raises(ValueError):
        DataProcessor({**PDF_CFG, "source_type": "csv"}).load()
