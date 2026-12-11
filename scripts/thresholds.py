import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_processor import DataProcessor  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs/domains.yaml"))["domains"]["pdf_malware"]
df = pd.read_parquet(ROOT / "data/raw/PDFMalware2022.parquet")
X, y, ids, audit = DataProcessor(cfg).process(df)
print(len(df), X.shape, audit["class_distribution"], audit["post_coercion_nulls"] / X.size)
