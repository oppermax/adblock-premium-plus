
# adblock-premium-plus

~~The broad idea: Classify network data of ads and trackers using machine learning with the potential result of a plugin that can be run in a browser.~~

Updated idea: Develop a simple tool that 

1) Classifies a given url into **ad** or **not ad** and outputs the decision to the browser to **block ads**.
2) Decides if a given PDF file is **malware** and produces an **alert**.

Refer to Plan.pdf to see the proto-pipeline architecture.

  --> Common steps are Dataset input, preprocessing: outliers removal,formatting...
  
  --> Finding the best model step: outputs % of accuracy, set of 4-5 models is fine.
  
  --> Some processing steps should be separated due to differences in the datasets.
  
  --> Final output to be decided, it should have a company purpose and also show charts, graphs...


The issue: Classic ad blockers use static data to differentiate ads from "normal" traffic. Employing a behavioral approach may improve reliability.

## Project phases and requirements

The project must implement one reusable cyber-intelligence pipeline for both domains:

**Requirements -> Collection -> Processing -> Analysis -> Production and Dissemination -> Feedback**

### Phase 1 - Intelligence requirements and domain selection

    - Select two genuinely different cybersecurity domains and one public or approved dataset for each.
    - Justify each domain and dataset choice in 2-3 sentences.
    - Define the intelligence consumer for each domain (for example, a SOC analyst, incident responder, CISO, or security engineer).
    - Define the question each domain must answer and whether it operates at the tactical, operational, or strategic level.

In the notebook 01_requirements_and_domain.ipynb you can find some text about this.

### Phase 2 - Collection and processing (EDA)

    - Document each dataset's provenance, collection or capture methodology, labeling process, limitations, and biases.
    - Load and inspect both datasets using pandas or an equivalent library.
    - Report rows, columns, variable types, missing values, duplicates, infinite values, class balance, and other relevant quality issues.
    - Perform descriptive statistics, cleaning, encoding or normalization where needed, and meaningful seaborn or matplotlib visualizations.
    - Implement reusable processing code shared by both domains whenever possible.


Notebook 02_0_preliminary.ipynb has some manual exploration of each data set to understand them properly.

After that, the phase was developed in the following files:

* **configs/domains.yaml:** Configuration data of each domain.
* **src/data_processor.py:** Implements the class that cleans the data and produces the output for Phase 3.
* **src/visualizer.py**: Class that generates graphs and tables about both domains.
* **notebooks/02_1_processing_and_collection.ipynb:** Where both classes are used.

### Phase 3 - Data preparation and feature engineering

- Select or engineer relevant features for each domain.
- Create training, validation, and test splits without data leakage.
- Apply suitable transformations, including encoding, scaling, and class balancing where applicable.
- Document which preparation steps are shared and which are domain-specific, and explain why.

**Status: done** - `notebooks/03_data_preparation.ipynb`, code in `src/feature_engineering.py`, settings in the `preparation:` block of `configs/domains.yaml`. Splits saved in `data/processed/`.

### Phase 4 - Analysis and machine-learning modeling

- Train at least two suitable machine-learning algorithms for each domain.
- Evaluate models with appropriate metrics, such as accuracy, precision, recall, F1, AUC, and false-positive rate.
- Account for the operational cost of errors in each domain.
- Compare the models and justify the selected model for each domain.
- Include interpretability, such as confusion matrices, feature importance, SHAP, or a similar method.

**Status: done** - `notebooks/04_modeling_and_evaluation.ipynb`, code in `src/modeling.py`, settings in the `modeling:` block. Four models per domain (logistic regression, random forest, HistGradientBoosting, KNN), cost-based thresholds, SHAP + permutation importance, everything tracked in MLflow (`mlflow ui --backend-store-uri sqlite:///mlflow.db`). Selected models in `outputs/models/<domain_id>/` for Phase 5.

Registered MLflow models expose class probabilities through the pyfunc interface. To reproduce the cost-based predictions, load the specific model version and apply its stored threshold to the positive-class probability:

```python
import mlflow.pyfunc

model = mlflow.pyfunc.load_model("models:/<domain_id>_classifier/<version>")
probabilities = model.predict(X)
predictions = (probabilities[:, 1] >= model.metadata.metadata["threshold"]).astype(int)
```

The columns are ordered as classes 0 (benign), 1 (threat). The sklearn flavor's `predict()` still uses its default decision rule.

### Phase 5 - Intelligence production and dissemination

- Produce at least one actionable intelligence product for each domain.
- Possible products include IOCs or detection rules, MITRE ATT&CK mappings, alerts or threat reports, and machine-readable JSON or STIX 2.1 objects.
- State the intended consumer, confidence level, uncertainty, and known limitations of every product.
- Describe how the product would be delivered, such as through a SIEM, dashboard, ticketing system, browser extension, or report.
- Define how analyst feedback supports threshold tuning, retraining, or other pipeline improvements.

**Status: done** - `notebooks/05_production_and_dissemination.ipynb`, code in `src/intel_products.py` (alerts, ATT&CK mapping, STIX 2.1, blocklist, report) and `src/feedback.py` (verdicts, allowlist, threshold re-tuning, PSI drift, retraining trigger). Products are written to `outputs/intel/`. Fake SOC dashboard: `streamlit run app/soc_dashboard.py` (from the project root).

### Phase 6 - Cross-domain comparison, conclusions, and recommendations

- Compare which pipeline stages are reusable and which require domain-specific adaptations.
- Explain differences in data quality, class imbalance, feature types, and model performance.
- Summarize the main findings and discuss real-world deployment constraints, including latency, concept drift, adversarial evasion, and privacy.
- Describe the limitations of the pipeline and datasets and propose practical future work.

**Status: done** - `notebooks/06_cross_domain_conclusions.ipynb` (reuse vs adaptation table, data and results comparison against simple rules, latency, deployment constraints, findings, limitations, future work).

### Phase 7 - Presentation and documentation

- Submit end-to-end code, plots, explanatory comments, a short written report, and a PDF presentation.
- Organize the code as a clear, modular, reusable pipeline that runs for both domains.
- Include a clear pipeline diagram and readable, labeled visualizations.
- Make the work reproducible by setting random seeds and documenting library versions.
- Present the results for both domains; criteria covered for only one domain receive limited credit.

Datasets we are using:

~~https://zenodo.org/records/10673857~~

https://huggingface.co/datasets/olafuraron/tracker-radar-ml/blob/main/README.md

## Dataset1

- **Name:** Tracker Radar ML
- **Author:** olafuraron (based on DuckDuckGo Tracker Radar)
- **Source:** https://huggingface.co/datasets/olafuraron/tracker-radar-ml
- **License:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- **Local path:** `data/raw/dataset_us_train.parquet`
- **Modifications:** None.

## Dataset2

- **Name:** CIC-Evasive-PDFMal2022
- **Author:** Canadian Institute for Cybersecurity (CIC), University of New Brunswick
- **Source:** https://www.unb.ca/cic/datasets/pdfmal-2022.html
- **Local path:** `data/raw/PDFMalware2022.parquet`
- **Content:** 10,023 PDF files described by 33 columns of static features (file name, header, structure counts, etc.) plus the `Class` label.
- **Class balance (raw):** 5,555 `Malicious` / 4,468 `Benign`.
- **Processing:** `Header` is converted to `has_valid_header`, `FileName` is kept only as a sample ID, and the remaining columns are coerced to numeric (see `src/data_processor.py` and `configs/domains.yaml`).
- **Modifications:** None to the raw file (converted to parquet).

## Development, CI/CD and dependencies

### Local setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt   # runtime + dev tools (pytest, ruff, pyarrow)
ruff check .                          # lint (add --fix to autofix)
ruff format src tests                 # format
pytest -v                             # tests
pytest -m "not data"                  # skip the real-dataset checks
```

Tool settings live in `pyproject.toml` (notebooks are excluded from linting).

### Tests

- `tests/test_data_processor.py`: unit tests for `DataProcessor` on small synthetic data.
- `tests/test_datasets.py`: data-quality checks on the committed parquet files (schema, binary target, class balance, null rate after processing) and on `configs/domains.yaml`. Thresholds are set slightly outside today's observed values; `python scripts/thresholds.py` prints the current numbers. Update them deliberately when the data changes.
- The Tracker Radar dataset is downloaded from HuggingFace and is not checked in CI to avoid network flakiness.

### GitHub Actions

`.github/workflows/ci.yml` runs on pushes to `main` and on every pull request:

| Job | What it does |
| --- | --- |
| `lint` | `ruff check .` and `ruff format --check src tests` |
| `test` | `pytest` on Python 3.10 and 3.12 (one job per version) |
| `model-gate` | retrains both domains (seeded, ~1 min) and fails if PR-AUC, recall or cost/1k regress against the committed champion (`outputs/models/*/selected_model_meta.json`) |
| `notebooks` | validates that the `.ipynb` files are well-formed (does not execute them) |

### Model lifecycle (maintain, repair, monitor)

Logic lives in `scripts/ml_lifecycle.py`; thresholds are constants at the top of that file.

| Workflow | Trigger | What it does |
| --- | --- | --- |
| `ci.yml` -> `model-gate` | push / PR | **Maintain/repair:** blocks changes that make the model worse |
| `monitor.yml` | daily, on model changes, manual | **Monitor:** re-evaluates the champion on a fresh retrain, computes PSI drift per feature (`src/feedback.py`) and the feedback-label count, and publishes everything as a status page (`status.md`) on GitHub Pages. If a retrain is needed it opens a `model-drift` issue |

Live status page: https://oppermax.github.io/adblock-premium-plus/ (one-time: Settings -> Pages -> Source: *GitHub Actions*). Without production data, drift compares against the held-out split; pass `--current <parquet>` (or the `current_data` dispatch input) to check fresh data. Retraining is manual for now (`notebooks/04_modeling_and_evaluation.ipynb`); promote by committing the new `outputs/models/` files, which the model gate then uses as the baseline.

### Deployment

The selected models are served by a FastAPI app (`serve/app.py`) packaged by the `Dockerfile` (runtime deps only: `requirements-serve.txt`).

```bash
docker build -t abpp . && docker run -p 7860:7860 abpp      # or: uvicorn serve.app:app --port 7860
curl -X POST localhost:7860/predict/pdf -H 'content-type: application/json' -d '{"instances":[{"PdfSize": 100}]}'
```

Endpoints: `GET /health`, `GET /models/{tracker|pdf}`, `POST /predict/{tracker|pdf}` (interactive docs at `/docs`). Missing features are imputed, the Phase 4 threshold is applied server-side, and the model's SHA-256 is verified at startup.

This is a proof of concept: the container runs locally, it is not hosted anywhere. The `container` job in `ci.yml` builds the image and calls `/health` and `/predict/pdf` on every PR.

### Dependency handling

- `requirements.txt` holds runtime dependencies and `requirements-dev.txt` adds the dev tools. Both use bounded ranges (for example `ruff>=0.17,<0.18`) so a new major release cannot break CI unannounced.
- A lower bound should be a version that is actually known to work, and it must be installable on every Python version in the CI matrix.
- Dependabot (`.github/dependabot.yml`) checks pip and GitHub Actions monthly and groups all updates of each ecosystem into a single PR. It only opens a PR when a release no longer fits the range. Merge it only if CI is green on all Python versions.
