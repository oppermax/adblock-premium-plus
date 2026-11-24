# Evaluation Criteria Summary

## Project scope

Design, implement, and evaluate one reusable cyber-intelligence pipeline and apply it
to **two genuinely different cybersecurity domains**, using one public or instructor-approved
dataset per domain.

The pipeline must cover the intelligence cycle:

**Requirements → Collection → Processing → Analysis → Production & Dissemination → Feedback**

The same architecture should be reused across both domains, while clearly identifying
which steps are shared and which require domain-specific adaptation.

## Graded criteria

| Criterion | Weight | Excellent performance requires |
|---|---:|---|
| Requirements and domain selection | 5% | Two clearly different and relevant domains; justified dataset choices; well-defined intelligence consumers, questions, and tactical/operational/strategic levels. |
| Collection, processing, and EDA | 15% | Data provenance and collection limitations are explained; both datasets receive comprehensive EDA, cleaning, statistics, class-balance analysis, and clear visualizations; processing code is reusable. |
| Data preparation and feature engineering | 10% | Relevant features are selected or engineered; train/validation/test splits avoid leakage; transformations are appropriate; shared and domain-specific preparation steps are documented. |
| ML analysis and modeling | 15% | At least two suitable algorithms are trained per domain; metrics reflect operational error costs; models are compared and justified; interpretability is included through confusion matrices, feature importance, SHAP, or similar methods. |
| Intelligence production and dissemination | 10% | Each domain produces an actionable intelligence product for its intended consumer, such as IOCs, detection rules, MITRE ATT&CK mappings, threat reports, JSON, or STIX 2.1; confidence, delivery method, limitations, and feedback/retraining are addressed. |
| Cross-domain comparison, conclusions, and recommendations | 15% | The report compares reused and adapted pipeline stages, explains differences in data and model results, discusses real-world deployment constraints and limitations, and proposes practical future work. |
| Presentation and documentation | 30% | Code, plots, comments, written report, and PDF presentation are organized, readable, modular, reproducible, and supported by a clear pipeline diagram. |

## Minimum implementation requirements

- Perform every major stage for **both domains**.
- Load and inspect both datasets with pandas or an equivalent library.
- Report rows, columns, variable types, missing values, duplicates, infinite values,
  class balance, and other relevant quality issues.
- Include descriptive statistics and meaningful seaborn or matplotlib visualizations.
- Reuse processing and pipeline code wherever possible.
- Use suitable data splitting, encoding, scaling, and class-balancing techniques.
- Train at least two machine-learning models for each domain.
- Evaluate with appropriate metrics, such as accuracy, precision, recall, F1,
  AUC, and false-positive rate.
- Produce at least one consumer-oriented intelligence product per domain.
- Include a feedback loop for analyst input, threshold tuning, or retraining.

## Deliverables

1. End-to-end code, plots, and explanatory comments.
2. A short written report covering pipeline design, methods, results, comparison,
   limitations, and future work.
3. A PDF presentation, including a diagram of the pipeline.

## Scoring cautions

- Criteria are evaluated for **both domains**. Covering only one domain limits that
  criterion to the **Insufficient** level.
- Anything not presented or delivered receives **0** for that item.
- The two domains must be meaningfully different; two datasets from the same domain
  are not accepted.
- A model-metrics-only submission is insufficient: the project must turn analytical
  results into actionable intelligence products.
- Reproducibility matters: set random seeds and document library versions.
- Intelligence products should state their confidence level and explain uncertainty.
- Consider deployment constraints such as latency, concept drift, adversarial evasion,
  privacy, and the need for standard formats or frameworks such as MITRE ATT&CK,
  STIX/TAXII, Cyber Kill Chain, or the Diamond Model.

## Additional recommendations

- Use a scikit-learn `Pipeline` or equivalent modular structure.
- Keep one configuration per domain so switching domains requires minimal changes.
- Add interpretable graphics such as confusion matrices and feature-importance plots.
- Automated EDA reports using pandas profiling or ydata profiling are optional.
- Maintain a consistent, professional visual style.
