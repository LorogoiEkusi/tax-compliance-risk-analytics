# Tax-compliance-risk-analytics

## 1. Project Overview

An academic prototype developed for BAN6800 (MSc Data Analytics). The project explores how transaction analytics and unsupervised machine learning can identify unusual transaction patterns that may warrant further review.

The project uses the public UCI Online Retail II dataset as a proxy for transaction analytics. It is informed by Kenyan tax-administration and revenue-assurance workflows but is not a Kenya Revenue Authority (KRA) system.

## 2. Scope and Limitations

The dataset contains UK retail transactions, not Kenyan tax returns, eTIMS records or verified tax-compliance outcomes.

- Model outputs are anomaly indicators for human review only.
- An anomaly does not establish fraud, tax evasion, VAT liability or legal non-compliance.
- The dataset does not contain verified fraud or non-compliance labels.
- Supervised classification metrics cannot be interpreted as verified predictive performance.
- The dataset does not provide protected demographic attributes for a full fairness assessment.
- The prototype must not make automated tax assessments or enforcement decisions.

No confidential KRA data or taxpayer records are used.

## 3. Dataset

Source: UCI Machine Learning Repository - Online Retail II.

The project examines transaction-level and invoice-level characteristics, including quantity, price, transaction line value, invoice dates, invoice aggregates, cancellations, adjustments and missing customer information.

The original row-level dataset is excluded from Git.

## 4. Repository Structure

- `api/` - FastAPI application
- `data/raw/` - Local source data, excluded from Git
- `data/processed/` - Processed datasets
- `data/data_dictionary/` - Field definitions
- `docs/` - Architecture, governance and project controls
- `models/` - Serialized model artifacts
- `notebooks/` - Data understanding, cleaning, EDA and modelling
- `reports/` - Validation reports and supporting outputs
- `tests/` - Automated tests
- `requirements.txt` - Python dependencies
- `README.md` - Project documentation

## 5. Modelling Approach

Three approaches are explored:

1. Median Absolute Deviation (MAD) statistical baseline
2. Isolation Forest
3. Local Outlier Factor (LOF)

The workflow includes data preparation, invoice-level aggregation, chronological splitting, feature engineering, robust scaling, sensitivity analysis, explainability, counterfactual experiments and descriptive geographic comparisons.

The provisional Isolation Forest configuration uses 200 estimators, maximum sample size of 256 and contamination of 0.03.

Validation results are exploratory. The original later-period test data was accessed during earlier experiments and must not be described as an untouched independent final test set.

MLflow includes retrospective logging of experiments that had already been conducted.

## 6. Model Artifact

The selected validation model and preprocessing scaler are serialized using Joblib:

`models/isolation_forest_tax_risk.joblib`

The artifact contains the trained Isolation Forest, RobustScaler, feature names and model configuration metadata.

## 7. FastAPI Prototype

The FastAPI application provides an interface for submitting transaction summaries and receiving anomaly indicators.

### Start the API

From the project root, activate the virtual environment and run:

```bash
python -m uvicorn api.main:app --reload
```

Local API address: `http://127.0.0.1:8000`

### Available endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health and model availability |
| POST | `/predict` | Transaction anomaly scoring |
| GET | `/docs` | Interactive Swagger documentation |

## 8. API Testing

Automated tests were conducted using FastAPI TestClient.

| Test | Endpoint | Expected status | Actual status | Result |
|---|---|---:|---:|---|
| Health endpoint | `/health` | 200 | 200 | PASS |
| Ordinary transaction | `/predict` | 200 | 200 | PASS |
| Unusual transaction | `/predict` | 200 | 200 | PASS |
| Missing required field | `/predict` | 422 | 422 | PASS |

All four tests passed. Results are recorded in `reports/api_test_results.csv`.

## 9. MLflow Experiment Tracking

MLflow records model configurations and validation metrics for the MAD baseline, Isolation Forest and LOF, including Isolation Forest sensitivity experiments.

Historical experiments were logged retrospectively after they had been conducted.

## 10. Installation and Setup

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment and install dependencies:

```bash
pip install -r requirements.txt
```

Obtain the dataset separately from the UCI Machine Learning Repository and place it in the expected local data directory.

Open the notebooks in sequence, beginning with data understanding, followed by cleaning, exploratory analysis and model development.

## 11. Data Governance and Responsible Use

Do not commit raw row-level data where redistribution is not permitted, customer identifiers, credentials, confidential taxpayer records or internal KRA correspondence.

Publish aggregate outputs only where appropriate. All anomaly indicators require human review. Model explanations do not establish causation or legal wrongdoing.

## 12. Academic Deliverables

- Data understanding and data quality assessment
- Data cleaning and exploratory analysis
- Model development and validation
- Explainability and sensitivity analysis
- Fairness limitations and descriptive group comparisons
- Model Card
- FastAPI prototype and test evidence
- Model Validation Report
- AI Disclosure Form

## 13. Project Status

Data preparation, exploratory analysis, model experiments, explainability work and initial API implementation have been completed.

Remaining work includes final documentation, report consolidation, governance review and final academic submission checks.

The API is an academic prototype, not a production tax-administration service.


## 14. Batch Monitoring Prototype

A batch-level monitoring utility is available in `monitoring/batch_monitor.py`. It reports required-field quality indicators and compares the scored-batch anomaly rate with the documented 3.09% internal validation benchmark. This is a screening comparison only; it is not statistical drift detection or a live production monitoring service. The Streamlit dashboard includes a Monitoring section for non-confidential demonstration CSVs.

## 15. Model Card and Responsible Use

See `docs/MODEL_CARD.md` for intended use, out-of-scope use, data, evaluation, explainability, fairness limitations, human oversight and monitoring recommendations.

## 16. Tests, CI and Container Configuration

- `tests/` contains API and batch-monitoring tests.
- `.github/workflows/ci.yml` defines automated compile and test checks on pushes and pull requests.
- `Dockerfile.api` and `Dockerfile.dashboard` define separate container images.
- `docker-compose.yml` runs the local API and dashboard together.
- `requirements-api.txt` contains the lean API runtime dependencies.

These are repository configurations. They become verified operational evidence only after the workflow runs successfully in GitHub Actions and the containers build and run successfully in a Docker-enabled environment.

See `docs/TECHNICAL_COMPLETION_GUIDE.md` for local test, Docker, GitHub Actions and monitoring instructions.
