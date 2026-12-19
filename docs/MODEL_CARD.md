# Model Card â€” Isolation Forest Transaction Anomaly Prototype

**Project:** Predictive Tax Compliance Risk & Revenue Assurance Analytics Platform
**Course:** BAN6800 â€” MSc Data Analytics
**Model:** Isolation Forest
**Artifact:** `models/isolation_forest_tax_risk.joblib`
**Status:** Academic prototype; not approved or validated for operational tax administration.

## Intended use
Identify unusual patterns in completed UK retail transaction records from UCI Online Retail II and provide a prioritisation signal for human review in an academic demonstration.

## Out-of-scope use
The model must not be used to determine tax liability, fraud, tax evasion, legal non-compliance, taxpayer eligibility, audit selection, penalties or other adverse decisions. It is not a KRA system and is not trained on Kenyan taxpayer, VAT-return or eTIMS records.

## Data
UCI Online Retail II contains 1,067,371 transaction lines dated December 2009 to December 2011. It is a UK online-retail dataset, not tax-administration data. The model uses 15 engineered transaction and invoice-level features.

## Model configuration
The selected prototype uses Isolation Forest with 200 estimators, contamination 0.03, max_samples 256 and random_state 42. RobustScaler was fitted on development data only.

## Evaluation
On an internal chronological validation sample of 157,927 transaction lines:
- MAD baseline: 4,901 flags (3.10%).
- Isolation Forest: 4,880 flags (3.09%).
- LOF (35 neighbours): 12,273 flags (7.77%).

The original later-period test data had been explored during earlier experiments and is not described as an untouched independent test set. There are no verified anomaly labels; conventional accuracy, precision, recall, F1 and ROC-AUC are not meaningful.

## Explainability
Global and local SHAP analyses describe feature contributions to model outputs. They do not establish causation, fraud probability or legal wrongdoing. A cancellation example demonstrates that legitimate activity can be flagged.

## Fairness
The available country comparison is descriptive only. Country is not treated as a protected demographic attribute. No protected demographic labels or verified outcomes are available; equalized-odds assessment is not possible.

## Known limitations
- Domain mismatch between UK retail transactions and Kenyan tax administration.
- No verified target labels or adjudicated outcomes.
- Legitimate cancellations, returns, bulk purchases and data-quality issues may be flagged.
- Country groups are highly unequal in size.
- Invoice aggregates imply retrospective scoring after invoice completion.
- No continuous production telemetry or validated drift baseline is available.

## Human oversight
Every flag requires contextual review. Reviewers should check source invoices, cancellations/returns, data quality and supporting evidence. No adverse action should be based on a model output alone.

## Monitoring recommendations
Monitor input completeness, invalid dates/numeric values, flag rates, feature distributions, group-level differences where lawful and meaningful, explanation stability, incidents and reviewer outcomes. Establish reference distributions and verified outcome labels before claiming drift or performance monitoring.

## Versioning and governance
Record model artifact hash, code commit, feature schema, dependency versions and scoring date for any future deployment. Revalidate after any data, feature, model or threshold change.
