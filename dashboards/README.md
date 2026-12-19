# Module 5 Streamlit Dashboard

## Run locally
From the repository root:

```bash
python -m pip install -r dashboards/requirements.txt
python -m streamlit run dashboards/app.py
```

The app expects `models/isolation_forest_tax_risk.joblib` at the repository root.

## Deploy to Streamlit Community Cloud
1. Push the repository to GitHub.
2. In Streamlit Community Cloud, create an app from the repository.
3. Set the app file path to `dashboards/app.py`.
4. Set the dependency file to `dashboards/requirements.txt` if the deployment interface offers that setting.
5. Deploy and test the public URL in a private/incognito browser.

## Input schema for transaction scoring
CSV columns required: `Quantity`, `Price`, `InvoiceLineCount`, `InvoiceTotalQuantity`, `InvoiceTotalValue`, `InvoiceDate`.
The scoring point assumes invoice-level totals are available after invoice completion.

## Responsible use
This is an independent academic prototype using UK retail transaction data. Do not upload confidential taxpayer or personal data. An anomaly flag is a human-review signal only, not evidence of fraud, tax evasion, VAT liability or non-compliance.
