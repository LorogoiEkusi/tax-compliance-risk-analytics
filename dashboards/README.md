# Module 5 Streamlit Dashboard

## Run locally
From the repository root:

```bash
python -m pip install -r dashboard/requirements.txt
python -m streamlit run dashboard/app.py
```

The app expects `models/isolation_forest_tax_risk.joblib` at the repository root.

## Deploy to Streamlit Community Cloud
1. Push this repository to GitHub.
2. In Streamlit Community Cloud, create an app from the repository.
3. Set the app file path to `dashboard/app.py`.
4. Set the dependency file to `dashboard/requirements.txt` if the deployment interface offers that setting. Otherwise copy these dependencies into the root `requirements.txt` or use a root requirements file dedicated to deployment.
5. Deploy and test the public URL in a private/incognito browser.

## Input schema for transaction scoring
CSV columns required: `Quantity`, `Price`, `InvoiceLineCount`, `InvoiceTotalQuantity`, `InvoiceTotalValue`, `InvoiceDate`.
The scoring point assumes invoice-level totals are available after invoice completion.

## Responsible use
This is an independent academic prototype using UK retail transaction data. Do not upload confidential taxpayer or personal data. An anomaly flag is a human-review signal only, not evidence of fraud, tax evasion, VAT liability or non-compliance.
