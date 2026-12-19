from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "Quantity", "Price", "InvoiceLineCount",
    "InvoiceTotalQuantity", "InvoiceTotalValue", "InvoiceDate"
]
NUMERIC_COLUMNS = [
    "Quantity", "Price", "InvoiceLineCount",
    "InvoiceTotalQuantity", "InvoiceTotalValue"
]
VALIDATION_FLAG_RATE = 0.0309  # Internal chronological validation benchmark, not a target or guarantee.

@dataclass
class BatchMonitoringResult:
    rows_received: int
    missing_required_cells: int
    invalid_date_rows: int
    invalid_numeric_rows: int
    zero_or_negative_price_rows: int
    negative_quantity_rows: int
    flagged_rows: int
    observed_flag_rate: float
    validation_benchmark_flag_rate: float
    absolute_flag_rate_difference: float
    status: str
    limitations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

def monitor_batch(raw: pd.DataFrame, scored: pd.DataFrame) -> BatchMonitoringResult:
    """Summarise input quality and scored-batch behaviour.

    This is batch-level operational monitoring, not statistical drift detection.
    The benchmark is the documented 3.09% internal validation flag rate.
    """
    absent = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if absent:
        raise ValueError(f"Missing required columns: {', '.join(absent)}")
    if len(raw) != len(scored):
        raise ValueError("Raw and scored data must contain the same number of rows.")

    rows = len(raw)
    missing = int(raw[REQUIRED_COLUMNS].isna().sum().sum())
    parsed_dates = pd.to_datetime(raw["InvoiceDate"], errors="coerce")
    invalid_dates = int(parsed_dates.isna().sum())
    numeric = raw[NUMERIC_COLUMNS].apply(pd.to_numeric, errors="coerce")
    invalid_numeric = int(numeric.isna().sum().sum())
    zero_negative_price = int((numeric["Price"] <= 0).fillna(False).sum())
    negative_quantity = int((numeric["Quantity"] < 0).fillna(False).sum())

    flagged = int(scored["ReviewFlag"].astype(bool).sum()) if rows else 0
    rate = flagged / rows if rows else 0.0
    difference = abs(rate - VALIDATION_FLAG_RATE)
    status = "NO ROWS" if rows == 0 else ("REVIEW" if difference > 0.02 else "WITHIN SCREENING BAND")
    limitations = [
        "The 3.09% benchmark is the historical internal validation flag rate, not a service-level target or expected rate for every batch.",
        "A difference in flag rate is a screening signal only; it does not establish model drift or degraded model quality.",
        "No reference feature distribution, verified outcomes or continuous production telemetry is available in this academic prototype.",
        "This report does not calculate statistical data drift, concept drift, accuracy, precision, recall or equalized-odds metrics.",
        "Review unusual rates alongside batch size, seasonality, cancellations, returns, input quality and business context."
    ]
    return BatchMonitoringResult(
        rows_received=rows,
        missing_required_cells=missing,
        invalid_date_rows=invalid_dates,
        invalid_numeric_rows=invalid_numeric,
        zero_or_negative_price_rows=zero_negative_price,
        negative_quantity_rows=negative_quantity,
        flagged_rows=flagged,
        observed_flag_rate=rate,
        validation_benchmark_flag_rate=VALIDATION_FLAG_RATE,
        absolute_flag_rate_difference=difference,
        status=status,
        limitations=limitations
    )
