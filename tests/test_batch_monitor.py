import pandas as pd
from monitoring.batch_monitor import monitor_batch, VALIDATION_FLAG_RATE

def sample():
    raw = pd.DataFrame([{
        "Quantity": 2, "Price": 5.5, "InvoiceLineCount": 1,
        "InvoiceTotalQuantity": 2, "InvoiceTotalValue": 11,
        "InvoiceDate": "2011-04-05 10:30:00"
    },{
        "Quantity": -1, "Price": 0, "InvoiceLineCount": 1,
        "InvoiceTotalQuantity": -1, "InvoiceTotalValue": 0,
        "InvoiceDate": "bad-date"
    }])
    scored = pd.DataFrame({"ReviewFlag": [False, True]})
    return raw, scored

def test_monitor_batch_summary():
    raw, scored = sample()
    result = monitor_batch(raw, scored)
    assert result.rows_received == 2
    assert result.flagged_rows == 1
    assert result.observed_flag_rate == 0.5
    assert result.invalid_date_rows == 1
    assert result.zero_or_negative_price_rows == 1
    assert result.negative_quantity_rows == 1
    assert result.validation_benchmark_flag_rate == VALIDATION_FLAG_RATE
    assert result.status == "REVIEW"

def test_monitor_rejects_missing_columns():
    raw, scored = sample()
    raw = raw.drop(columns=["Price"])
    try:
        monitor_batch(raw, scored)
    except ValueError as exc:
        assert "Price" in str(exc)
    else:
        raise AssertionError("Expected ValueError for missing Price column")
