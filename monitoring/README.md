# Batch Monitoring Prototype

`batch_monitor.py` summarises input quality and anomaly flag rates for a scored batch.

It compares the observed batch flag rate with the documented 3.09% internal chronological validation rate. This is a screening comparison only. It is **not** a statistical drift detector, model performance monitor or production alerting system.

The tool deliberately reports that reference feature distributions, verified outcomes and continuous production telemetry are unavailable. Do not label the output as proof of drift or model degradation.
