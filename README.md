# CS7641 Supervised Learning Report Code

This repository contains reproducible code to run the four required supervised learning algorithms on two datasets:
Hotel Booking Demand and US Accidents. It follows the Fall 2025 prompt requirements.

## Quick start

1. Create and activate a virtual environment.
2. Install requirements.
3. Run the experiments using the provided scripts or the CLI.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Example hotel run in Standard mode:
```bash
python -m src.main --dataset hotel --compute_mode standard --out_dir results/hotel_standard
```

Example US Accidents run in Fast mode:
```bash
python -m src.main --dataset us_accidents --compute_mode fast --out_dir results/us_fast
```

## Datasets

The code expects CSVs at these default paths. You can override with CLI flags.
- Hotel: /mnt/data/hotel_bookings.csv
- US Accidents: /mnt/data/US_Accidents_1M_sample.csv

## Outputs

The code writes the following into `--out_dir`:
- Figures: learning curves, model-complexity curves, ROC and PR curves, confusion matrices, calibration plots where applicable.
- Tables: metrics per model, runtime CSV with fit and predict wall-clock times and peak RAM.
- Logs: JSON summaries of configuration and data row counts.

## Reproducibility

- All random seeds are fixed by default.
- Preprocessing uses a single pipeline across models: imputation, scaling for numerics, frequency encoding for categoricals inside CV, float32 features and weights.
- One held-out test split is used exactly once at the end; tuning happens on train only.

## License

For course use. No warranty.
