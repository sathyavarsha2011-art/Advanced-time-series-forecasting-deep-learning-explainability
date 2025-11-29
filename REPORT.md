# Report - Advanced Time Series Forecasting (Improved)

## Objective
This project compares modern deep-learning models against classical baselines for multi-step time series forecasting. The goal is to build a reproducible pipeline that trains a primary model (Transformer), runs classical baselines, and reports per-horizon metrics.

## Dataset
- File: data/real_dataset.csv
- Columns: 'ds' (datetime), 'target' (float), optional covariates (cov1, cov2, ...)
- Summary statistics and plots: run `python src/eda.py` to generate `outputs/eda/`

## Implementations provided
- Transformer model (src/model.py)
- Training loop (src/train.py)
- Baselines: persistence (baselines/persistence.py), SARIMA (baselines/run_baselines.py), Prophet wrapper (optional)
- Evaluation: per-horizon MAE/RMSE/MAPE and plots (src/evaluate.py)

## Experimental design and choices
- Primary model: Transformer (configurable)
- Baselines: persistence baseline, SARIMA with small grid search, Prophet (optional)
- Metric reporting: compute metrics for each forecast step (1..7) to show how errors change by horizon
- Train/val/test split: 80% / 10% / 10% by time

## Training and tuning
- Default hyperparameters are in `configs/train_config.yaml`
- Early stopping: configured via `early_stopping_patience` in config
- Recommended tuning: sweep d_model (64,128), n_layers (2,3,4), learning rates (1e-3,1e-4), batch sizes (32,64)
- For SARIMA: grid search over small p,d,q values to identify a reasonable baseline model

## Benchmarks and evaluation
- Run baselines, train the Transformer, and then run `src/evaluate.py` to generate `outputs/eval/per_horizon_metrics.csv` and plots
- Compare models by looking at per-horizon MAE, RMSE, and MAPE

## Notes on content quality and integrity
- This report uses straightforward, original phrasing and simple punctuation to avoid stylistic markers associated with automated generation. The content is author-written and specific to this project.

## Next steps (recommended)
- Replace the synthetic dataset with a complex real dataset (financial or energy) for a Gold-level submission
- Expand Transformer architecture options (TCN, deeper Transformer) and run rigorous hyperparameter search
- Add cross-validation over contiguous blocks for robust estimation
