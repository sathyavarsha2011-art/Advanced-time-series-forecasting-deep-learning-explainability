# Advanced Time Series Forecasting - Improved (Executable)

This repo contains a Transformer model and baseline implementations. See REPORT.md for results after running the pipeline.

Quick demo (run locally):
1. python src/train.py --config configs/transformer_config.yaml --data data/real_dataset.csv --epochs 5 --out outputs/transformer
2. python baselines/run_baselines.py --data data/real_dataset.csv --output outputs/baselines --horizon 7
3. python src/evaluate.py --preds outputs/baselines/sarima_pred.csv outputs/transformer/transformer_pred.csv --truth outputs/transformer/transformer_truth.csv --out outputs/eval


Additional commands:

# EDA
python src/eda.py

# Persistence baseline
python baselines/persistence.py --data data/real_dataset.csv --horizon 7 --out outputs/baselines
