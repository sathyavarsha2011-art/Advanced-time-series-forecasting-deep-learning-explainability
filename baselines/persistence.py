#!/usr/bin/env python3
"""Persistence baseline: predict that each future step equals the last observed value.
Saves predictions for a horizon specified as argument.
"""
import pandas as pd, argparse, os

def run(data_path, horizon, out_dir):
    df = pd.read_csv(data_path, parse_dates=['ds'])
    last_values = df['target'].values[-1]
    preds = [last_values] * horizon
    os.makedirs(out_dir, exist_ok=True)
    pd.Series(preds).to_csv(os.path.join(out_dir, 'persistence_pred.csv'), index=False, header=False)
    print('Saved persistence baseline to', out_dir)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--horizon', type=int, default=7)
    p.add_argument('--out', default='outputs/baselines')
    args = p.parse_args()
    run(args.data, args.horizon, args.out)
