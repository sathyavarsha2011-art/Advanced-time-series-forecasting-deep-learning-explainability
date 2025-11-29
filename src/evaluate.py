#!/usr/bin/env python3
import argparse, os, pandas as pd, numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt

def per_horizon(y_true, y_pred):
    records = []
    for h in range(len(y_true)):
        yt = y_true[h]
        yp = y_pred[h]
        mae = mean_absolute_error([yt],[yp])
        rmse = mean_squared_error([yt],[yp], squared=False)
        mape = abs((yt-yp)/(yt+1e-9))*100
        records.append((h+1, mae, rmse, mape))
    return records

def main(args):
    os.makedirs(args.out, exist_ok=True)
    truth = pd.read_csv(args.truth, header=None).squeeze().values
    models = {}
    for f in args.preds:
        name = os.path.splitext(os.path.basename(f))[0]
        models[name] = pd.read_csv(f, header=None).squeeze().values
    rows = []
    for name, pred in models.items():
        recs = per_horizon(truth, pred)
        for step, mae, rmse, mape in recs:
            rows.append({'model':name, 'horizon':step, 'MAE':mae, 'RMSE':rmse, 'MAPE':mape})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, 'per_horizon_metrics.csv'), index=False)
    for metric in ['MAE','RMSE','MAPE']:
        plt.figure()
        for name in df['model'].unique():
            sub = df[df['model']==name]
            plt.plot(sub['horizon'], sub[metric], marker='o', label=name)
        plt.xlabel('Horizon step')
        plt.ylabel(metric)
        plt.title(f'Per-horizon {metric} comparison')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(args.out, f'per_horizon_{metric}.png'))
        plt.close()
    print('Evaluation complete. Outputs saved to', args.out)

if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--preds', nargs='+', required=True)
    p.add_argument('--truth', required=True)
    p.add_argument('--out', default='outputs/eval')
    args=p.parse_args()
    main(args)
