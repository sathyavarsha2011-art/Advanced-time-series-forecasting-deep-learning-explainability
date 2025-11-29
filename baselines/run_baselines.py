#!/usr/bin/env python3
import argparse, os, pandas as pd, numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
warnings.filterwarnings('ignore')

def sarima_grid_search(series, p_vals=[0,1], d_vals=[0,1], q_vals=[0,1], seasonal=(0,0,0,0)):
    best = None
    best_aic = 1e12
    for p in p_vals:
        for d in d_vals:
            for q in q_vals:
                try:
                    model = SARIMAX(series, order=(p,d,q), seasonal_order=seasonal, enforce_stationarity=False, enforce_invertibility=False)
                    res = model.fit(disp=False)
                    if res.aic < best_aic:
                        best_aic = res.aic
                        best = res
                except Exception:
                    continue
    return best

def prophet_forecast(df, horizon):
    try:
        from prophet import Prophet
    except Exception:
        print('Prophet not installed; skipping Prophet baseline. To enable, pip install prophet.')
        return None
    m = Prophet()
    m.fit(df.rename(columns={'ds':'ds','y':'y'}))
    future = m.make_future_dataframe(periods=horizon, freq='D')
    fc = m.predict(future)
    return fc['yhat'].iloc[-horizon:].values

def main(args):
    df = pd.read_csv(args.data, parse_dates=['ds'])
    target = df['target']
    train = target[:-args.horizon]
    print('Running SARIMA grid-search (small grid) ...')
    sarima = sarima_grid_search(train, p_vals=[0,1,2], d_vals=[0,1], q_vals=[0,1])
    if sarima is not None:
        sarima_fc = sarima.get_forecast(steps=args.horizon).predicted_mean
        pd.Series(sarima_fc).to_csv(os.path.join(args.output, 'sarima_pred.csv'), index=False, header=False)
        print('Saved SARIMA predictions.')
    else:
        print('SARIMA failed.')
    try:
        prophet_pred = prophet_forecast(df[['ds','target']].rename(columns={'target':'y'}), args.horizon)
        if prophet_pred is not None:
            pd.Series(prophet_pred).to_csv(os.path.join(args.output, 'prophet_pred.csv'), index=False, header=False)
            print('Saved Prophet predictions.')
    except Exception as e:
        print('Prophet baseline error:', e)

if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--output', default='outputs/baselines')
    p.add_argument('--horizon', type=int, default=7)
    args=p.parse_args()
    os.makedirs(args.output, exist_ok=True)
    main(args)
