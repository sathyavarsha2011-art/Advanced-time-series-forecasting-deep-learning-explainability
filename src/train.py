#!/usr/bin/env python3
import argparse, os, yaml
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from src.dataset import TimeSeriesDataset
from src.model import TimeSeriesTransformer

def train_epoch(model, loader, opt, loss_fn, device):
    model.train()
    total = 0.0
    for x,y in loader:
        x,y = x.to(device), y.to(device)
        opt.zero_grad()
        pred = model(x)
        loss = loss_fn(pred, y)
        loss.backward()
        opt.step()
        total += loss.item() * x.size(0)
    return total / len(loader.dataset)

def val_epoch(model, loader, loss_fn, device):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for x,y in loader:
            x,y = x.to(device), y.to(device)
            pred = model(x)
            loss = loss_fn(pred, y)
            total += loss.item() * x.size(0)
    return total / len(loader.dataset)

def run(args):
    cfg = yaml.safe_load(open(args.config))
    df = pd.read_csv(args.data, parse_dates=['ds'])
    n = len(df)
    train_df = df.iloc[:int(0.8*n)]
    val_df = df.iloc[int(0.8*n):int(0.9*n)]
    test_df = df.iloc[int(0.9*n):]
    input_w = args.input_window
    horizon = cfg.get('data',{}).get('horizon', 7)
    covs = [c for c in ['cov1','cov2'] if c in df.columns]
    train_ds = TimeSeriesDataset(train_df, input_window=input_w, horizon=horizon, covariates=covs)
    val_ds = TimeSeriesDataset(val_df, input_window=input_w, horizon=horizon, covariates=covs)
    test_ds = TimeSeriesDataset(test_df, input_window=input_w, horizon=horizon, covariates=covs)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = TimeSeriesTransformer(input_dim=1+len(covs),
                                  d_model=cfg['model']['d_model'],
                                  nhead=cfg['model']['n_heads'],
                                  num_layers=cfg['model']['n_layers'],
                                  out_steps=horizon).to(device)
    opt = optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.L1Loss()
    best_val = float('inf')
    os.makedirs(args.out, exist_ok=True)
    for epoch in range(1, args.epochs+1):
        tr_loss = train_epoch(model, train_loader, opt, loss_fn, device)
        val_loss = val_epoch(model, val_loader, loss_fn, device)
        print(f'Epoch {epoch}: train={tr_loss:.4f} val={val_loss:.4f}')
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), os.path.join(args.out, 'transformer_best.pth'))
    model.load_state_dict(torch.load(os.path.join(args.out, 'transformer_best.pth')))
    model.eval()
    import numpy as np
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)
    preds = []
    truths = []
    with torch.no_grad():
        for x,y in test_loader:
            x = x.to(device)
            p = model(x).cpu().numpy()
            preds.append(p)
            truths.append(y.numpy())
    preds = np.vstack(preds)
    truths = np.vstack(truths)
    pd.Series(preds[0]).to_csv(os.path.join(args.out, 'transformer_pred.csv'), index=False, header=False)
    pd.Series(truths[0]).to_csv(os.path.join(args.out, 'transformer_truth.csv'), index=False, header=False)
    print('Finished training. Predictions saved to', args.out)

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/transformer_config.yaml')
    p.add_argument('--data', default='data/real_dataset.csv')
    p.add_argument('--input_window', type=int, default=30)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--out', default='outputs/transformer')
    args = p.parse_args()
    run(args)
