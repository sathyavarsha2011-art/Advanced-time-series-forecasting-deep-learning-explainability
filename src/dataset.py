import pandas as pd, numpy as np
import torch
from torch.utils.data import Dataset

class TimeSeriesDataset(Dataset):
    def __init__(self, df, input_window=30, horizon=7, target_col='target', covariates=None):
        self.df = df.reset_index(drop=True)
        self.input_window = input_window
        self.horizon = horizon
        self.target_col = target_col
        self.covariates = covariates or []
        self.cols = [target_col] + self.covariates
        self.data = self.df[self.cols].values.astype('float32')

    def __len__(self):
        return len(self.data) - self.input_window - self.horizon + 1

    def __getitem__(self, idx):
        x = self.data[idx: idx + self.input_window]
        y = self.data[idx + self.input_window: idx + self.input_window + self.horizon, 0]
        return torch.from_numpy(x), torch.from_numpy(y)
