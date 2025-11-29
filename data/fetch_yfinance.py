"""Download example dataset using yfinance (run locally where internet is available)."""
import yfinance as yf
import pandas as pd
symbols = ['AAPL']  # modify as needed
df = yf.download(symbols, start='2018-01-01', end='2024-01-01')['Close']
df = df.reset_index().rename(columns={'Date':'ds', 'AAPL':'target'})
df.to_csv('data/real_dataset.csv', index=False)
print('Saved data/real_dataset.csv')
