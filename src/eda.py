#!/usr/bin/env python3
"""Exploratory data analysis script.

Generates basic summaries and plots for the dataset in data/real_dataset.csv.
"""
import pandas as pd
import matplotlib.pyplot as plt
import os

df = pd.read_csv('data/real_dataset.csv', parse_dates=['ds'])
os.makedirs('outputs/eda', exist_ok=True)
# Basic summary
summary = df.describe(include='all')
summary.to_csv('outputs/eda/data_summary.csv')

# Missing values
mv = df.isna().sum()
mv.to_csv('outputs/eda/missing_values.csv')

# Plot target series
plt.figure(figsize=(10,3))
plt.plot(df['ds'], df['target'])
plt.xlabel('Date')
plt.ylabel('Target')
plt.title('Target time series')
plt.tight_layout()
plt.savefig('outputs/eda/target_series.png')
plt.close()

# Correlations
corr = df.corr()
corr.to_csv('outputs/eda/correlations.csv')
