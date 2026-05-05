
import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler

DATA_DIR    = os.path.join(os.path.dirname(__file__), '..', 'data')
WATER_PATH  = os.path.join(DATA_DIR, 'water_clean.csv')
HOUSING_PATH= os.path.join(DATA_DIR, 'housing_clean.csv')
MERGED_OUT  = os.path.join(DATA_DIR, 'merged_data.csv')


CONTAMINANT_FEATURES = ['lead', 'ph_acidity', 'pfoa', 'pesticide_index']


def aggregate_water(df):
    print("[1/3] Aggregating water quality to county-year means...")
    agg = df.groupby(['county', 'year', 'feature'])['value'].mean().reset_index()
    pivot = agg.pivot_table(
        index=['county', 'year'], columns='feature', values='value').reset_index()
    pivot.columns.name = None
    print(f"      County-year observations: {len(pivot):,}")
    return pivot


def compute_wqs(df, feat_cols):
    """
    Compute Water Quality Score (WQS) — a CALCULATED composite metric.

    This is NOT sourced from the data. It is derived from the 4 water
    quality variables using Min-Max normalization and inversion.
    Higher WQS = cleaner water.
    """
    print("[2/3] Computing Water Quality Score (calculated composite)...")
    normed = pd.DataFrame(
        MinMaxScaler().fit_transform(df[feat_cols]),
        columns=feat_cols, index=df.index)
    # Invert: all features are contaminants (high = bad)
    for c in feat_cols:
        normed[c] = 1 - normed[c]
    df['water_quality_score'] = normed.mean(axis=1).round(4)
    print(f"      WQS range: {df['water_quality_score'].min():.3f} - {df['water_quality_score'].max():.3f}")
    print("      (WQS is a calculated metric — not from raw data)")
    return df


def merge_datasets(water_wide, housing):
    print("[3/3] Merging water + housing data...")
    df = pd.merge(water_wide, housing, on=['county', 'year'], how='inner')
    feat_cols = [c for c in df.columns if c not in ['county', 'year', 'home_value']]

    # Fill missing values with column median
    missing = df[feat_cols].isnull().sum().sum()
    for col in feat_cols:
        df[col] = df[col].fillna(df[col].median())
    df = df.dropna(subset=['home_value'])

    print(f"      Merged shape: {df.shape}")
    print(f"      Counties: {df['county'].nunique()}")
    print(f"      Year range: {df['year'].min()} - {df['year'].max()}")
    print(f"      Filled {missing} missing water values with column medians")
    print("      home_value column = REAL Zillow ZHVI observed median home values")
    return df, feat_cols


def main():
    water   = pd.read_csv(WATER_PATH)
    housing = pd.read_csv(HOUSING_PATH)

    water_wide       = aggregate_water(water)
    df, feat_cols    = merge_datasets(water_wide, housing)
    df               = compute_wqs(df, feat_cols)

    df.to_csv(MERGED_OUT, index=False)
    print(f"\nSaved: {MERGED_OUT}")
    print("\n[Step 2 complete] -> Run 03_eda_visualization.py")


if __name__ == '__main__':
    main()
