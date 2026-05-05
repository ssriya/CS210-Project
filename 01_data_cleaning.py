
import pandas as pd
import numpy as np
import os

DATA_DIR     = os.path.join(os.path.dirname(__file__), '..', 'data')
WATER_IN     = os.path.join(DATA_DIR, 'Result.csv')
HOUSING_IN   = os.path.join(DATA_DIR, 'housing_zillow.csv')
WATER_OUT    = os.path.join(DATA_DIR, 'water_clean.csv')
HOUSING_OUT  = os.path.join(DATA_DIR, 'housing_clean.csv')

#  variables mapped to EPA characteristic names
FEATURE_MAP = {
    'Lead':          'lead',
    'Acidity, (H+)': 'ph_acidity',   # pH proxy — H+ ion concentration
    'PFOA ion':      'pfoa',
}

# Pesticide compounds aggregated into one index (per proposal: "pesticides")
PESTICIDE_COMPOUNDS = ['Atrazine', 'Chlorpyrifos', 'Carbofuran', 'Metolachlor']


def clean_water(path):
    print("[1/2] Loading water quality data...")
    df = pd.read_csv(path, low_memory=False)
    print(f"      Raw records: {len(df):,}")

    nj = df[df['Location_StatePostalCode'] == 'NJ'].copy()
    nj = nj[nj['Location_CountyName'].notna()]
    nj = nj[nj['Location_CountyName'] != 'Unspecified']

    nj['year'] = pd.to_datetime(nj['Activity_StartDate'], errors='coerce').dt.year
    nj['Result_Measure'] = pd.to_numeric(nj['Result_Measure'], errors='coerce')
    nj = nj.dropna(subset=['year', 'Result_Measure'])
    nj['year'] = nj['year'].astype(int)
    nj = nj[nj['Result_Measure'] >= 0]

    rows = []

    # Standard features
    for raw_name, clean_name in FEATURE_MAP.items():
        sub = nj[nj['Result_Characteristic'] == raw_name][
            ['Location_CountyName', 'year', 'Result_Measure']].copy()
        sub.columns = ['county', 'year', 'value']
        sub['feature'] = clean_name
        # Remove outliers (3x IQR fence)
        q1, q3 = sub['value'].quantile([0.25, 0.75])
        sub = sub[sub['value'] <= q3 + 3 * (q3 - q1)]
        rows.append(sub)

    # Pesticide index — average across all compounds per county-year
    pest = nj[nj['Result_Characteristic'].isin(PESTICIDE_COMPOUNDS)][
        ['Location_CountyName', 'year', 'Result_Measure']].copy()
    pest.columns = ['county', 'year', 'value']
    pest['feature'] = 'pesticide_index'
    q1, q3 = pest['value'].quantile([0.25, 0.75])
    pest = pest[pest['value'] <= q3 + 3 * (q3 - q1)]
    rows.append(pest)

    out = pd.concat(rows, ignore_index=True)
    print(f"      Features: {sorted(out['feature'].unique())}")
    print(f"      NJ counties: {out['county'].nunique()}")
    print(f"      Year range: {out['year'].min()} - {out['year'].max()}")
    return out


def clean_housing(path):
    """
    Loads Zillow ZHVI county-level data.
    Home values are REAL observed median home values from Zillow — not predicted.
    Monthly values are averaged to produce one annual figure per county.
    """
    print("[2/2] Loading housing data (Zillow ZHVI — real observed home values)...")
    df = pd.read_csv(path)
    nj = df[df['State'] == 'NJ'].copy()
    print(f"      NJ counties: {len(nj)}")

    # Date columns are formatted M/DD/YYYY in this file
    date_cols = [c for c in nj.columns if '/' in c]
    long = nj[['RegionName'] + date_cols].melt(
        id_vars='RegionName', var_name='date', value_name='home_value')
    long['year'] = pd.to_datetime(long['date'], format='%m/%d/%Y').dt.year
    long = long.dropna(subset=['home_value'])

    # Average monthly values → annual median home value per county
    annual = long.groupby(['RegionName', 'year'])['home_value'].mean().reset_index()
    annual.columns = ['county', 'year', 'home_value']
    annual['home_value'] = annual['home_value'].round(2)

    print(f"      County-year observations: {len(annual):,}")
    print(f"      Year range: {annual['year'].min()} - {annual['year'].max()}")
    return annual


def main():
    water = clean_water(WATER_IN)
    housing = clean_housing(HOUSING_IN)
    water.to_csv(WATER_OUT, index=False)
    housing.to_csv(HOUSING_OUT, index=False)
    print(f"\nSaved: {WATER_OUT}")
    print(f"Saved: {HOUSING_OUT}")
    print("\n[Step 1 complete] -> Run 02_feature_engineering.py")


if __name__ == '__main__':
    main()
