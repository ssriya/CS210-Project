

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os

DATA_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style='whitegrid', palette='muted', font_scale=1.05)
plt.rcParams['figure.dpi'] = 130
plt.rcParams['savefig.bbox'] = 'tight'

BLUE   = '#2563EB'
RED    = '#DC2626'
GREEN  = '#16A34A'
ORANGE = '#EA580C'
PURPLE = '#7C3AED'


def save(fig, name):
    fig.savefig(os.path.join(OUTPUT_DIR, name))
    plt.close(fig)
    print(f"  Saved: {name}")


def plot_home_values_over_time(df):
    """Real Zillow ZHVI median home values per county over time."""
    fig, ax = plt.subplots(figsize=(13, 5))
    palette = sns.color_palette('tab20', n_colors=df['county'].nunique())
    for i, (county, grp) in enumerate(df.groupby('county')):
        ax.plot(grp['year'], grp['home_value'] / 1000,
                alpha=0.8, linewidth=1.6,
                label=county.replace(' County', ''), color=palette[i])
    ax.set_title('NJ County Median Home Values Over Time\n(Source: Zillow ZHVI — real observed values)',
                 fontsize=13, fontweight='bold')
    ax.set_xlabel('Year')
    ax.set_ylabel('Median Home Value ($ thousands)')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}K'))
    ax.legend(loc='upper left', fontsize=6.5, ncol=3, framealpha=0.9)
    save(fig, 'plot_01_home_values_over_time.png')


def plot_correlation_heatmap(df):
    feat_cols = [c for c in df.columns if c not in ['county', 'year']]
    corr = df[feat_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f',
                cmap='RdBu_r', center=0, linewidths=0.5,
                annot_kws={'size': 9}, ax=ax)
    ax.set_title('Correlation Matrix: Water Quality Variables vs. Home Value',
                 fontsize=12, fontweight='bold')
    ax.tick_params(axis='x', rotation=45, labelsize=9)
    save(fig, 'plot_02_correlation_heatmap.png')


def plot_scatter_features(df):
    """Scatter of each proposal water variable vs real home value."""
    water_feats = [c for c in df.columns
                   if c not in ['county', 'year', 'home_value', 'water_quality_score']]
    ncols = 2
    nrows = (len(water_feats) + 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, nrows * 4))
    axes = axes.flatten()
    for i, feat in enumerate(water_feats):
        ax = axes[i]
        x = df[feat].fillna(df[feat].median())
        y = df['home_value'] / 1000
        ax.scatter(x, y, alpha=0.45, s=20, color=BLUE, edgecolors='none')
        try:
            m, b = np.polyfit(x, y, 1)
            x_line = np.linspace(x.min(), x.max(), 100)
            ax.plot(x_line, m * x_line + b, color=RED, linewidth=1.8)
        except Exception:
            pass
        corr = x.corr(y)
        label = feat.replace('_', ' ').title()
        ax.set_title(f'{label}  (r = {corr:.3f})', fontsize=10, fontweight='bold')
        ax.set_xlabel('Concentration (mg/L)', fontsize=8)
        ax.set_ylabel('Zillow Median Home Value ($K)\n[real observed]', fontsize=8)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle('Proposal Water Quality Variables vs. Real Home Value — NJ Counties',
                 fontsize=12, fontweight='bold', y=1.01)
    plt.tight_layout()
    save(fig, 'plot_03_scatter_features.png')


def plot_county_avg_home_value(df):
    """Average real Zillow home value per county."""
    avg = df.groupby('county')['home_value'].mean().sort_values(ascending=False) / 1000
    labels = avg.index.str.replace(' County', '')
    colors = [GREEN if i < 3 else (RED if i >= len(avg) - 3 else BLUE) for i in range(len(avg))]
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(labels, avg.values, color=colors, edgecolor='white')
    ax.set_title('Average Real Home Value by NJ County (2000-2024)\n(Source: Zillow ZHVI — observed values averaged over available years)',
                 fontsize=11, fontweight='bold')
    ax.set_ylabel('Average Median Home Value ($ thousands)')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}K'))
    ax.tick_params(axis='x', rotation=45, labelsize=8)
    save(fig, 'plot_04_county_avg_home_value.png')


def plot_proposal_vars_over_time(df):
    """Trend over time for the 3 most data-rich proposal variables."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    vars_ = [('lead', RED, 'Lead (mg/L)'),
             ('pesticide_index', ORANGE, 'Pesticide Index (mg/L)'),
             ('pfoa', PURPLE, 'PFOA (mg/L)')]
    for ax, (col, color, label) in zip(axes, vars_):
        if col not in df.columns:
            ax.set_visible(False)
            continue
        yearly = df.groupby('year')[col].mean()
        ax.plot(yearly.index, yearly.values, color=color,
                linewidth=2.2, marker='o', markersize=5)
        ax.fill_between(yearly.index, yearly.values, alpha=0.12, color=color)
        ax.set_title(f'NJ Mean {label}\nover Time', fontsize=10, fontweight='bold')
        ax.set_xlabel('Year')
        ax.set_ylabel(label)
    fig.suptitle('Proposal Variables: Lead, Pesticide Index, PFOA — NJ Annual Averages\n(Source: EPA/USGS Water Quality Portal)',
                 fontsize=11, fontweight='bold')
    plt.tight_layout()
    save(fig, 'plot_05_proposal_vars_over_time.png')


def plot_lead_heatmap(df):
    pivot = df.pivot_table(index='county', columns='year', values='lead', aggfunc='mean')
    pivot.index = pivot.index.str.replace(' County', '')
    fig, ax = plt.subplots(figsize=(16, 7))
    sns.heatmap(pivot, cmap='YlOrRd', ax=ax, linewidths=0.15,
                cbar_kws={'label': 'Lead Concentration (mg/L)'})
    ax.set_title('Lead Concentration by NJ County and Year\n(Source: EPA/USGS — real measured values)',
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Year')
    ax.tick_params(axis='x', rotation=45, labelsize=8)
    save(fig, 'plot_06_lead_heatmap.png')


def plot_wqs_vs_home_value(df):
    """Calculated WQS vs real Zillow home value."""
    fig, ax = plt.subplots(figsize=(9, 6))
    palette = sns.color_palette('tab20', n_colors=df['county'].nunique())
    for i, county in enumerate(sorted(df['county'].unique())):
        grp = df[df['county'] == county]
        ax.scatter(grp['water_quality_score'], grp['home_value'] / 1000,
                   alpha=0.6, s=28, color=palette[i],
                   label=county.replace(' County', ''))
    m, b = np.polyfit(df['water_quality_score'], df['home_value'] / 1000, 1)
    x_line = np.linspace(df['water_quality_score'].min(), df['water_quality_score'].max(), 200)
    ax.plot(x_line, m * x_line + b, 'k--', linewidth=2, label='Trend')
    corr = df['water_quality_score'].corr(df['home_value'])
    ax.set_title(f'Calculated Water Quality Score vs. Real Home Value  (r = {corr:.3f})\n'
                 'WQS = calculated composite (0=worst, 1=best) | Home Value = Zillow ZHVI observed',
                 fontsize=10, fontweight='bold')
    ax.set_xlabel('Water Quality Score (calculated — higher = cleaner)')
    ax.set_ylabel('Zillow Median Home Value ($K) [real observed]')
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}K'))
    ax.legend(fontsize=6.5, ncol=3, loc='upper left', framealpha=0.9)
    save(fig, 'plot_07_wqs_vs_home_value.png')


def main():
    print("Loading merged dataset...")
    df = pd.read_csv(os.path.join(DATA_DIR, 'merged_data.csv'))
    print(f"  Shape: {df.shape}\n")
    print("Generating plots...")
    plot_home_values_over_time(df)
    plot_correlation_heatmap(df)
    plot_scatter_features(df)
    plot_county_avg_home_value(df)
    plot_proposal_vars_over_time(df)
    plot_lead_heatmap(df)
    plot_wqs_vs_home_value(df)
    print(f"\n[Step 3 complete] -> Run 04_model.py")


if __name__ == '__main__':
    main()
