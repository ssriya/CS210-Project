
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os, json

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

DATA_DIR   = os.path.join(os.path.dirname(__file__), '..', 'data')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

MERGED_PATH  = os.path.join(DATA_DIR, 'merged_data.csv')
RESULTS_PATH = os.path.join(OUTPUT_DIR, 'model_results.txt')
JSON_PATH    = os.path.join(OUTPUT_DIR, 'dashboard_data.json')

sns.set_theme(style='whitegrid', font_scale=1.05)
plt.rcParams['figure.dpi'] = 130
plt.rcParams['savefig.bbox'] = 'tight'

BLUE   = '#2563EB'
ORANGE = '#EA580C'
PURPLE = '#7C3AED'

MODEL_COLORS = {
    'Linear Regression': BLUE,
    'Decision Tree':     ORANGE,
    'Gradient Boosting': PURPLE,
}


def evaluate(name, y_true, y_pred):
    return {
        'model': name,
        'R2':   round(float(r2_score(y_true, y_pred)), 4),
        'MAE':  round(float(mean_absolute_error(y_true, y_pred)), 0),
        'RMSE': round(float(mean_squared_error(y_true, y_pred) ** 0.5), 0),
    }


def plot_actual_vs_predicted(y_test, preds):
    n = len(preds)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    for ax, (name, y_pred) in zip(axes, preds.items()):
        r2 = r2_score(y_test, y_pred)
        ax.scatter(y_test / 1000, y_pred / 1000,
                   alpha=0.55, s=28, color=MODEL_COLORS[name], edgecolors='none')
        mn = min(y_test.min(), y_pred.min()) / 1000
        mx = max(y_test.max(), y_pred.max()) / 1000
        ax.plot([mn, mx], [mn, mx], 'r--', linewidth=1.8, label='Perfect fit')
        ax.set_xlabel('Actual ($K)\n[Real Zillow ZHVI values]', fontsize=9)
        ax.set_ylabel('Predicted ($K)\n[Calculated by model]', fontsize=9)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}K'))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}K'))
        ax.set_title(f'{name}\nR2 = {r2:.4f}', fontsize=10, fontweight='bold')
        ax.legend(fontsize=8)
    fig.suptitle('Actual (Real Zillow) vs. Predicted (Model) Home Values — NJ Counties',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'plot_08_actual_vs_predicted.png'))
    plt.close(fig)
    print("  Saved: plot_08_actual_vs_predicted.png")


def plot_coefficients(lr, feature_names):
    """B coefficients from: Housing Price = B0 + B1(x1) + B2(x2) + ... + e"""
    coef_df = pd.DataFrame({'feature': feature_names, 'coef': lr.coef_})
    coef_df = coef_df.reindex(coef_df['coef'].abs().sort_values().index)
    colors = ['#16A34A' if c > 0 else '#DC2626' for c in coef_df['coef']]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(coef_df['feature'].str.replace('_', ' ').str.title(),
            coef_df['coef'], color=colors, edgecolor='white')
    ax.axvline(0, color='black', linewidth=0.9)
    ax.set_title('Linear Regression B Coefficients\n'
                 'Green = positive effect on home value | Red = negative effect\n'
                 '(features standardized so coefficients are directly comparable)',
                 fontsize=10, fontweight='bold')
    ax.set_xlabel('B Coefficient (standardized features)')
    fig.savefig(os.path.join(OUTPUT_DIR, 'plot_09_coefficients.png'), bbox_inches='tight')
    plt.close(fig)
    print("  Saved: plot_09_coefficients.png")


def plot_model_comparison(results):
    names  = [r['model'] for r in results]
    colors = [MODEL_COLORS[n] for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    # R2
    bars = axes[0].bar(names, [r['R2'] for r in results], color=colors, edgecolor='white', width=0.5)
    axes[0].set_title('R2 — higher is better', fontweight='bold')
    axes[0].set_ylabel('R2 (coefficient of determination)')
    axes[0].tick_params(axis='x', rotation=12, labelsize=9)
    for bar, r in zip(bars, results):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                     f'{r["R2"]:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # MAE
    bars = axes[1].bar(names, [r['MAE']/1000 for r in results], color=colors, edgecolor='white', width=0.5)
    axes[1].set_title('MAE — lower is better', fontweight='bold')
    axes[1].set_ylabel('Mean Absolute Error ($ thousands)')
    axes[1].tick_params(axis='x', rotation=12, labelsize=9)
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}K'))
    for bar, r in zip(bars, results):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                     f'${r["MAE"]/1000:,.0f}K', ha='center', va='bottom', fontsize=9, fontweight='bold')

    # RMSE
    bars = axes[2].bar(names, [r['RMSE']/1000 for r in results], color=colors, edgecolor='white', width=0.5)
    axes[2].set_title('RMSE — lower is better', fontweight='bold')
    axes[2].set_ylabel('Root Mean Square Error ($ thousands)')
    axes[2].tick_params(axis='x', rotation=12, labelsize=9)
    axes[2].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x:,.0f}K'))
    for bar, r in zip(bars, results):
        axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                     f'${r["RMSE"]/1000:,.0f}K', ha='center', va='bottom', fontsize=9, fontweight='bold')

    fig.suptitle('Model Comparison: Linear Regression vs. Decision Tree vs. Gradient Boosting',
                 fontsize=11, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, 'plot_10_model_comparison.png'))
    plt.close(fig)
    print("  Saved: plot_10_model_comparison.png")


def plot_feature_importance(gb, feature_names):
    """Feature importance from Gradient Boosting (best model)."""
    imp_df = pd.DataFrame({'feature': feature_names, 'importance': gb.feature_importances_})
    imp_df = imp_df.sort_values('importance', ascending=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp_df['feature'].str.replace('_', ' ').str.title(),
            imp_df['importance'], color=PURPLE, edgecolor='white')
    ax.set_title('Gradient Boosting Feature Importances\n'
                 'Contribution of each water quality variable to predicting home value',
                 fontsize=10, fontweight='bold')
    ax.set_xlabel('Feature Importance')
    fig.savefig(os.path.join(OUTPUT_DIR, 'plot_11_feature_importance.png'), bbox_inches='tight')
    plt.close(fig)
    print("  Saved: plot_11_feature_importance.png")


def main():
    print("Loading merged dataset...")
    df = pd.read_csv(MERGED_PATH)
    print(f"  Shape: {df.shape}")

    exclude = ['county', 'year', 'home_value']
    feature_cols = [c for c in df.columns if c not in exclude]

    print(f"\n  Features ({len(feature_cols)}):")
    for f in feature_cols:
        note = "(calculated composite)" if f == "water_quality_score" else "(EPA/USGS observed)"
        print(f"    {f}  {note}")

    X = df[feature_cols]
    y = df['home_value']   # REAL Zillow observed home values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    X_s       = scaler.transform(X)

    print(f"\n  Training samples: {len(X_train)}")
    print(f"  Test samples:     {len(X_test)}")

   
    print("\n[1/3] Linear Regression...")
    lr = LinearRegression()
    lr.fit(X_train_s, y_train)
    y_pred_lr = lr.predict(X_test_s)
    res_lr = evaluate('Linear Regression', y_test, y_pred_lr)
    res_lr['CV_R2'] = round(float(cross_val_score(lr, X_s, y, cv=5, scoring='r2').mean()), 4)
    print(f"  R2={res_lr['R2']}  MAE=${res_lr['MAE']:,.0f}  RMSE=${res_lr['RMSE']:,.0f}  CV_R2={res_lr['CV_R2']}")

    
    print("[2/3] Decision Tree (max_depth=5)...")
    dt = DecisionTreeRegressor(max_depth=5, random_state=42)
    dt.fit(X_train, y_train)
    y_pred_dt = dt.predict(X_test)
    res_dt = evaluate('Decision Tree', y_test, y_pred_dt)
    res_dt['CV_R2'] = round(float(cross_val_score(dt, X, y, cv=5, scoring='r2').mean()), 4)
    print(f"  R2={res_dt['R2']}  MAE=${res_dt['MAE']:,.0f}  RMSE=${res_dt['RMSE']:,.0f}  CV_R2={res_dt['CV_R2']}")

   
    print("[3/3] Gradient Boosting (200 trees, lr=0.05)...")
    gb = GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42)
    gb.fit(X_train, y_train)
    y_pred_gb = gb.predict(X_test)
    res_gb = evaluate('Gradient Boosting', y_test, y_pred_gb)
    res_gb['CV_R2'] = round(float(cross_val_score(gb, X, y, cv=5, scoring='r2').mean()), 4)
    print(f"  R2={res_gb['R2']}  MAE=${res_gb['MAE']:,.0f}  RMSE=${res_gb['RMSE']:,.0f}  CV_R2={res_gb['CV_R2']}")

    all_results = [res_lr, res_dt, res_gb]
    best = max(all_results, key=lambda r: r['R2'])
    print(f"\n  Best model: {best['model']} (R2={best['R2']})")

    #  Correlational analysis 
    print(f"\n  Correlational Analysis  r(variable, home_value):")
    corr_data = []
    for f in feature_cols:
        r = float(df[f].corr(df['home_value']))
        note = 'calculated' if f == 'water_quality_score' else 'observed'
        print(f"    {f:30s}  r = {r:+.4f}  [{note}]")
        corr_data.append({'feature': f.replace('_', ' ').title(), 'r': round(r, 4), 'source': note})

    #  Plots 
    print("\nGenerating model plots...")
    preds = {
        'Linear Regression': y_pred_lr,
        'Decision Tree':     y_pred_dt,
        'Gradient Boosting': y_pred_gb,
    }
    plot_actual_vs_predicted(y_test, preds)
    plot_coefficients(lr, feature_cols)
    plot_model_comparison(all_results)
    plot_feature_importance(gb, feature_cols)

    #  Print fitted equation 
    print(f"\n  Fitted Linear Regression Equation:")
    print(f"  Housing Price = {lr.intercept_:,.0f}")
    for feat, coef in zip(feature_cols, lr.coef_):
        sign = '+' if coef >= 0 else '-'
        print(f"      {sign} {abs(coef):,.0f} x ({feat.replace('_',' ').title()})")
    print("      + e")

    
    lines = [
        "=" * 58,
        "  NJ HOUSING WATER QUALITY - MODEL RESULTS",
        "  CS 210 Final Project - Sriya Sadhu",
        "=" * 58,
        "",
        "  DATA SOURCES",
        "  home_value = REAL Zillow ZHVI observed median home values",
        "  water variables = EPA/USGS Water Quality Portal (real measured)",
        "  water_quality_score = CALCULATED composite (not raw data)",
        "",
        f"  Dataset: {len(df)} obs | {df['county'].nunique()} counties | {df['year'].min()}-{df['year'].max()}",
        "",
        "  MODEL COMPARISON",
    ]
    for r in all_results:
        marker = " <-- BEST" if r['model'] == best['model'] else ""
        lines += [
            f"  {r['model']}{marker}",
            f"    R2   = {r['R2']}  ({r['R2']*100:.1f}% variance explained)",
            f"    CV R2= {r['CV_R2']}",
            f"    MAE  = ${r['MAE']:,.0f}",
            f"    RMSE = ${r['RMSE']:,.0f}",
            "",
        ]
    lines += [
        "  Linear Regression Equation:",
        f"  Housing Price = {lr.intercept_:,.0f}",
    ]
    for feat, coef in zip(feature_cols, lr.coef_):
        sign = '+' if coef >= 0 else '-'
        lines.append(f"      {sign} {abs(coef):,.0f} x ({feat.replace('_',' ').title()})")
    lines.append("      + e")
    lines += ["", "  Correlational Analysis:"]
    for f in feature_cols:
        note = "[calculated]" if f == 'water_quality_score' else "[observed]"
        lines.append(f"    {f:30s}  r = {df[f].corr(df['home_value']):+.4f}  {note}")

    with open(RESULTS_PATH, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))
    print(f"\nSaved: {RESULTS_PATH}")

    #  Export JSON for dashboard 
    yearly = df.groupby('year').agg(
        avg_home_value=('home_value', 'mean'),
        avg_lead=('lead', 'mean'),
        avg_pesticide=('pesticide_index', 'mean'),
        avg_pfoa=('pfoa', 'mean'),
        avg_wqs=('water_quality_score', 'mean')
    ).reset_index().round(4)

    county_summary = df.groupby('county').agg(
        avg_home_value=('home_value', 'mean'),
        avg_wqs=('water_quality_score', 'mean')
    ).reset_index().sort_values('avg_home_value', ascending=False).round(2)
    county_summary['county'] = county_summary['county'].str.replace(' County', '')

    coef_data = [{'feature': f.replace('_', ' ').title(), 'coef': round(float(c), 2)}
                 for f, c in zip(feature_cols, lr.coef_)]

    gb_imp = sorted(
        [{'feature': f.replace('_', ' ').title(), 'importance': round(float(i), 4)}
         for f, i in zip(feature_cols, gb.feature_importances_)],
        key=lambda x: -x['importance']
    )

    dashboard_json = {
        'meta': {
            'n_observations': int(len(df)),
            'n_counties': int(df['county'].nunique()),
            'year_min': int(df['year'].min()),
            'year_max': int(df['year'].max()),
            'features': feature_cols,
        },
        'models': {r['model']: {'r2': r['R2'], 'mae': r['MAE'], 'rmse': r['RMSE'], 'cv_r2': r['CV_R2']} for r in all_results},
        'best_model': best['model'],
        'linear': {
            'intercept': round(float(lr.intercept_), 0),
            'coefficients': coef_data,
        },
        'gb_feature_importance': gb_imp,
        'correlations': corr_data,
        'yearly': yearly.to_dict(orient='records'),
        'counties': county_summary.to_dict(orient='records')
    }

    with open(JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(dashboard_json, f, indent=2)
    print(f"Saved: {JSON_PATH}")
    print("\n[Step 4 complete] Pipeline finished.")


if __name__ == '__main__':
    main()
