#!/usr/bin/env python
"""
Comprehensive Data Analysis Script
Generates statistical reports and visualizations for feature validation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy import stats
import json


def load_features(feature_dir: Path) -> pd.DataFrame:
    """Load and concatenate all feature CSV files."""
    csv_files = list(feature_dir.glob('features_*.csv'))
    if not csv_files:
        raise FileNotFoundError(f"No feature CSVs in {feature_dir}")
    dfs = [pd.read_csv(p) for p in csv_files]
    return pd.concat(dfs, ignore_index=True)


def identify_feature_columns(df: pd.DataFrame) -> list:
    """Identify actual feature columns (exclude metadata)."""
    # Metadata columns that should NOT be used as features
    metadata_cols = {'is_clip', 'vod_id', 'window_start'}
    # Get all numeric columns except metadata
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [c for c in numeric_cols if c not in metadata_cols]
    return feature_cols


def statistical_tests(df: pd.DataFrame, feature_cols: list) -> dict:
    """Run statistical significance tests for each feature."""
    results = {}
    
    for col in feature_cols:
        # Split by class
        clip_vals = df[df['is_clip'] == 1][col].dropna()
        no_clip_vals = df[df['is_clip'] == 0][col].dropna()
        
        # Mann-Whitney U test (non-parametric, doesn't assume normality)
        statistic, p_value = stats.mannwhitneyu(clip_vals, no_clip_vals, alternative='two-sided')
        
        # Effect size: Cohen's d
        mean_diff = clip_vals.mean() - no_clip_vals.mean()
        pooled_std = np.sqrt((clip_vals.std()**2 + no_clip_vals.std()**2) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
        
        results[col] = {
            'p_value': p_value,
            'significant': p_value < 0.05,
            'cohens_d': cohens_d,
            'clip_mean': clip_vals.mean(),
            'no_clip_mean': no_clip_vals.mean(),
            'correlation': df[col].corr(df['is_clip'])
        }
    
    return results


def plot_box_plots(df: pd.DataFrame, feature_cols: list, out_dir: Path):
    """Create box plots for each feature comparing clips vs non-clips."""
    n_features = len(feature_cols)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_features == 1 else axes
    
    for idx, col in enumerate(feature_cols):
        ax = axes[idx]
        data_to_plot = [
            df[df['is_clip'] == 0][col].dropna(),
            df[df['is_clip'] == 1][col].dropna()
        ]
        ax.boxplot(data_to_plot, tick_labels=['Non-Clip', 'Clip'])
        ax.set_title(col)
        ax.set_ylabel('Value')
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for idx in range(n_features, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(out_dir / 'feature_boxplots.png', dpi=150)
    plt.close()


def plot_class_balance(df: pd.DataFrame, out_dir: Path):
    """Visualize class balance and distribution across VODs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Overall class balance
    counts = df['is_clip'].value_counts()
    ax1.bar(['Non-Clip', 'Clip'], [counts[0], counts[1]], color=['steelblue', 'orangered'])
    ax1.set_ylabel('Count')
    ax1.set_title(f'Class Balance\n(Ratio: {counts[1]/(counts[0]+counts[1]):.2%} clips)')
    
    # Class balance per VOD
    vod_stats = df.groupby('vod_id')['is_clip'].agg(['sum', 'count'])
    vod_stats['ratio'] = vod_stats['sum'] / vod_stats['count']
    vod_stats = vod_stats.sort_values('ratio')
    
    ax2.barh(range(len(vod_stats)), vod_stats['ratio'], color='teal')
    ax2.set_yticks(range(len(vod_stats)))
    ax2.set_yticklabels([f'VOD {int(v)}' for v in vod_stats.index])
    ax2.set_xlabel('Clip Ratio')
    ax2.set_title('Clip Rate by VOD')
    ax2.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(out_dir / 'class_balance.png', dpi=150)
    plt.close()


def plot_feature_distributions(df: pd.DataFrame, feature_cols: list, out_dir: Path):
    """Plot distributions for top features."""
    # Get top 6 features by correlation strength
    correlations = {col: abs(df[col].corr(df['is_clip'])) for col in feature_cols}
    top_features = sorted(correlations.items(), key=lambda x: x[1], reverse=True)[:6]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, (col, corr) in enumerate(top_features):
        ax = axes[idx]
        for label, color in [(0, 'steelblue'), (1, 'orangered')]:
            data = df[df['is_clip'] == label][col].dropna()
            ax.hist(data, bins=30, alpha=0.6, density=True, 
                   label='Clip' if label == 1 else 'Non-Clip', color=color)
        ax.set_title(f'{col}\n(|r| = {corr:.3f})')
        ax.set_xlabel('Value')
        ax.set_ylabel('Density')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(out_dir / 'top_feature_distributions.png', dpi=150)
    plt.close()


def generate_report(df: pd.DataFrame, feature_cols: list, stat_results: dict, out_dir: Path):
    """Generate a markdown report summarizing the analysis."""
    report_lines = [
        "# Data Analysis Report\n",
        f"**Generated:** {pd.Timestamp.now()}\n",
        "---\n",
        "\n## Dataset Summary\n",
        f"- **Total Samples:** {len(df):,}",
        f"- **Clips:** {df['is_clip'].sum():,} ({df['is_clip'].mean():.2%})",
        f"- **Non-Clips:** {(~df['is_clip'].astype(bool)).sum():,} ({1-df['is_clip'].mean():.2%})",
        f"- **Unique VODs:** {df['vod_id'].nunique()}",
        f"- **Features:** {len(feature_cols)}\n",
        "\n## Statistical Significance Tests\n",
        "Features ranked by effect size (Cohen's d):\n",
    ]
    
    # Sort by effect size
    sorted_results = sorted(stat_results.items(), key=lambda x: abs(x[1]['cohens_d']), reverse=True)
    
    report_lines.append("\n| Feature | p-value | Significant? | Effect Size (d) | Correlation |")
    report_lines.append("|---------|---------|--------------|-----------------|-------------|")
    
    for col, res in sorted_results:
        sig_mark = "YES" if res['significant'] else "NO"
        report_lines.append(
            f"| {col} | {res['p_value']:.4f} | {sig_mark} | {res['cohens_d']:.3f} | {res['correlation']:.3f} |"
        )
    
    report_lines.extend([
        "\n\n## Key Findings\n",
        "\n### Highly Significant Features (p < 0.001)\n"
    ])
    
    highly_sig = [col for col, res in stat_results.items() if res['p_value'] < 0.001]
    for col in highly_sig:
        res = stat_results[col]
        direction = "higher" if res['cohens_d'] > 0 else "lower"
        report_lines.append(
            f"- **{col}**: {direction} in clips (d={res['cohens_d']:.2f}, r={res['correlation']:.3f})"
        )
    
    report_lines.extend([
        "\n\n### Non-Significant Features (p > 0.05)\n"
    ])
    
    non_sig = [col for col, res in stat_results.items() if not res['significant']]
    if non_sig:
        for col in non_sig:
            report_lines.append(f"- {col} (p={stat_results[col]['p_value']:.3f})")
    else:
        report_lines.append("- All features are statistically significant!\n")
    
    # Write report
    report_path = out_dir / 'analysis_report.md'
    with open(report_path, 'w') as f:
        f.write('\n'.join(report_lines))
    
    print(f"Report saved to {report_path}")


def main():
    feature_dir = Path('training_data/features')
    out_dir = Path('training_data/visualizations')
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading feature data...")
    df = load_features(feature_dir)
    
    print("Identifying feature columns...")
    feature_cols = identify_feature_columns(df)
    print(f"Found {len(feature_cols)} features: {feature_cols}")
    
    print("\nRunning statistical tests...")
    stat_results = statistical_tests(df, feature_cols)
    
    print("\nGenerating visualizations...")
    plot_box_plots(df, feature_cols, out_dir)
    plot_class_balance(df, out_dir)
    plot_feature_distributions(df, feature_cols, out_dir)
    
    print("\nGenerating report...")
    generate_report(df, feature_cols, stat_results, out_dir)
    
    print(f"\nAnalysis complete! Check {out_dir}/ for outputs.")


if __name__ == '__main__':
    main()
