#!/usr/bin/env python
"""Generate comprehensive visualizations and statistical analysis for feature data.

This script:
1. Loads all feature CSV files
2. Generates visualizations (histograms, box plots, correlation heatmaps)
3. Performs statistical tests (t-tests, Mann-Whitney U)
4. Creates a data quality report
5. Saves all outputs to training_data/visualizations/
"""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats


# Metadata columns that should NOT be used as features
METADATA_COLS = {'vod_id', 'window_start', 'is_clip'}


def load_features(feature_dir: Path) -> pd.DataFrame:
    """Load all CSV files in *feature_dir* and concatenate them."""
    csv_files = list(feature_dir.glob('features_*.csv'))
    if not csv_files:
        raise FileNotFoundError(f"No feature CSV files found in {feature_dir}")
    dfs = [pd.read_csv(p) for p in csv_files]
    df = pd.concat(dfs, ignore_index=True)
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Get list of actual feature columns (excluding metadata)."""
    all_cols = set(df.columns)
    feature_cols = sorted(all_cols - METADATA_COLS)
    return feature_cols


def plot_class_balance(df: pd.DataFrame, out_dir: Path):
    """Bar plot showing the class distribution."""
    plt.figure(figsize=(6, 4))
    counts = df['is_clip'].value_counts()
    plt.bar(['Non-Clip', 'Clip'], [counts[0], counts[1]], color=['tab:blue', 'tab:red'])
    plt.title('Class Distribution')
    plt.ylabel('Count')
    plt.text(0, counts[0] + 50, f'{counts[0]}', ha='center')
    plt.text(1, counts[1] + 50, f'{counts[1]}', ha='center')
    plt.tight_layout()
    plt.savefig(out_dir / '1_class_balance.png', dpi=100)
    plt.close()
    print(f"✓ Class balance: {counts[1]} clips, {counts[0]} non-clips")


def plot_feature_distributions(df: pd.DataFrame, out_dir: Path):
    """Histogram overlays for each feature (Clip vs Non-Clip)."""
    features = get_feature_columns(df)
    n_features = len(features)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten() if n_features > 1 else [axes]
    
    for idx, feat in enumerate(features):
        ax = axes[idx]
        for label, color in [(0, 'tab:blue'), (1, 'tab:red')]:
            subset = df[df['is_clip'] == label][feat]
            ax.hist(subset, bins=30, alpha=0.5, density=True,
                   label='Clip' if label == 1 else 'Non-clip', color=color)
        ax.set_title(feat, fontsize=10)
        ax.set_xlabel('Value')
        ax.set_ylabel('Density')
        ax.legend(fontsize=8)
    
    # Hide unused subplots
    for idx in range(n_features, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(out_dir / '2_feature_distributions.png', dpi=100)
    plt.close()
    print(f"✓ Feature distributions plotted")


def plot_feature_boxplots(df: pd.DataFrame, out_dir: Path):
    """Box plots for each feature split by is_clip."""
    features = get_feature_columns(df)
    n_features = len(features)
    n_cols = 3
    n_rows = (n_features + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten() if n_features > 1 else [axes]
    
    for idx, feat in enumerate(features):
        ax = axes[idx]
        data_to_plot = [df[df['is_clip'] == 0][feat], df[df['is_clip'] == 1][feat]]
        bp = ax.boxplot(data_to_plot, tick_labels=['Non-Clip', 'Clip'], patch_artist=True)
        bp['boxes'][0].set_facecolor('tab:blue')
        bp['boxes'][1].set_facecolor('tab:red')
        ax.set_title(feat, fontsize=10)
        ax.set_ylabel('Value')
    
    # Hide unused subplots
    for idx in range(n_features, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig(out_dir / '3_feature_boxplots.png', dpi=100)
    plt.close()
    print(f"✓ Box plots created")


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path):
    """Correlation heatmap of FEATURES ONLY (excludes metadata like vod_id)."""
    features = get_feature_columns(df)
    # Include is_clip for correlation analysis
    corr_cols = features + ['is_clip']
    corr = df[corr_cols].corr()
    
    plt.figure(figsize=(10, 8))
    im = plt.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.xticks(range(len(corr)), corr.columns, rotation=45, ha='right', fontsize=9)
    plt.yticks(range(len(corr)), corr.index, fontsize=9)
    plt.title('Feature Correlation Heatmap (Metadata Excluded)')
    plt.tight_layout()
    plt.savefig(out_dir / '4_correlation_heatmap.png', dpi=100)
    plt.close()
    print(f"✓ Correlation heatmap (metadata excluded)")


def perform_statistical_tests(df: pd.DataFrame, out_dir: Path):
    """Run t-tests and Mann-Whitney U tests for each feature."""
    features = get_feature_columns(df)
    results = []
    
    for feat in features:
        clip_data = df[df['is_clip'] == 1][feat].dropna()
        non_clip_data = df[df['is_clip'] == 0][feat].dropna()
        
        # T-test (parametric)
        t_stat, t_pval = stats.ttest_ind(clip_data, non_clip_data)
        
        # Mann-Whitney U (non-parametric)
        u_stat, u_pval = stats.mannwhitneyu(clip_data, non_clip_data, alternative='two-sided')
        
        # Effect size (Cohen's d)
        mean_diff = clip_data.mean() - non_clip_data.mean()
        pooled_std = np.sqrt((clip_data.std()**2 + non_clip_data.std()**2) / 2)
        cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0
        
        results.append({
            'Feature': feat,
            'Clip_Mean': clip_data.mean(),
            'NonClip_Mean': non_clip_data.mean(),
            'Mean_Diff': mean_diff,
            'T_Statistic': t_stat,
            'T_PValue': t_pval,
            'U_Statistic': u_stat,
            'U_PValue': u_pval,
            'Cohens_D': cohens_d
        })
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('U_PValue')
    
    # Save to CSV
    results_df.to_csv(out_dir / 'statistical_tests.csv', index=False)
    print(f"✓ Statistical tests saved to statistical_tests.csv")
    
    # Print summary
    print("\n=== Statistical Significance Summary ===")
    print("Features with p < 0.05 (Mann-Whitney U):")
    significant = results_df[results_df['U_PValue'] < 0.05]
    for _, row in significant.iterrows():
        print(f"  {row['Feature']:20s} | p={row['U_PValue']:.4f} | Cohen's d={row['Cohens_D']:.3f}")


def generate_data_quality_report(df: pd.DataFrame, out_dir: Path):
    """Generate a comprehensive data quality report."""
    features = get_feature_columns(df)
    
    report_lines = [
        "# Data Quality Report",
        f"\n## Dataset Overview",
        f"- Total samples: {len(df)}",
        f"- Positive samples (Clips): {df['is_clip'].sum()}",
        f"- Negative samples: {len(df) - df['is_clip'].sum()}",
        f"- Class imbalance ratio: {(len(df) - df['is_clip'].sum()) / df['is_clip'].sum():.2f}:1",
        f"\n## Feature Statistics",
    ]
    
    for feat in features:
        missing = df[feat].isna().sum()
        report_lines.append(f"\n### {feat}")
        report_lines.append(f"- Missing values: {missing} ({100 * missing / len(df):.2f}%)")
        report_lines.append(f"- Mean: {df[feat].mean():.4f}")
        report_lines.append(f"- Std: {df[feat].std():.4f}")
        report_lines.append(f"- Min: {df[feat].min():.4f}")
        report_lines.append(f"- Max: {df[feat].max():.4f}")
    
    report_lines.append(f"\n## Metadata Columns")
    report_lines.append(f"The following columns are treated as metadata (not features):")
    for col in METADATA_COLS:
        if col in df.columns:
            report_lines.append(f"- `{col}`: {df[col].nunique()} unique values")
    
    report_path = out_dir / 'data_quality_report.md'
    report_path.write_text('\n'.join(report_lines))
    print(f"✓ Data quality report saved to data_quality_report.md")


def main():
    parser = argparse.ArgumentParser(description='Generate feature visualizations and statistical analysis')
    parser.add_argument('--features-dir', type=str,
                        default='training_data/features',
                        help='Directory containing feature CSV files')
    parser.add_argument('--output-dir', type=str,
                        default='training_data/visualizations',
                        help='Where to store generated plots')
    args = parser.parse_args()

    feature_dir = Path(args.features_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading feature data...")
    df = load_features(feature_dir)
    print(f"Loaded {len(df)} samples from {len(list(feature_dir.glob('features_*.csv')))} files")
    
    print("\nGenerating visualizations...")
    plot_class_balance(df, out_dir)
    plot_feature_distributions(df, out_dir)
    plot_feature_boxplots(df, out_dir)
    plot_correlation_heatmap(df, out_dir)
    
    print("\nPerforming statistical tests...")
    perform_statistical_tests(df, out_dir)
    
    print("\nGenerating data quality report...")
    generate_data_quality_report(df, out_dir)
    
    print(f"\n✅ All visualizations and reports saved to {out_dir}")


if __name__ == '__main__':
    main()
