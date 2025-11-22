"""
Feature Analysis Script
Analyzes the relationship between features and the target variable (is_clip).
"""

import pandas as pd
from pathlib import Path

def analyze_features():
    # 1. Load Data
    feature_dir = Path("training_data/features")
    files = list(feature_dir.glob("features_*.csv"))
    if not files:
        print("No feature files found.")
        return

    dfs = []
    for f in files:
        dfs.append(pd.read_csv(f))
    
    df = pd.concat(dfs, ignore_index=True)
    
    print(f"Loaded {len(df)} samples.")
    
    # 2. Compare Clips vs Non-Clips
    print("\n=== Clips vs Non-Clips Averages ===")
    # Group by is_clip and calculate mean of all features
    means = df.groupby('is_clip').mean()
    
    # Transpose for better readability
    print(means.T)
    
    # 3. Correlation Analysis
    print("\n=== Correlation with is_clip ===")
    # Calculate correlation of all columns with 'is_clip'
    correlations = df.corr()['is_clip'].sort_values(ascending=False)
    print(correlations)
    
    # 4. Deep Dive: Avg Message Length
    clip_len = df[df['is_clip'] == 1]['avg_msg_length']
    no_clip_len = df[df['is_clip'] == 0]['avg_msg_length']
    
    print(f"Avg Msg Length (Clips): {clip_len.mean():.2f}")
    print(f"Avg Msg Length (Non-Clips): {no_clip_len.mean():.2f}")
    print(f"Correlation: {df['avg_msg_length'].corr(df['is_clip']):.4f}")

if __name__ == "__main__":
    analyze_features()
