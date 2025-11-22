"""
Training Pipeline
Trains a Random Forest classifier on the extracted features.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score
import matplotlib.pyplot as plt
import seaborn as sns

def load_data(feature_dir: Path):
    """Loads and combines all feature CSVs."""
    files = list(feature_dir.glob("features_*.csv"))
    if not files:
        raise FileNotFoundError("No feature files found!")
        
    print(f"Loading {len(files)} feature files...")
    dfs = []
    for f in files:
        dfs.append(pd.read_csv(f))
        
    return pd.concat(dfs, ignore_index=True)

def train_model():
    # 1. Load Data
    feature_dir = Path("training_data/features")
    df = load_data(feature_dir)
    
    print(f"Total samples: {len(df)}")
    print(f"Positive samples (Clips): {df['is_clip'].sum()}")
    print(f"Negative samples: {len(df) - df['is_clip'].sum()}")
    
    # 2. Prepare Features (X) and Target (y)
    # Drop metadata columns
    drop_cols = ['is_clip', 'vod_id', 'window_start', 'clip_count']
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df['is_clip']
    
    # Prepare sample weights based on clip consensus
    # Windows with multiple clips get higher weight
    if 'clip_count' in df.columns:
        sample_weights = df['clip_count'].copy()
        # Non-clip windows get weight 1.0
        sample_weights[y == 0] = 1.0
        # Clip windows get weight proportional to consensus (min 1.0, scales up)
        # E.g., 1 clip = 1.0, 2 clips = 1.5, 3 clips = 2.0, etc.
        sample_weights[y == 1] = 1.0 + (sample_weights[y == 1] - 1) * 0.5
        print(f"\nSample Weighting Stats:")
        print(f"  Non-clip avg weight: {sample_weights[y == 0].mean():.2f}")
        print(f"  Clip avg weight: {sample_weights[y == 1].mean():.2f}")
        print(f"  Max clip weight: {sample_weights[y == 1].max():.2f} (consensus)")
    else:
        # Legacy datasets without clip_count
        sample_weights = None
        print("\nNo clip_count column found - using equal weights")
    
    feature_names = X.columns.tolist()
    
    # 3. Train/Test Split
    # Stratify ensures we split clips evenly between train/test
    if sample_weights is not None:
        X_train, X_test, y_train, y_test, weights_train, weights_test = train_test_split(
            X, y, sample_weights, test_size=0.2, random_state=42, stratify=y
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        weights_train = None
    
    print(f"Training on {len(X_train)} samples, Testing on {len(X_test)} samples")
    
    # 4. Train Random Forest
    # class_weight='balanced' is CRITICAL because clips are rare (imbalanced data)
    clf = RandomForestClassifier(
        n_estimators=100,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    
    print("Training model...")
    clf.fit(X_train, y_train, sample_weight=weights_train)
    
    # 5. Evaluate
    print("\n=== Model Evaluation ===")
    y_pred = clf.predict(X_test)
    
    # Metrics
    print(classification_report(y_test, y_pred))
    
    # Feature Importance
    print("\n=== Feature Importance ===")
    importances = clf.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    for f in range(X.shape[1]):
        print(f"{f+1}. {feature_names[indices[f]]}: {importances[indices[f]]:.4f}")
        
    # 6. Save Model
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "detector_v1.pkl"
    
    joblib.dump(clf, model_path)
    print(f"\nModel saved to {model_path}")
    
    return clf

if __name__ == "__main__":
    train_model()
