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


def train_model(streamer_filter=None):
    """
    Train the clip detection model.
    
    Args:
        streamer_filter: Optional streamer name to train on (e.g., 'squeex')
    """
    # 1. Load Data
    feature_dir = Path("training_data/features")
    feature_files = list(feature_dir.glob("features_*.csv"))
    
    if not feature_files:
        print("No feature files found. Run extract_features.py first.")
        return
    
    # Filter by streamer if specified
    if streamer_filter:
        feature_files = [f for f in feature_files if streamer_filter.lower() in f.name.lower()]
        if not feature_files:
            print(f"No feature files found for streamer: {streamer_filter}")
            return
        print(f"Training on {streamer_filter} only ({len(feature_files)} files)")
    
    print(f"Loading {len(feature_files)} feature files...")
    dfs = [pd.read_csv(f) for f in feature_files]
    df = pd.concat(dfs, ignore_index=True)
    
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
    
    # Get probabilities for threshold tuning
    y_pred_proba = clf.predict_proba(X_test)[:, 1]
    y_pred_default = clf.predict(X_test)
    
    print("\n--- Default Threshold (0.5) ---")
    print(classification_report(y_test, y_pred_default))
    
    # Try different thresholds to optimize recall
    print("\n=== Threshold Tuning ===")
    thresholds = [0.2, 0.3, 0.4, 0.5, 0.6]
    best_f1 = 0
    best_threshold = 0.5
    
    results = []
    for threshold in thresholds:
        y_pred_thresh = (y_pred_proba >= threshold).astype(int)
        precision = precision_score(y_test, y_pred_thresh)
        recall = recall_score(y_test, y_pred_thresh)
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        results.append({
            'threshold': threshold,
            'precision': precision,
            'recall': recall,
            'f1': f1
        })
        
        print(f"Threshold {threshold:.1f}: Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}")
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    print(f"\n🎯 Best Threshold: {best_threshold:.1f} (F1={best_f1:.3f})")
    print(f"\n--- Performance with Optimal Threshold ({best_threshold:.1f}) ---")
    y_pred_optimal = (y_pred_proba >= best_threshold).astype(int)
    print(classification_report(y_test, y_pred_optimal))
    
    # Feature Importance
    print("\n=== Feature Importance ===")
    importances = clf.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    for f in range(X.shape[1]):
        print(f"{f+1}. {feature_names[indices[f]]}: {importances[indices[f]]:.4f}")
        
    # 6. Save Model with Optimal Threshold
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "detector_v1.pkl"
    
    # Save both model and optimal threshold
    model_package = {
        'model': clf,
        'optimal_threshold': best_threshold,
        'feature_names': feature_names,
        'training_date': pd.Timestamp.now().isoformat()
    }
    
    joblib.dump(model_package, model_path)
    print(f"\n✓ Model saved to {model_path}")
    print(f"✓ Optimal threshold: {best_threshold}")
    print(f"\n💡 Usage: predictions = (model.predict_proba(X)[:, 1] >= {best_threshold}).astype(int)")
    
    return clf, best_threshold

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train clip detection model")
    parser.add_argument("--streamer", type=str, default=None,
                       help="Train on specific streamer only (e.g., 'squeex', 'jynxzi')")
    
    args = parser.parse_args()
    
    train_model(streamer_filter=args.streamer)
