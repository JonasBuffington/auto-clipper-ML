"""
VOD Prediction Tool
Applies trained model to a VOD and outputs predicted clip moments for manual validation.
"""

import sys
import argparse
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from tqdm import tqdm

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from utils.twitch_client import TwitchClient
from utils.twitch_downloader import TwitchDownloader
from ml.features import FeatureExtractor


def deduplicate_predictions(predictions_df: pd.DataFrame, window_minutes: int = 3) -> pd.DataFrame:
    """
    Remove clustered predictions using non-maximum suppression.
    Keeps only the highest-scoring prediction within each time window.
    
    Args:
        predictions_df: DataFrame with 'timestamp_seconds' and 'score' columns
        window_minutes: Minimum minutes between kept predictions
    
    Returns:
        Deduplicated DataFrame sorted by timestamp
    """
    if len(predictions_df) == 0:
        return predictions_df
    
    # Sort by score (descending)
    sorted_df = predictions_df.sort_values('score', ascending=False).reset_index(drop=True)
    
    kept_indices = []
    kept_timestamps = []
    
    for idx, row in sorted_df.iterrows():
        timestamp = row['timestamp_seconds']
        
        # Check if too close to any already-kept prediction
        too_close = any(
            abs(timestamp - kept_ts) < window_minutes * 60
            for kept_ts in kept_timestamps
        )
        
        if not too_close:
            kept_indices.append(idx)
            kept_timestamps.append(timestamp)
    
    # Return kept predictions, sorted by timestamp (not score)
    result = sorted_df.iloc[kept_indices].sort_values('timestamp_seconds').reset_index(drop=True)
    return result


def format_timestamp(seconds: int) -> str:
    """Convert seconds to HH:MM:SS or MM:SS format."""
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    
    if hours > 0:
        return f"{hours}h{minutes}m{secs}s"
    else:
        return f"{minutes}m{secs}s"


def predict_vod(vod_id: str, model_path: str, threshold: float = None, top_n: int = 20):
    """
    Apply model to a VOD and output top predictions.
    
    Args:
        vod_id: Twitch VOD ID
        model_path: Path to trained model
        threshold: Optional custom threshold (uses model's optimal if None)
        top_n: Number of top predictions to show
    """
    print(f"\nPredicting clip moments for VOD {vod_id}")
    
    # 1. Load Model
    print(f"\n📦 Loading model from {model_path}...")
    model_pkg = joblib.load(model_path)
    clf = model_pkg['model']
    optimal_threshold = model_pkg.get('optimal_threshold', 0.5)
    feature_names = model_pkg['feature_names']
    
    if threshold is None:
        threshold = optimal_threshold
    
    print(f"   Using threshold: {threshold:.2f}")
    
    # 2. Check if we already have chat data
    data_dir = Path("training_data")
    chat_file = data_dir / f"chat_{vod_id}.csv"
    
    if not chat_file.exists():
        print(f"\n⬇️  Chat data not found. Downloading...")
        downloader = TwitchDownloader("tools/TwitchDownloaderCLI.exe")
        if not downloader.verify_install():
            print("TwitchDownloaderCLI not found in tools/")
            return
        
        json_file = data_dir / f"chat_{vod_id}.json"
        try:
            downloader.download_chat(vod_id, json_file)
            downloader.convert_json_to_csv(json_file, chat_file)
            # Cleanup JSON
            json_file.unlink()
        except Exception as e:
            print(f"Failed to download chat: {e}")
            return
    else:
        print(f"Using existing chat data: {chat_file}")
    
    # 3. Load Chat Data
    print(f"\nLoading chat data...")
    df_chat = pd.read_csv(chat_file)
    df_chat = df_chat.sort_values('offset_seconds')
    
    max_offset = df_chat['offset_seconds'].max()
    print(f"   VOD duration: {format_timestamp(int(max_offset))}")
    print(f"   Total messages: {len(df_chat):,}")
    
    # 4. Extract Features for 30-second windows
    print(f"\n🔬 Extracting features (30s windows, 10s step)...")
    extractor = FeatureExtractor()
    
    window_size = 30
    step_size = 10
    
    predictions = []
    current_offset = 0
    
    predictions = []
    current_offset = 0
    
    total_windows = int((max_offset - window_size) / step_size) + 1
    
    for current_offset in tqdm(range(0, int(max_offset - window_size) + 1, step_size), 
                                desc="Processing windows"):
        window_end = current_offset + window_size
        
        # Get messages in window
        mask = (df_chat['offset_seconds'] >= current_offset) & (df_chat['offset_seconds'] < window_end)
        window_chat = df_chat[mask]
        
        # Skip empty windows
        if len(window_chat) < 5:
            continue
        
        # Extract features
        feats = extractor.extract_features(window_chat)
        
        # Create feature vector with proper column names (avoids sklearn warnings)
        X = pd.DataFrame([[feats[name] for name in feature_names]], columns=feature_names)
        
        # Predict
        proba = clf.predict_proba(X)[0, 1]
        
        if proba >= threshold:
            predictions.append({
                'timestamp_seconds': current_offset,
                'timestamp': format_timestamp(current_offset),
                'score': proba,
                'msg_count': feats['msg_count'],
                'msgs_per_sec': feats['msgs_per_sec'],
                'emote_ratio': feats['emote_ratio'],
                'caps_ratio': feats['caps_ratio']
            })
    
    # 5. Convert to DataFrame and deduplicate
    predictions_df = pd.DataFrame(predictions)
    
    if len(predictions_df) == 0:
        print(f"\nNo predictions above threshold {threshold:.2f}")
        print(f"   Try lowering the threshold with --threshold 0.1")
        return
    
    print(f"\nDeduplicating predictions (3-minute window)...")
    print(f"   Found {len(predictions_df)} predictions before deduplication")
    predictions_df = deduplicate_predictions(predictions_df, window_minutes=3)
    print(f"   Kept {len(predictions_df)} after deduplication")
    
    # Get top N after deduplication
    predictions_df = predictions_df.sort_values('score', ascending=False).head(top_n)
    
    # 6. Output Results
    print(f"\nTop {len(predictions_df)} Predicted Clip Moments:")
    print("=" * 80)
    
    for idx, row in predictions_df.iterrows():
        url = f"https://www.twitch.tv/videos/{vod_id}?t={row['timestamp']}"
        print(f"\n{idx+1}. {row['timestamp']} (Score: {row['score']:.3f})")
        print(f"   {row['msg_count']:.0f} msgs ({row['msgs_per_sec']:.1f}/s) | "
              f"Emotes: {row['emote_ratio']:.1%} | CAPS: {row['caps_ratio']:.1%}")
        print(f"   {url}")
    
    # 7. Save to CSV
    output_dir = Path("predictions")
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / f"predictions_{vod_id}.csv"
    
    # Add URLs to CSV
    predictions_df['twitch_url'] = predictions_df['timestamp'].apply(
        lambda t: f"https://www.twitch.tv/videos/{vod_id}?t={t}"
    )
    
    predictions_df.to_csv(output_file, index=False)
    print(f"\nSaved predictions to: {output_file}")
    print(f"   Total predictions: {len(predictions_df)}")


def process_all_vods(model_path: str, threshold: float = None, top_n: int = 20, streamer_filter: str = None):
    """
    Process ALL VODs in training_data and return top N predictions across all.
    
    Args:
        model_path: Path to trained model
        threshold: Prediction threshold
        top_n: Number of top predictions to return across ALL VODs
        streamer_filter: Optional streamer name to filter VODs (e.g., 'jerma985')
    """
    print(f"\nProcessing ALL VODs in training_data/")
    
    # Find all chat CSV files
    data_dir = Path("training_data")
    chat_files = list(data_dir.glob("chat_*.csv"))
    
    # Filter by streamer if specified
    if streamer_filter:
        # Get VOD IDs for this streamer from feature files
        feature_dir = data_dir / "features"
        feature_files = list(feature_dir.glob(f"features_dataset_{streamer_filter}_*.csv"))
        
        if not feature_files:
            print(f"No feature files found for streamer: {streamer_filter}")
            return
            
        # Extract VOD IDs
        vod_ids = set()
        for feat_file in feature_files:
            # Extract VOD ID from filename like "features_dataset_jerma985_2577432038.csv"
            parts = feat_file.stem.split('_')
            if len(parts) >= 4:
                vod_id = parts[-1]  # Last part is VOD ID
                vod_ids.add(vod_id)
        
        # Filter chat files to matching VOD IDs
        chat_files = [f for f in chat_files if f.stem.replace('chat_', '') in vod_ids]
        
        if not chat_files:
            print(f"No chat files found for streamer: {streamer_filter}")
            return
        print(f"Filtering to {streamer_filter} VODs only ({len(chat_files)} VODs)")
    
    if not chat_files:
        print("No chat files found in training_data/")
        return
    
    print(f"Found {len(chat_files)} VOD chat files\n")
    
    # Load model once
    model_pkg = joblib.load(model_path)
    clf = model_pkg['model']
    optimal_threshold = model_pkg.get('optimal_threshold', 0.5)
    feature_names = model_pkg['feature_names']
    
    if threshold is None:
        threshold = optimal_threshold
    
    print(f"Using threshold: {threshold:.2f}\n")
    
    # Process each VOD and collect ALL predictions
    all_predictions = []
    
    for chat_file in tqdm(chat_files, desc="Processing VODs"):
        vod_id = chat_file.stem.replace('chat_', '')
        
        # Load chat
        df_chat = pd.read_csv(chat_file)
        df_chat = df_chat.sort_values('offset_seconds')
        max_offset = df_chat['offset_seconds'].max()
        
        # Extract features
        extractor = FeatureExtractor()
        window_size = 30
        step_size = 10
        
        for current_offset in range(0, int(max_offset - window_size) + 1, step_size):
            window_end = current_offset + window_size
            mask = (df_chat['offset_seconds'] >= current_offset) & (df_chat['offset_seconds'] < window_end)
            window_chat = df_chat[mask]
            
            if len(window_chat) < 5:
                continue
            
            feats = extractor.extract_features(window_chat)
            X = pd.DataFrame([[feats[name] for name in feature_names]], columns=feature_names)
            proba = clf.predict_proba(X)[0, 1]
            
            if proba >= threshold:
                all_predictions.append({
                    'vod_id': vod_id,
                    'timestamp_seconds': current_offset,
                    'timestamp': format_timestamp(current_offset),
                    'score': proba,
                    'msg_count': feats['msg_count'],
                    'msgs_per_sec': feats['msgs_per_sec'],
                    'emote_ratio': feats['emote_ratio'],
                    'caps_ratio': feats['caps_ratio']
                })
    
    # Convert to DataFrame
    predictions_df = pd.DataFrame(all_predictions)
    
    if len(predictions_df) == 0:
        print(f"\nNo predictions above threshold {threshold:.2f}")
        return
    
    print(f"\nFound {len(predictions_df)} predictions across all VODs")
    
    # Deduplicate within each VOD
    print(f"Deduplicating predictions (3-minute window per VOD)...")
    deduped_predictions = []
    
    for vod_id in predictions_df['vod_id'].unique():
        vod_preds = predictions_df[predictions_df['vod_id'] == vod_id]
        vod_preds_deduped = deduplicate_predictions(vod_preds, window_minutes=3)
        deduped_predictions.append(vod_preds_deduped)
    
    predictions_df = pd.concat(deduped_predictions, ignore_index=True)
    print(f"After deduplication: {len(predictions_df)} predictions\n")
    
    # Get top N across ALL VODs
    predictions_df = predictions_df.sort_values('score', ascending=False).head(top_n)
    
    # Output
    print(f"Top {len(predictions_df)} Moments Across All VODs:")
    print("=" * 100)
    
    for idx, row in predictions_df.iterrows():
        url = f"https://www.twitch.tv/videos/{row['vod_id']}?t={row['timestamp']}"
        print(f"\n{idx+1}. VOD {row['vod_id']} @ {row['timestamp']} (Score: {row['score']:.3f})")
        print(f"   {row['msg_count']:.0f} msgs ({row['msgs_per_sec']:.1f}/s) | "
              f"Emotes: {row['emote_ratio']:.1%} | CAPS: {row['caps_ratio']:.1%}")
        print(f"   {url}")
    
    # Save to CSV
    output_dir = Path("predictions")
    output_dir.mkdir(exist_ok=True)
    output_file = output_dir / f"predictions_all_vods.csv"
    
    predictions_df['twitch_url'] = predictions_df.apply(
        lambda row: f"https://www.twitch.tv/videos/{row['vod_id']}?t={row['timestamp']}", axis=1
    )
    
    predictions_df.to_csv(output_file, index=False)
    print(f"\nSaved predictions to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Apply trained model to a VOD and output predicted clip moments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Predict on a specific VOD
  python ml/predict_vod.py 2624604114
  
  # Get top 30 predictions
  python ml/predict_vod.py 2624604114 --top 30
  
  # Use custom threshold
  python ml/predict_vod.py 2624604114 --threshold 0.15 --top 50
        """
    )
    
    parser.add_argument("vod_id", nargs='?', default=None, help="Twitch VOD ID (or use --all for all VODs)")
    parser.add_argument("--all", action="store_true",
                       help="Process ALL VODs in training_data/ and show top moments")
    parser.add_argument("--model", default="models/detector_v1.pkl", 
                       help="Path to trained model (default: models/detector_v1.pkl)")
    parser.add_argument("--threshold", type=float, default=None,
                       help="Prediction threshold (default: use model's optimal)")
    parser.add_argument("--top", type=int, default=20,
                       help="Number of top predictions to show (default: 20)")
    parser.add_argument("--streamer", type=str, default=None,
                       help="Filter predictions to specific streamer (e.g., 'jerma985')")
    
    args = parser.parse_args()
    
    # Validate model exists
    if not Path(args.model).exists():
        print(f"Model not found: {args.model}")
        print(f"   Train a model first with: python ml/train.py")
        return
    
    # Process all VODs or single VOD
    if args.all:
        process_all_vods(args.model, args.threshold, args.top, args.streamer)
    else:
        if not args.vod_id:
            print("Please provide a VOD ID or use --all flag")
            print("   Example: python ml/predict_vod.py 2624604114")
            print("   Example: python ml/predict_vod.py --all --top 50")
            return
        predict_vod(args.vod_id, args.model, args.threshold, args.top)


if __name__ == "__main__":
    main()
