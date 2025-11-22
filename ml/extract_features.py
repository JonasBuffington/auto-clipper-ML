"""
Feature Extraction Script
Runs the FeatureExtractor on all raw datasets in training_data/
and saves the processed feature matrices.
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from ml.features import FeatureExtractor

def process_dataset(input_file: Path, output_file: Path):
    print(f"Processing {input_file.name}...")
    
    # Load raw dataset
    # Columns: vod_offset_start, vod_offset_end, message_count, unique_chatters, is_clip
    # WAIT! The raw dataset only has summary stats?
    # No, mine_vods.py output `dataset_...csv` has summary stats.
    # BUT `features.py` needs the RAW CHAT MESSAGES to calculate Gini, Sentiment, etc.
    
    # We need to link the `dataset_...csv` (labels) back to the `chat_...csv` (raw text).
    # The `dataset_...csv` has `vod_offset_start` and `vod_offset_end`.
    # We can use those to slice the `chat_...csv`.
    
    # 1. Identify the corresponding chat file
    # Filename format: dataset_{channel}_{vod_id}.csv
    # Chat format: chat_{vod_id}.csv
    
    filename_parts = input_file.stem.split('_')
    vod_id = filename_parts[-1]
    chat_file = input_file.parent / f"chat_{vod_id}.csv"
    
    if not chat_file.exists():
        print(f"Error: Chat file not found for {input_file.name} (Expected: {chat_file})")
        return

    # 2. Load Data
    df_labels = pd.read_csv(input_file)
    df_chat = pd.read_csv(chat_file)
    
    # Ensure chat is sorted by offset
    df_chat = df_chat.sort_values('offset_seconds')
    
    # 3. Initialize Extractor
    extractor = FeatureExtractor()
    
    feature_rows = []
    
    # 4. Iterate through windows and extract features
    # This can be slow, so we use tqdm
    for _, row in tqdm(df_labels.iterrows(), total=len(df_labels), desc="Extracting features"):
        start = row['vod_offset_start']
        end = row['vod_offset_end']
        label = row['is_clip']
        
        # Slice chat dataframe for this window
        # We use searchsorted for speed if possible, but boolean mask is easier for now
        mask = (df_chat['offset_seconds'] >= start) & (df_chat['offset_seconds'] < end)
        window_chat = df_chat[mask]
        
        # Extract features
        feats = extractor.extract_features(window_chat)
        
        # Add label and metadata
        feats['is_clip'] = label
        feats['vod_id'] = vod_id
        feats['window_start'] = start
        
        # Add clip_count if available (for sample weighting in training)
        if 'clip_count' in row:
            feats['clip_count'] = row['clip_count']
        else:
            # Legacy datasets won't have this column
            feats['clip_count'] = 1 if label == 1 else 0
        
        feature_rows.append(feats)
        
    # 5. Save Feature Matrix
    df_features = pd.DataFrame(feature_rows)
    df_features.to_csv(output_file, index=False)
    print(f"Saved features to {output_file}")

def main():
    data_dir = Path("training_data")
    output_dir = Path("training_data/features")
    output_dir.mkdir(exist_ok=True)
    
    # Find all dataset files
    dataset_files = list(data_dir.glob("dataset_*.csv"))
    
    if not dataset_files:
        print("No dataset files found in training_data/")
        return
        
    print(f"Found {len(dataset_files)} datasets.")
    
    for f in dataset_files:
        output_file = output_dir / f"features_{f.name}"
        process_dataset(f, output_file)

if __name__ == "__main__":
    main()
