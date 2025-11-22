"""
Training data builder - combines chat logs and clip events into labeled dataset
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import argparse
import sys

def load_chat_log(filepath: str) -> pd.DataFrame:
    """
    Load chat log CSV and preprocess timestamps
    """
    df = pd.read_csv(filepath)
    # Ensure timestamp is datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    # Ensure we have unix_timestamp
    if 'unix_timestamp' not in df.columns:
        df['unix_timestamp'] = df['timestamp'].astype(int) / 10**9
    return df

def load_clip_log(filepath: str) -> pd.DataFrame:
    """
    Load clip log CSV and preprocess timestamps
    """
    df = pd.read_csv(filepath)
    # Ensure created_at is datetime
    # Handle potential 'Z' timezone indicator if read_csv didn't parse it automatically
    df['created_at'] = pd.to_datetime(df['created_at'])
    return df

def build_dataset(
    chat_file: str, 
    clip_file: str, 
    output_file: str, 
    window_size: int = 30, 
    step_size: int = 10
):
    """
    Combine chat and clips into labeled sliding windows
    
    Args:
        chat_file: Path to chat CSV
        clip_file: Path to clip CSV
        output_file: Path to save labeled dataset
        window_size: Size of time window in seconds
        step_size: Step size for sliding window in seconds
    """
    print(f"Loading chat log: {chat_file}")
    chat_df = load_chat_log(chat_file)
    print(f"Loaded {len(chat_df)} messages")
    
    print(f"Loading clip log: {clip_file}")
    clip_df = load_clip_log(clip_file)
    print(f"Loaded {len(clip_df)} clips")
    
    # Sort by time
    chat_df = chat_df.sort_values('timestamp')
    clip_df = clip_df.sort_values('created_at')
    
    if chat_df.empty:
        print("Error: Chat log is empty")
        return

    start_time = chat_df['timestamp'].min()
    end_time = chat_df['timestamp'].max()
    
    print(f"Data range: {start_time} to {end_time}")
    print(f"Duration: {end_time - start_time}")
    
    # Create windows
    windows = []
    current_time = start_time
    
    # Pre-calculate clip timestamps for faster lookup
    clip_times = clip_df['created_at'].values
    
    print("Generating labeled windows...")
    
    while current_time + timedelta(seconds=window_size) <= end_time:
        window_end = current_time + timedelta(seconds=window_size)
        
        # 1. Get messages in this window
        mask = (chat_df['timestamp'] >= current_time) & (chat_df['timestamp'] < window_end)
        window_msgs = chat_df[mask]
        
        # 2. Check if any clip was created in this window (or slightly after)
        # We look for clips created during the window or up to 15s after (reaction time)
        # Adjust this logic based on observation: do clips happen AFTER the funny moment? Yes.
        # So if a clip is created at T, the "funny moment" was likely T-30s to T.
        # So if our window is [T-30, T], and a clip is created at T, that's a positive label.
        
        # Let's define: A window is POSITIVE if a clip was created between window_end and window_end + 30s
        # This means the chat IN the window likely caused the clip creation shortly after.
        
        # Reaction window: [window_end, window_end + 30s]
        reaction_start = window_end
        reaction_end = window_end + timedelta(seconds=30)
        
        # Check for clips in reaction window
        # Using numpy for speed
        reaction_start_np = np.datetime64(reaction_start)
        reaction_end_np = np.datetime64(reaction_end)
        
        has_clip = np.any((clip_times >= reaction_start_np) & (clip_times <= reaction_end_np))
        
        # Basic features (we will do full feature extraction in ml/features.py later)
        # For now, we just save the raw window metadata and the label
        # We can also save the message count as a sanity check
        
        windows.append({
            'window_start': current_time.isoformat(),
            'window_end': window_end.isoformat(),
            'message_count': len(window_msgs),
            'unique_chatters': window_msgs['username'].nunique(),
            'is_clip': 1 if has_clip else 0
        })
        
        current_time += timedelta(seconds=step_size)
        
    # Convert to DataFrame
    result_df = pd.DataFrame(windows)
    
    # Save
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_file, index=False)
    
    print(f"\nGenerated {len(result_df)} windows")
    print(f"Positive samples (clips): {result_df['is_clip'].sum()}")
    print(f"Negative samples: {len(result_df) - result_df['is_clip'].sum()}")
    print(f"Saved to: {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Build labeled training data from logs")
    parser.add_argument("chat_log", help="Path to chat CSV log")
    parser.add_argument("clip_log", help="Path to clip CSV log")
    parser.add_argument("--output", "-o", default="training_data/dataset.csv", help="Output path")
    parser.add_argument("--window", "-w", type=int, default=30, help="Window size in seconds")
    parser.add_argument("--step", "-s", type=int, default=10, help="Step size in seconds")
    
    args = parser.parse_args()
    
    build_dataset(
        args.chat_log,
        args.clip_log,
        args.output,
        args.window,
        args.step
    )

if __name__ == "__main__":
    main()
