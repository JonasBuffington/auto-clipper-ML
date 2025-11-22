"""
VOD Data Miner
Downloads chat logs from past broadcasts and combines them with clip events
to generate labeled training data.
"""

import os
import sys
import csv
import re
import argparse
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from utils.twitch_client import TwitchClient
from dotenv import load_dotenv

load_dotenv()

def parse_duration(duration_str: str) -> int:
    """Parse Twitch duration string (e.g. '1h30m10s') to seconds"""
    total_seconds = 0
    match = re.search(r'(\d+)h', duration_str)
    if match:
        total_seconds += int(match.group(1)) * 3600
    match = re.search(r'(\d+)m', duration_str)
    if match:
        total_seconds += int(match.group(1)) * 60
    match = re.search(r'(\d+)s', duration_str)
    if match:
        total_seconds += int(match.group(1))
    return total_seconds

from utils.twitch_downloader import TwitchDownloader

class VodMiner:
    def __init__(self, output_dir: str = "training_data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.client = TwitchClient()
        # Check for TwitchDownloaderCLI in tools directory
        self.downloader = TwitchDownloader("tools/TwitchDownloaderCLI.exe")
        
    def mine_channel(self, channel_name: str, limit: int = 5):
        """Mine recent VODs for a channel"""
        # Check if downloader is available
        if not self.downloader.verify_install():
            print("Error: TwitchDownloaderCLI.exe not found!")
            print("Please download it from: https://github.com/lay295/TwitchDownloader/releases")
            print("And place it in the project root directory.")
            return

        print(f"\n=== Mining VODs for {channel_name} ===")
        
        try:
            broadcaster_id = self.client.get_broadcaster_id(channel_name)
        except Exception as e:
            print(f"Error finding user {channel_name}: {e}")
            return

        print(f"Fetching last {limit} VODs...")
        vods = self.client.get_videos(broadcaster_id, first=limit)
        
        if not vods:
            print("No VODs found.")
            return
            
        print(f"Found {len(vods)} VODs.")
        
        for vod in vods:
            self.process_vod(vod, channel_name, broadcaster_id)
            
    def process_vod(self, vod: Dict[str, Any], channel_name: str, broadcaster_id: str):
        """Process a single VOD"""
        vod_id = vod["id"]
        title = vod["title"]
        created_at_str = vod["created_at"]
        duration_str = vod["duration"]
        
        print(f"\n--- Processing VOD {vod_id} ---")
        print(f"Title: {title}")
        print(f"Date: {created_at_str}")
        
        # Calculate time window for clips
        created_at = datetime.fromisoformat(created_at_str.replace("Z", "+00:00"))
        duration_seconds = parse_duration(duration_str)
        ended_at = created_at + timedelta(seconds=duration_seconds)
        clip_end_time = ended_at + timedelta(hours=1)
        
        dataset_file = self.output_dir / f"dataset_{channel_name}_{vod_id}.csv"
        if dataset_file.exists():
            print(f"Dataset already exists: {dataset_file}")
            return

        # 1. Download Chat
        chat_file = self.output_dir / f"chat_{vod_id}.csv"
        json_file = self.output_dir / f"chat_{vod_id}.json"
        
        if not chat_file.exists():
            print("Downloading chat... (this may take a while)")
            try:
                # Download as JSON first
                if not json_file.exists():
                    self.downloader.download_chat(vod_id, json_file)
                
                # Convert to CSV
                print("Converting to CSV...")
                self.downloader.convert_json_to_csv(json_file, chat_file)
                
                # Clean up JSON to save space (unless --keep-json flag)
                # Each JSON is ~140-350MB, CSV is only ~5-10MB
                if not getattr(self, 'keep_json', False):
                    print(f"Removing JSON file to save space ({json_file.stat().st_size / 1024 / 1024:.1f} MB)")
                    json_file.unlink()
                else:
                    print(f"Keeping JSON file (--keep-json flag set)")
                
            except Exception as e:
                print(f"Failed to download chat: {e}")
                return
        else:
            print(f"Using existing chat log: {chat_file}")
            
        # 2. Fetch Clips
        print("Fetching clips...")
        clips = self.fetch_clips_for_vod(broadcaster_id, vod_id, created_at, clip_end_time)
        
        # Filter clips by view count (only keep high-quality clips)
        min_views = 50
        clips_before = len(clips)
        clips = [c for c in clips if c.get('view_count', 0) >= min_views]
        clips_after = len(clips)
        
        print(f"Found {clips_before} clips total, {clips_after} with {min_views}+ views (filtered {clips_before - clips_after})")
        
        if not clips:
            print(f"No clips with {min_views}+ views found for this VOD. Skipping dataset generation.")
            return
        
        # 3. Build Dataset
        print("Building labeled dataset...")
        self.build_dataset(chat_file, clips, dataset_file)
        
    def download_chat(self, vod_id: str, output_file: Path):
        """Deprecated: Use self.downloader instead"""
        pass

    def fetch_clips_for_vod(self, broadcaster_id: str, vod_id: str, start_time: datetime, end_time: datetime) -> List[Dict[str, Any]]:
        """Fetch clips and filter by video_id"""
        all_clips = []
        cursor = None
        
        # Convert to ISO strings for API
        start_str = start_time.isoformat().replace("+00:00", "Z")
        end_str = end_time.isoformat().replace("+00:00", "Z")
        
        # Pagination loop
        while True:
            params = {
                "broadcaster_id": broadcaster_id,
                "started_at": start_str,
                "ended_at": end_str,
                "first": 100
            }
            if cursor:
                params["after"] = cursor
                
            data = self.client._make_request("/clips", params)
            clips = data.get("data", [])
            cursor = data.get("pagination", {}).get("cursor")
            
            for clip in clips:
                if clip["video_id"] == vod_id:
                    all_clips.append(clip)
            
            if not cursor or not clips:
                break
                
        return all_clips

    def build_dataset(self, chat_file: Path, clips: List[Dict[str, Any]], output_file: Path, window_size: int = 30, step_size: int = 10):
        """Combine chat and clips into labeled windows"""
        df = pd.read_csv(chat_file)
        
        if df.empty:
            return

        max_offset = df['offset_seconds'].max()
        
        # Get clip offsets
        clip_offsets = []
        for clip in clips:
            if clip.get("vod_offset") is not None:
                clip_offsets.append(clip["vod_offset"])
        
        clip_offsets = np.array(clip_offsets)
        clip_offsets.sort()
        
        windows = []
        current_offset = 0
        
        while current_offset + window_size <= max_offset:
            window_end = current_offset + window_size
            
            # Get messages in window
            mask = (df['offset_seconds'] >= current_offset) & (df['offset_seconds'] < window_end)
            window_msgs = df[mask]
            
            # Check for clips in reaction window (next 30s)
            reaction_start = window_end
            reaction_end = window_end + 30
            
            # Count how many clips in this window (for sample weighting)
            clips_in_window = np.sum((clip_offsets >= reaction_start) & (clip_offsets <= reaction_end))
            has_clip = clips_in_window > 0
            
            windows.append({
                'vod_offset_start': current_offset,
                'vod_offset_end': window_end,
                'message_count': len(window_msgs),
                'unique_chatters': window_msgs['username'].nunique(),
                'is_clip': 1 if has_clip else 0,
                'clip_count': int(clips_in_window)  # For sample weighting
            })
            
            current_offset += step_size
            
        result_df = pd.DataFrame(windows)
        result_df.to_csv(output_file, index=False)
        
        print(f"Generated {len(result_df)} windows")
        print(f"Positive samples: {result_df['is_clip'].sum()}")
        print(f"Saved to: {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Mine VODs for training data")
    parser.add_argument("channel", help="Twitch channel name")
    parser.add_argument("--limit", type=int, default=1, help="Number of VODs to mine")
    parser.add_argument("--keep-json", action="store_true", 
                       help="Keep JSON files after conversion (uses ~140MB per VOD)")
    
    args = parser.parse_args()
    
    miner = VodMiner()
    miner.keep_json = args.keep_json  # Pass flag to miner
    miner.mine_channel(args.channel, args.limit)

if __name__ == "__main__":
    main()
