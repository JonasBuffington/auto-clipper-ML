"""
Clip event detector - polls Twitch API for new clips
"""

import time
import csv
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Any

from utils.twitch_client import TwitchClient


class ClipEventDetector:
    """
    Polls Twitch API for clip creation events
    Logs clip metadata with timestamps
    """
    
    def __init__(self, channel: str, output_dir: str = "logs"):
        """
        Initialize clip detector
        
        Args:
            channel: Twitch channel name
            output_dir: Directory to save clip logs
        """
        self.channel = channel.lower().strip()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.client = TwitchClient()
        self.broadcaster_id: str = ""
        
        # Generate output filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.output_dir / f"{self.channel}_clips_{timestamp}.csv"
        
        # Track seen clips to avoid duplicates
        self.seen_clip_ids = set()
        
    def _init_broadcaster(self):
        """Get broadcaster ID from channel name"""
        print(f"Getting broadcaster ID for {self.channel}...")
        self.broadcaster_id = self.client.get_broadcaster_id(self.channel)
        print(f"Broadcaster ID: {self.broadcaster_id}")
        
    def _init_csv(self):
        """Initialize CSV log file"""
        with open(self.log_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "clip_id",
                "created_at",
                "unix_timestamp",
                "creator_name",
                "title",
                "view_count",
                "duration",
                "url"
            ])
        
        print(f"Logging clips to: {self.log_file}")
        
    def _log_clip(self, clip: Dict[str, Any]):
        """Append clip to CSV log"""
        # Parse timestamp
        created_at = datetime.fromisoformat(clip["created_at"].replace("Z", "+00:00"))
        
        with open(self.log_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                clip["id"],
                clip["created_at"],
                created_at.timestamp(),
                clip["creator_name"],
                clip["title"],
                clip["view_count"],
                clip["duration"],
                clip["url"]
            ])
        
    def detect_clips(
        self,
        poll_interval: int = 30,
        duration_seconds: int = None,
        lookback_hours: int = 1
    ):
        """
        Start polling for clips
        
        Args:
            poll_interval: Seconds between API polls (default 30)
            duration_seconds: How long to run (None = indefinite)
            lookback_hours: How far back to check on first poll
        """
        self._init_broadcaster()
        self._init_csv()
        
        # Set initial time window (lookback period)
        started_at = (datetime.utcnow() - timedelta(hours=lookback_hours)).isoformat() + "Z"
        
        print(f"\nStarting clip detection for #{self.channel}")
        print(f"Poll interval: {poll_interval}s")
        print(f"Initial lookback: {lookback_hours} hour(s)")
        print("Press Ctrl+C to stop\n")
        
        start_time = time.time()
        poll_count = 0
        total_clips = 0
        
        try:
            while True:
                # Check duration limit
                if duration_seconds and (time.time() - start_time) > duration_seconds:
                    print(f"\nDetection duration reached ({duration_seconds}s)")
                    break
                
                poll_count += 1
                
                # Fetch clips created since last check
                try:
                    clips = self.client.get_clips(
                        self.broadcaster_id,
                        started_at=started_at,
                        first=100
                    )
                    
                    # Process new clips
                    new_clips = 0
                    for clip in clips:
                        if clip["id"] not in self.seen_clip_ids:
                            self.seen_clip_ids.add(clip["id"])
                            self._log_clip(clip)
                            new_clips += 1
                            total_clips += 1
                            
                            print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                                  f"NEW CLIP: {clip['title']} by {clip['creator_name']}")
                    
                    if new_clips == 0 and poll_count % 10 == 0:
                        # Status update every 10 polls if no clips
                        elapsed = time.time() - start_time
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                              f"Poll #{poll_count} - No new clips "
                              f"(Total: {total_clips}, Elapsed: {elapsed:.0f}s)")
                    
                    # Update time window for next poll (only look at new clips)
                    started_at = datetime.utcnow().isoformat() + "Z"
                    
                except Exception as e:
                    print(f"Error polling clips: {e}")
                
                # Wait for next poll
                time.sleep(poll_interval)
        
        except KeyboardInterrupt:
            print("\n\nClip detection stopped by user")
        
        print(f"\nTotal clips detected: {total_clips}")
        print(f"Total polls: {poll_count}")
        print(f"Log saved to: {self.log_file}")


def main():
    """CLI entry point"""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python detect_clip_events.py <channel> [poll_interval] [duration_seconds]")
        print("Example: python detect_clip_events.py xqc 30 3600")
        sys.exit(1)
    
    channel = sys.argv[1]
    poll_interval = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    duration = int(sys.argv[3]) if len(sys.argv) > 3 else None
    
    detector = ClipEventDetector(channel)
    detector.detect_clips(
        poll_interval=poll_interval,
        duration_seconds=duration
    )


if __name__ == "__main__":
    main()
