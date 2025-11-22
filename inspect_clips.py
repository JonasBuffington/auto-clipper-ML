"""
Inspect clip metadata to see if we can link them to VODs
"""
import os
import json
from utils.twitch_client import TwitchClient
from dotenv import load_dotenv

load_dotenv()

def inspect_clips(channel_name):
    client = TwitchClient()
    broadcaster_id = client.get_broadcaster_id(channel_name)
    
    from datetime import datetime, timedelta
    started_at = (datetime.utcnow() - timedelta(hours=24)).isoformat() + "Z"
    print(f"Fetching clips for {channel_name} since {started_at}...")
    clips = client.get_clips(broadcaster_id, started_at=started_at, first=5)
    
    if not clips:
        print("No clips found.")
        return

    print(f"\nFound {len(clips)} clips. Inspecting first one:")
    clip = clips[0]
    
    # Print all fields to see what we have
    print(json.dumps(clip, indent=2))
    
    # Check specifically for VOD linking info
    print("\nVOD Linking Info:")
    print(f"Video ID: {clip.get('video_id')}")
    print(f"VOD Offset: {clip.get('vod_offset')}")

if __name__ == "__main__":
    # Use a channel known for having clips/VODs
    inspect_clips("xqc")
