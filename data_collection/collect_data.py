"""
Unified data collection runner
Runs both chat monitor and clip detector in parallel
"""

import asyncio
import sys
import signal
import os
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from data_collection.monitor_live_stream import LiveStreamMonitor
from data_collection.detect_clip_events import ClipEventDetector
from concurrent.futures import ThreadPoolExecutor

async def run_collection(channel: str, duration: int = None):
    """
    Run both monitor and detector
    """
    print(f"Starting data collection for #{channel}")
    if duration:
        print(f"Duration: {duration} seconds")
    
    # Create output directory
    timestamp = os.path.basename(os.getcwd()) # just use current dir context or simple logs
    
    # Initialize components
    monitor = LiveStreamMonitor(channel)
    detector = ClipEventDetector(channel)
    
    # Create tasks
    # Monitor is async
    monitor_task = asyncio.create_task(monitor.monitor(duration_seconds=duration))
    
    # Detector is synchronous (blocking sleep), so run in thread
    loop = asyncio.get_running_loop()
    detector_task = loop.run_in_executor(
        None, 
        lambda: detector.detect_clips(poll_interval=30, duration_seconds=duration)
    )
    
    try:
        # Wait for both
        await asyncio.gather(monitor_task, detector_task)
    except asyncio.CancelledError:
        print("Tasks cancelled")
    finally:
        await monitor.cleanup()

def main():
    if len(sys.argv) < 2:
        print("Usage: python collect_data.py <channel> [duration_seconds]")
        sys.exit(1)
        
    channel = sys.argv[1]
    duration = int(sys.argv[2]) if len(sys.argv) > 2 else None
    
    try:
        asyncio.run(run_collection(channel, duration))
    except KeyboardInterrupt:
        print("\nStopped by user")

if __name__ == "__main__":
    main()
