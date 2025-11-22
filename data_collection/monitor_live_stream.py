"""
Live stream monitor - connects to Twitch IRC and logs chat messages
"""

import asyncio
import websockets
import time
import csv
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from utils.chat_parser import ChatParser


class LiveStreamMonitor:
    """
    Monitors a Twitch stream's chat in real-time
    Logs all messages to CSV for analysis
    """
    
    IRC_URL = "wss://irc-ws.chat.twitch.tv:443"
    
    def __init__(self, channel: str, output_dir: str = "logs"):
        """
        Initialize stream monitor
        
        Args:
            channel: Twitch channel name (without #)
            output_dir: Directory to save chat logs
        """
        self.channel = channel.lower().strip()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.parser = ChatParser()
        self.websocket: Optional[websockets.WebSocketClientProtocol] = None
        self.is_running = False
        
        # Generate output filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = self.output_dir / f"{self.channel}_{timestamp}.csv"
        
        # CSV file handle
        self.csv_file = None
        self.csv_writer = None
        
    async def connect(self):
        """Establish connection to Twitch IRC"""
        print(f"Connecting to Twitch IRC for #{self.channel}...")
        
        # Connect to WebSocket
        self.websocket = await websockets.connect(self.IRC_URL)
        
        # Anonymous login (no OAuth needed for reading)
        nick = f"justinfan{int(time.time())}"
        await self.websocket.send(f"NICK {nick}")
        await self.websocket.send(f"JOIN #{self.channel}")
        
        # Request tags (for timestamps and metadata)
        await self.websocket.send("CAP REQ :twitch.tv/tags")
        
        print(f"Connected to #{self.channel} as {nick}")
        
    def _init_csv(self):
        """Initialize CSV log file"""
        self.csv_file = open(self.log_file, "w", newline="", encoding="utf-8")
        self.csv_writer = csv.writer(self.csv_file)
        
        # Write header
        self.csv_writer.writerow([
            "timestamp",
            "unix_timestamp",
            "username",
            "message",
            "user_id",
            "display_name"
        ])
        
        print(f"Logging to: {self.log_file}")
        
    def _log_message(self, msg):
        """Write parsed message to CSV"""
        if not self.csv_writer:
            return
        
        self.csv_writer.writerow([
            msg.timestamp.isoformat(),
            msg.timestamp.timestamp(),
            msg.username,
            msg.message,
            msg.tags.get("user-id", ""),
            msg.tags.get("display-name", msg.username)
        ])
        
        # Flush periodically (every message for now)
        self.csv_file.flush()
        
    async def monitor(self, duration_seconds: Optional[int] = None):
        """
        Start monitoring chat
        
        Args:
            duration_seconds: How long to monitor (None = indefinite)
        """
        await self.connect()
        self._init_csv()
        
        self.is_running = True
        start_time = time.time()
        message_count = 0
        
        try:
            while self.is_running:
                # Check duration limit
                if duration_seconds and (time.time() - start_time) > duration_seconds:
                    print(f"\nMonitoring duration reached ({duration_seconds}s)")
                    break
                
                # Receive message with timeout
                try:
                    raw_message = await asyncio.wait_for(
                        self.websocket.recv(),
                        timeout=1.0
                    )
                except asyncio.TimeoutError:
                    continue
                
                # Handle PING
                if self.parser.is_ping(raw_message):
                    pong = self.parser.get_pong_response(raw_message)
                    await self.websocket.send(pong)
                    continue
                
                # Parse and log message
                msg = self.parser.parse_message(raw_message)
                if msg:
                    message_count += 1
                    self._log_message(msg)
                    
                    # Print status every 100 messages
                    if message_count % 100 == 0:
                        elapsed = time.time() - start_time
                        rate = message_count / elapsed if elapsed > 0 else 0
                        print(f"Messages logged: {message_count} ({rate:.1f} msg/s)")
        
        except KeyboardInterrupt:
            print("\n\nMonitoring stopped by user")
        
        finally:
            await self.cleanup()
            
        print(f"\nTotal messages logged: {message_count}")
        print(f"Log saved to: {self.log_file}")
        
    async def cleanup(self):
        """Close connections and files"""
        self.is_running = False
        
        if self.websocket:
            await self.websocket.close()
        
        if self.csv_file:
            self.csv_file.close()


async def main():
    """CLI entry point for testing"""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python monitor_live_stream.py <channel> [duration_seconds]")
        print("Example: python monitor_live_stream.py xqc 3600")
        sys.exit(1)
    
    channel = sys.argv[1]
    duration = int(sys.argv[2]) if len(sys.argv) > 2 else None
    
    monitor = LiveStreamMonitor(channel)
    await monitor.monitor(duration_seconds=duration)


if __name__ == "__main__":
    asyncio.run(main())
