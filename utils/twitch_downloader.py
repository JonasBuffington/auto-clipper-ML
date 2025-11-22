"""
Wrapper for TwitchDownloaderCLI
https://github.com/lay295/TwitchDownloader
"""

import subprocess
import os
import json
from pathlib import Path
from typing import Optional

class TwitchDownloader:
    def __init__(self, executable_path: str = "TwitchDownloaderCLI.exe"):
        """
        Initialize wrapper
        
        Args:
            executable_path: Path to TwitchDownloaderCLI.exe
        """
        self.exe_path = Path(executable_path)
        
    def verify_install(self) -> bool:
        """Check if executable exists"""
        if not self.exe_path.exists():
            # Try looking in current directory if relative path failed
            if (Path.cwd() / self.exe_path).exists():
                self.exe_path = Path.cwd() / self.exe_path
                return True
            return False
        return True
        
    def download_chat(self, vod_id: str, output_file: Path, embed_images: bool = False):
        """
        Download chat for a VOD
        
        Args:
            vod_id: Twitch VOD ID
            output_file: Path to save JSON/TXT output
            embed_images: Whether to embed emotes (not used for JSON)
        """
        if not self.verify_install():
            raise FileNotFoundError(f"TwitchDownloaderCLI not found at {self.exe_path}")
            
        # Ensure output directory exists
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Construct command
        # TwitchDownloaderCLI chatdownload -u https://twitch.tv/videos/123456 -o chat.json
        url = f"https://www.twitch.tv/videos/{vod_id}"
        cmd = [
            str(self.exe_path),
            "chatdownload",
            "-u", url,
            "-o", str(output_file)
        ]
        
        print(f"Running: {' '.join(cmd)}")
        
        # Run command and let it print directly to console
        # We don't capture output because we want the user to see the progress bar
        result = subprocess.run(
            cmd,
            check=False # We check return code manually
        )
        
        if result.returncode != 0:
            raise RuntimeError(f"TwitchDownloaderCLI failed with code {result.returncode}")
            
        return output_file

    def convert_json_to_csv(self, json_file: Path, csv_file: Path):
        """
        Convert TwitchDownloader JSON format to our CSV format
        """
        import csv
        import json
        from datetime import datetime
        
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        comments = data.get("comments", [])
        
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["offset_seconds", "username", "message"])
            
            for comment in comments:
                offset = comment["content_offset_seconds"]
                username = comment["commenter"]["display_name"]
                message = comment["message"]["body"]
                
                writer.writerow([offset, username, message])
