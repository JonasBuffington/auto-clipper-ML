"""
Twitch API client wrapper for clip detection and broadcaster info
"""

import os
import time
import requests
from typing import Optional, List, Dict, Any
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class TwitchClient:
    """
    Wrapper for Twitch Helix API
    Handles authentication and common API calls
    """
    
    def __init__(self, client_id: Optional[str] = None, client_secret: Optional[str] = None):
        """
        Initialize Twitch API client
        
        Args:
            client_id: Twitch application client ID (or set TWITCH_CLIENT_ID env var)
            client_secret: Twitch application client secret (or set TWITCH_CLIENT_SECRET env var)
        """
        self.client_id = client_id or os.getenv("TWITCH_CLIENT_ID")
        self.client_secret = client_secret or os.getenv("TWITCH_CLIENT_SECRET")
        
        if not self.client_id or not self.client_secret:
            raise ValueError(
                "Twitch credentials required. "
                "Set TWITCH_CLIENT_ID and TWITCH_CLIENT_SECRET environment variables "
                "or pass as arguments."
            )
        
        self.access_token: Optional[str] = None
        self.token_expires_at: float = 0
        self.base_url = "https://api.twitch.tv/helix"
        
    def _get_access_token(self) -> str:
        """
        Get OAuth access token using client credentials flow
        Caches token and refreshes when expired
        """
        # Return cached token if still valid
        if self.access_token and time.time() < self.token_expires_at:
            return self.access_token
        
        # Request new token
        url = "https://id.twitch.tv/oauth2/token"
        params = {
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "grant_type": "client_credentials"
        }
        
        response = requests.post(url, params=params)
        response.raise_for_status()
        
        data = response.json()
        self.access_token = data["access_token"]
        self.token_expires_at = time.time() + data["expires_in"] - 300  # 5 min buffer
        
        return self.access_token
    
    def _make_request(self, endpoint: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Make authenticated request to Twitch API
        
        Args:
            endpoint: API endpoint (e.g., "/clips", "/users")
            params: Query parameters
            
        Returns:
            JSON response data
        """
        token = self._get_access_token()
        headers = {
            "Client-ID": self.client_id,
            "Authorization": f"Bearer {token}"
        }
        
        url = f"{self.base_url}{endpoint}"
        response = requests.get(url, headers=headers, params=params or {})
        response.raise_for_status()
        
        return response.json()
    
    def get_user(self, username: str) -> Dict[str, Any]:
        """
        Get user information by username
        
        Args:
            username: Twitch username (login name)
            
        Returns:
            User data including broadcaster_id
        """
        data = self._make_request("/users", {"login": username})
        
        if not data.get("data"):
            raise ValueError(f"User '{username}' not found")
        
        return data["data"][0]
    
    def get_broadcaster_id(self, username: str) -> str:
        """
        Get broadcaster ID from username
        
        Args:
            username: Twitch username
            
        Returns:
            Broadcaster ID (numeric string)
        """
        user = self.get_user(username)
        return user["id"]
    
    def get_clips(
        self, 
        broadcaster_id: str, 
        started_at: Optional[str] = None,
        ended_at: Optional[str] = None,
        first: int = 20
    ) -> List[Dict[str, Any]]:
        """
        Get clips for a broadcaster
        
        Args:
            broadcaster_id: Broadcaster ID (from get_broadcaster_id)
            started_at: RFC3339 timestamp for start of period
            ended_at: RFC3339 timestamp for end of period
            first: Number of clips to return (max 100)
            
        Returns:
            List of clip objects
        """
        params = {
            "broadcaster_id": broadcaster_id,
            "first": min(first, 100)
        }
        
        if started_at:
            params["started_at"] = started_at
        if ended_at:
            params["ended_at"] = ended_at
        
        data = self._make_request("/clips", params)
        return data.get("data", [])
    
    def get_stream(self, broadcaster_id: str) -> Optional[Dict[str, Any]]:
        """
        Get current stream information
        
        Args:
            broadcaster_id: Broadcaster ID
            
        Returns:
            Stream data if live, None if offline
        """
        data = self._make_request("/streams", {"user_id": broadcaster_id})
        streams = data.get("data", [])
        return streams[0] if streams else None
    
    def get_videos(self, broadcaster_id: str, first: int = 5) -> List[Dict[str, Any]]:
        """
        Get recent VODs (archives) for a broadcaster
        
        Args:
            broadcaster_id: Broadcaster ID
            first: Number of videos to return
            
        Returns:
            List of video objects
        """
        params = {
            "user_id": broadcaster_id,
            "type": "archive",
            "first": first
        }
        data = self._make_request("/videos", params)
        return data.get("data", [])

    def is_live(self, broadcaster_id: str) -> bool:
        """
        Check if broadcaster is currently live
        
        Args:
            broadcaster_id: Broadcaster ID
            
        Returns:
            True if live, False if offline
        """
        return self.get_stream(broadcaster_id) is not None


if __name__ == "__main__":
    # Quick test
    client = TwitchClient()
    
    # Test user lookup
    user = client.get_user("xqc")
    print(f"User: {user['display_name']} (ID: {user['id']})")
    
    # Test live status
    is_live = client.is_live(user['id'])
    print(f"Live: {is_live}")
    
    # Test clip retrieval (last 24 hours)
    from datetime import datetime, timedelta
    started_at = (datetime.utcnow() - timedelta(hours=24)).isoformat() + "Z"
    clips = client.get_clips(user['id'], started_at=started_at, first=5)
    print(f"Recent clips: {len(clips)}")
    for clip in clips:
        print(f"  - {clip['title']} (created: {clip['created_at']})")
