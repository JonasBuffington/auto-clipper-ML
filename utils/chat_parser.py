"""
IRC chat message parser for Twitch
Handles PRIVMSG parsing and user/message extraction
"""

import re
from typing import Optional, Dict, Any
from dataclasses import dataclass
from datetime import datetime


@dataclass
class ChatMessage:
    """Represents a parsed Twitch chat message"""
    username: str
    message: str
    channel: str
    timestamp: datetime
    tags: Dict[str, str]
    
    def __repr__(self) -> str:
        return f"[{self.timestamp.strftime('%H:%M:%S')}] {self.username}: {self.message}"


class ChatParser:
    """
    Parses Twitch IRC messages
    
    Twitch IRC message format:
    @badge-info=;badges=;client-nonce=xxx;color=#HEX;display-name=User;emotes=;
    first-msg=0;flags=;id=xxx;mod=0;returning-chatter=0;room-id=123;
    subscriber=0;tmi-sent-ts=1234567890;turbo=0;user-id=123;user-type= 
    :user!user@user.tmi.twitch.tv PRIVMSG #channel :message text
    """
    
    # Regex patterns
    PRIVMSG_PATTERN = re.compile(
        r"^(?:@(?P<tags>[^ ]+) )?:(?P<user>[^!]+)![^@]+@[^ ]+ "
        r"PRIVMSG #(?P<channel>[^ ]+) :(?P<message>.+)$"
    )
    
    @staticmethod
    def parse_tags(tag_string: str) -> Dict[str, str]:
        """
        Parse IRCv3 tags
        
        Args:
            tag_string: Raw tag string (e.g., "key1=val1;key2=val2")
            
        Returns:
            Dictionary of tag key-value pairs
        """
        if not tag_string:
            return {}
        
        tags = {}
        for tag in tag_string.split(";"):
            if "=" in tag:
                key, value = tag.split("=", 1)
                tags[key] = value
        
        return tags
    
    @classmethod
    def parse_message(cls, raw_message: str) -> Optional[ChatMessage]:
        """
        Parse a raw IRC PRIVMSG into a ChatMessage object
        
        Args:
            raw_message: Raw IRC message string
            
        Returns:
            ChatMessage object if valid PRIVMSG, None otherwise
        """
        # Remove trailing whitespace
        raw_message = raw_message.strip()
        
        # Match PRIVMSG pattern
        match = cls.PRIVMSG_PATTERN.match(raw_message)
        if not match:
            return None
        
        # Extract components
        tag_string = match.group("tags") or ""
        username = match.group("user")
        channel = match.group("channel")
        message = match.group("message")
        
        # Parse tags
        tags = cls.parse_tags(tag_string)
        
        # Get timestamp from tags or use current time
        timestamp = datetime.now()
        if "tmi-sent-ts" in tags:
            try:
                timestamp = datetime.fromtimestamp(int(tags["tmi-sent-ts"]) / 1000.0)
            except (ValueError, TypeError):
                pass
        
        return ChatMessage(
            username=username,
            message=message,
            channel=channel,
            timestamp=timestamp,
            tags=tags
        )
    
    @staticmethod
    def is_ping(raw_message: str) -> bool:
        """Check if message is a PING"""
        return raw_message.strip().startswith("PING")
    
    @staticmethod
    def get_pong_response(raw_message: str) -> str:
        """Generate PONG response for a PING message"""
        return raw_message.replace("PING", "PONG", 1)


if __name__ == "__main__":
    # Test parsing
    parser = ChatParser()
    
    # Test PRIVMSG
    test_msg = (
        "@badge-info=;badges=;color=#FF0000;display-name=TestUser;"
        "emotes=;first-msg=0;flags=;id=abc123;mod=0;room-id=12345;"
        "subscriber=0;tmi-sent-ts=1700000000000;turbo=0;user-id=67890;user-type= "
        ":testuser!testuser@testuser.tmi.twitch.tv PRIVMSG #testchannel :Hello world!"
    )
    
    msg = parser.parse_message(test_msg)
    if msg:
        print(msg)
        print(f"Tags: {msg.tags}")
    
    # Test PING
    ping = "PING :tmi.twitch.tv"
    print(f"\nIs PING: {parser.is_ping(ping)}")
    print(f"PONG response: {parser.get_pong_response(ping)}")
