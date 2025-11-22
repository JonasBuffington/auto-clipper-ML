"""
Feature Extraction Module
Converts raw chat windows into numerical features for the ML model.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Any
from collections import Counter
import re

# Simple emote regex (matches words that are likely emotes: 2+ caps, no lowercase)
# In production, we'd use a real emote list from Twitch API
EMOTE_REGEX = r'\b[A-Z][A-Z0-9]+\b'

class FeatureExtractor:
    def __init__(self):
        pass
        
    def extract_features(self, window_df: pd.DataFrame) -> Dict[str, float]:
        """
        Extract features from a 30-second chat window
        """
        features = {}
        
        # 1. Temporal / Volume Features
        msg_count = len(window_df)
        features['msg_count'] = msg_count
        features['msgs_per_sec'] = msg_count / 30.0
        
        if msg_count == 0:
            # Return zeros for everything else
            return {k: 0.0 for k in [
                'msg_count', 'msgs_per_sec', 'unique_chatters', 'chatter_ratio',
                'avg_msg_length', 'caps_ratio', 'emote_ratio', 'question_ratio',
                'sentiment_score', 'gini_coefficient'
            ]}

        # 2. Engagement Features
        unique_chatters = window_df['username'].nunique()
        features['unique_chatters'] = unique_chatters
        features['chatter_ratio'] = unique_chatters / msg_count # 1.0 = everyone spoke once
        
        # 3. Content Features (analyze only reaction messages)
        messages = window_df['message'].fillna("").astype(str).tolist()
        
        # Filter out non-reaction messages (mentions, commands)
        def is_reaction_message(msg: str) -> bool:
            """Check if message is a pure reaction (not a command or mention)."""
            msg_stripped = msg.strip()
            if not msg_stripped:
                return False
            # Filter commands and mentions
            if msg_stripped.startswith(('@', '/', '!', '$')):
                return False
            return True
        
        reaction_messages = [m for m in messages if is_reaction_message(m)]
        
        # If no reaction messages, return low content scores
        if not reaction_messages:
            features['avg_msg_length'] = 0.0
            features['caps_ratio'] = 0.0
            features['question_ratio'] = 0.0
            features['emote_ratio'] = 0.0
            features['gini_coefficient'] = 0.0
            features['sentiment_score'] = 0.0
            return features
        
        # Length (from reactions only)
        features['avg_msg_length'] = np.mean([len(m) for m in reaction_messages])
        
        # Emote and CAPS detection (separate, no double counting)
        total_words = 0
        emote_words = 0
        caps_words_non_emote = 0  # CAPS words that are NOT emotes
        all_words = []
        
        for m in reaction_messages:
            words = m.split()
            total_words += len(words)
            for w in words:
                is_emote = bool(re.match(EMOTE_REGEX, w))
                if is_emote:
                    emote_words += 1
                elif w.isupper() and len(w) > 1:
                    # CAPS word that's NOT an emote
                    caps_words_non_emote += 1
                all_words.append(w)
        
        # Emote ratio: fraction of words that match emote pattern
        features['emote_ratio'] = (emote_words / total_words) if total_words > 0 else 0
        
        # CAPS ratio: fraction of NON-emote words that are CAPS
        # This avoids double-counting "KEKW" as both emote AND caps
        non_emote_words = total_words - emote_words
        features['caps_ratio'] = (caps_words_non_emote / non_emote_words) if non_emote_words > 0 else 0
        
        # Questions (Curiosity/Confusion) - from reactions only
        question_count = sum(1 for m in reaction_messages if '?' in m)
        features['question_ratio'] = question_count / len(reaction_messages)
        
        # 4. Diversity (Gini Coefficient of words) - from reactions only
        if all_words:
            word_counts = list(Counter(all_words).values())
            features['gini_coefficient'] = self._gini(np.array(word_counts))
        else:
            features['gini_coefficient'] = 0.0
            
        # 5. Sentiment (Simple Dictionary Approach) - from reactions only
        sentiment_score = 0
        if all_words:
            # Simple "Hype" lexicon
            hype_words = {'pog', 'pogchamp', 'lul', 'omega', 'ez', 'clap', 'w', 'win', 'hype', 'omg'}
            # Simple "Negative/Shock" lexicon
            shock_words = {'f', 'rip', 'no', 'l', 'lose', 'wtf', 'bruh', 'cringe', 'fail'}
            
            hype_count = sum(1 for w in all_words if w.lower() in hype_words)
            shock_count = sum(1 for w in all_words if w.lower() in shock_words)
            
            # Normalize by total words
            sentiment_score = (hype_count - shock_count) / len(all_words)
            
        features['sentiment_score'] = sentiment_score
        
        return features

    def _gini(self, array):
        """Calculate the Gini coefficient of a numpy array."""
        # Based on bottom-up integration
        array = array.flatten().astype(float)
        if np.amin(array) < 0:
            array -= np.amin(array) # Values cannot be negative
        array += 0.0000001 # Values cannot be 0
        array = np.sort(array)
        index = np.arange(1, array.shape[0] + 1)
        n = array.shape[0]
        return ((np.sum((2 * index - n  - 1) * array)) / (n * np.sum(array)))

