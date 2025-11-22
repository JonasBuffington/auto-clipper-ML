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
        
        # 3. Content Features
        messages = window_df['message'].fillna("").astype(str).tolist()
        
        # Length
        features['avg_msg_length'] = np.mean([len(m) for m in messages])
        
        # Caps Lock (Excitement)
        caps_count = sum(1 for m in messages if m.isupper() and len(m) > 2)
        features['caps_ratio'] = caps_count / msg_count
        
        # Questions (Curiosity/Confusion)
        question_count = sum(1 for m in messages if '?' in m)
        features['question_ratio'] = question_count / msg_count
        
        # Emotes (Heuristic)
        # We count words that look like emotes
        total_words = 0
        emote_words = 0
        all_words = []
        
        for m in messages:
            words = m.split()
            total_words += len(words)
            for w in words:
                if re.match(EMOTE_REGEX, w):
                    emote_words += 1
                all_words.append(w)
                
        features['emote_ratio'] = (emote_words / total_words) if total_words > 0 else 0
        
        # 4. Diversity (Gini Coefficient of words)
        # If everyone says "LUL", diversity is low (high concentration).
        # If everyone says different things, diversity is high.
        if all_words:
            word_counts = list(Counter(all_words).values())
            features['gini_coefficient'] = self._gini(np.array(word_counts))
        else:
            features['gini_coefficient'] = 0.0
            
        # 5. Sentiment (Simple Dictionary Approach)
        # VADER is too slow, so we use a custom set of Twitch-specific words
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

