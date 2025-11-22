# Technical Learnings from Tier 0

## What We Built & Learned

### ✅ Working Components

**1. Live Chat Connection**
- Direct WebSocket to Twitch IRC: `wss://irc-ws.chat.twitch.tv:443`
- Anonymous connection (no client ID needed)
- ~1-5 msg/s typical, scales to 50+ msg/s on big streamers

**2. VOD Chat Downloads**
- TwitchDownloaderCLI (most reliable)
- Downloads 100k+ messages in ~2 minutes
- Converts to CSV with timestamps

**3. Analysis Pipeline**
- Z-score spike detection works
- Successfully identifies event moments
- Generates visualizations

### ❌ What Didn't Work

**Chat Velocity Alone:**
- Can't distinguish "funny" from "exciting" from "spam"
- Too many false positives (thank-you messages vs quad-kills)
- Community-specific (can't hardcode emotes)

### 🎯 Key Insight

**Twitch clip creation events = perfect ground truth**
- Users already label what's clip-worthy by clipping
- Real-time feedback (know immediately when moment is good)
- Self-learning (model improves as it watches)

---

## Technical Patterns to Preserve

### Connecting to Live Chat

```python
import websockets
import asyncio

async def connect_to_chat(channel, token):
    ws = await websockets.connect('wss://irc-ws.chat.twitch.tv:443')
    await ws.send(f'PASS {token}')
    await ws.send(f'NICK justinfan{int(time.time())}')
    await ws.send(f'JOIN #{channel}')
    
    while True:
        message = await ws.recv()
        # Parse: ':user!user@user.tmi.twitch.tv PRIVMSG #channel :message'
```

**Key Details:**
- OAuth token format: `oauth:xxxxx` (from twitchtokengenerator.com)
- Anonymous works with `justinfan{random_number}`
- PING/PONG required every 5 minutes

### Downloading VOD Chat

**Using TwitchDownloaderCLI:**
```powershell
# Download chat as JSON
TwitchDownloaderCLI.exe chatdownload --id {vod_id} -o chat.json -t 6

# Then convert to CSV with Python
```

**Alternative - Direct Python:**
- `chat-downloader` library (can be unreliable)
- Twitch v5 API deprecated
- TwitchDownloaderCLI is most stable

### Detecting Clip Creation Events

**Twitch API:**
```python
# Poll for new clips (simple approach)
GET /helix/clips?broadcaster_id={id}&started_at={timestamp}

# Returns clips created since timestamp
# Can poll every 30-60 seconds for training data
```

**Required:**
- Twitch App Client ID + Secret
- Get from: https://dev.twitch.tv/console/apps

---

## Data Insights from Testing

### VOD Test Results

**Test 1: jynxzi (5 hour stream, 938k views)**
- 133k chat messages
- Only 2 spikes detected
- Spikes = "thank you" moments (not clip-worthy)
- **Learning**: High-velocity chats need different approach

**Test 2: Medium streamer (variety gaming)**
- Detected: quad-kill, round win, funny death
- Z-scores found events, but couldn't rank quality
- **Learning**: Need context (sentiment, content type)

**Test 3: squeex (2 hour stream)**
- 27k messages, 61 spikes detected
- Spike rate: 0.47/minute
- **Learning**: Threshold too sensitive OR chat very active

### Feature Patterns Observed

**Clip-worthy moments had:**
- Sudden velocity spike (not gradual)
- Diverse emotes (not single emote spam)
- Unique chatters joining (lurkers reacting)
- Sustained activity (10-30s, not just 1-2s)

**Non-clip moments had:**
- Gradual rise (stream starting, slow build)
- Repetitive messages (copypasta, spam)
- Single emote floods
- Very brief spikes (<5s)

---

## Architecture Decisions

### What to Keep

1. **CSV-based data format** - Easy to analyze, visualize, train on
2. **Feature extraction abstraction** - Chat → features → model
3. **Unified CLI pattern** - One command for everything

### What to Change

1. **Remove hardcoded emote detection** - Let model learn
2. **Add real-time clip event monitoring** - Training signal
3. **Simplify to 10-15 core features** - Start simple, add complexity

---

## Tech Stack Recommendations

### For New Implementation

**Data Collection:**
- `websockets` - Live chat (works perfectly)
- `requests` - Twitch API calls
- `pandas` - Data manipulation

**ML Training:**
- `scikit-learn` - Random Forest (start here)
- `joblib` - Model serialization
- Optional later: `xgboost`, `lightgbm` for better performance

**Analysis:**
- `numpy` - Math operations
- `matplotlib` - Visualizations (keep for debugging)

**Don't Need:**
- ~~`twitchio`~~ - Too complex, direct WebSocket better
- ~~`chat-downloader`~~ - Unreliable, use TwitchDownloaderCLI
- ~~`vader-sentiment`~~ - Not needed if model learns patterns

---

## File Structure for New Repo

```
auto-clip-ml/
├── data_collection/
│   ├── monitor_live_stream.py    # Watch stream + log chat
│   ├── detect_clip_events.py     # Poll Twitch for clips
│   └── build_training_data.py    # Combine into labeled dataset
│
├── ml/
│   ├── features.py                # Extract chat features
│   ├── train.py                   # Train Random Forest
│   └── predict.py                 # Real-time inference
│
├── utils/
│   ├── twitch_client.py          # Twitch API wrapper
│   └── chat_parser.py            # IRC message parsing
│
├── models/                        # Saved .pkl files
├── training_data/                 # Labeled CSVs
└── cli.py                         # Unified interface
```

---

## Estimated Complexity Breakdown

### Phase 1: Data Collection (1 week)
- **Easy**: Live chat connection (2 hours) - we already did this
- **Easy**: Clip event polling (3 hours) - simple API calls
- **Medium**: Training data builder (8 hours) - combines both

### Phase 2: ML Training (1 week)
- **Easy**: Feature extraction (4 hours) - basic math
- **Medium**: Model training (6 hours) - sklearn boilerplate
- **Medium**: Evaluation pipeline (6 hours) - test framework

### Phase 3: Production (1 week)
- **Medium**: Real-time inference (8 hours) - integrate with chat logger
- **Easy**: CLI commands (4 hours) - argument parsing
- **Hard**: Video buffering (future) - save actual clips

**Total: 2-3 weeks to working ML detector (no video yet)**

---

## Success Metrics from Tier 0

**Baseline (Z-Score Only):**
- Precision: 40-50%
- Recall: 60-70%
- Works for medium streamers, fails for mega/small

**ML Target:**
- Precision: 70%+ (most detections are good)
- Recall: 80%+ (catch most clips)
- Generalizes across streamer sizes

**Validation Strategy:**
1. Collect 10 hours of training data
2. Train on 8 hours, test on 2 hours
3. Manually check: do predictions match actual clips?
4. Iterate on features until >70% precision
