# ML Architecture: Real-Time Clip Detection

## System Overview

```
[Twitch Stream] → [Chat Monitor] → [Feature Extraction] → [ML Model] → [Clip Decision]
       ↓                ↓                                      ↑
  [Video Buffer]   [Clip Events] ──→ [Training Loop] ────────┘
```

## Components

### 1. Data Collection Layer

**Live Stream Monitor**
- Connects to Twitch IRC (WebSocket)
- Logs all chat messages with timestamps
- Buffers last 5 minutes of video (future)

**Clip Event Detector**
- Polls Twitch API every 30s
- Detects when viewers create clips
- Logs clip timestamp + metadata

**Training Data Builder**
- Combines chat logs + clip events
- Labels 30s windows: `clip_created = 1`, `no_clip = 0`
- Outputs CSV: `[features, label]`

### 2. Feature Engineering

**Core Features (15 total):**

| Category | Features |
|----------|----------|
| Velocity | msgs/sec, acceleration, z-score |
| Engagement | unique_chatters, new_chatters_ratio |
| Content | emote_diversity, emote_concentration, repetition_ratio |
| Temporal | time_since_spike, spike_duration, baseline_deviation |
| Text | avg_msg_length, caps_ratio, punctuation_density |

**No Hardcoded Patterns** - Generic metrics only, model learns what matters.

### 3. ML Model

**Model Type:** Random Forest Classifier

**Why Random Forest:**
- Fast training (<1 min for 1000 examples)
- Handles non-linear patterns
- Feature importance (interpretable)
- No hyperparameter tuning needed initially

**Input:** 15 features from 30s chat window
**Output:** Probability score 0-1

**Training:**
```python
X = extracted_features  # Shape: (n_samples, 15)
y = clip_labels         # Shape: (n_samples,)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    class_weight='balanced'
)
model.fit(X, y)
```

### 4. Real-Time Inference

**Process:**
1. Every second, extract features from last 30s of chat
2. Model predicts clip probability
3. If `probability > 0.8`: Mark as clip candidate
4. Save last 60s from video buffer (future)

**Latency Budget:**
- Feature extraction: ~10ms
- Model prediction: ~5ms
- Total: <20ms (real-time capable)

## Training Strategy

### Data Collection

**Automated Overnight Run:**
```
Monitor 3 popular streams × 8 hours = 24 hours of data
Expected: 50-100 clips created
Labeled windows: ~1000 samples (30s each)
```

**Diverse Mix:**
- Different streamers (xqc, shroud, pokimane)
- Different games (FPS, MOBA, variety)
- Different chat speeds (5 msg/s to 50 msg/s)

### Training Pipeline

1. **Collect** 1000 labeled examples
2. **Split** 80% train, 20% validation
3. **Train** Random Forest
4. **Evaluate** on held-out stream
5. **Iterate** if precision <70%

### Evaluation Metrics

**Primary:**
- **Precision**: Of detected clips, % that are actually good
- **Recall**: Of actual clips created, % we detected

**Target:**
- Precision ≥ 70% (avoid false positives)
- Recall ≥ 80% (catch most moments)

**Validation:**
- Test on NEW streamer not in training data
- Compare predictions to actual Twitch clips

## System Scaling

### MVP (Single Stream)
- Monitor 1 stream at a time
- Log predictions vs actual clips
- Manual validation

### Production (Multi-Stream)
- Parallel processing
- Queue system for multiple streams
- Automatic retraining nightly

## Feature Evolution

### Version 1 (MVP)
- 15 basic features
- Chat-only
- No audio/video features

### Version 2 (Enhanced)
- Add audio volume detection
- Add laughter detection (audio ML)
- Multimodal scoring

### Version 3 (Advanced)
- Visual features (game state detection)
- Streamer voice analysis
- Context-aware (game type, time of day)

## Technology Stack

### Core
- Python 3.11
- scikit-learn 1.3+
- pandas, numpy

### APIs
- Twitch Helix API (clip detection)
- Twitch IRC (WebSocket chat)

### Tools
- TwitchDownloaderCLI (VOD downloads)
- joblib (model serialization)

### Future
- Streamlink (video download)
- FFmpeg (clip creation)
- PyTorch (advanced ML)

## Deployment Architecture

```
┌─────────────────┐
│  Twitch Stream  │
└────────┬────────┘
         │
    ┌────▼─────┐
    │  Chat    │
    │ Monitor  │
    └────┬─────┘
         │
    ┌────▼─────────┐
    │   Feature    │
    │  Extractor   │
    └────┬─────────┘
         │
    ┌────▼────────┐
    │  ML Model   │
    │  (loaded)   │
    └────┬────────┘
         │
    ┌────▼─────────┐
    │  Threshold   │
    │  > 0.8?      │
    └─┬─────────┬──┘
      │         │
     Yes       No
      │         │
   ┌──▼──┐   Continue
   │Clip │
   └─────┘
```

## Implementation Phases

### Phase 1: Foundation
- [ ] Chat connection working
- [ ] Clip event detection working
- [ ] Training data builder working
- [ ] Can collect 1000 examples

### Phase 2: ML Core
- [ ] Feature extraction implemented
- [ ] Random Forest training
- [ ] Evaluation pipeline
- [ ] Model saves/loads correctly

### Phase 3: Integration
- [ ] Real-time prediction in chat logger
- [ ] CLI commands for train/predict
- [ ] Logging predictions
- [ ] Validation against actual clips

### Phase 4: Production
- [ ] Video buffering
- [ ] Automatic clip saving
- [ ] Multi-stream support
- [ ] Dashboard for monitoring

## Success Criteria

**Technical MVP Complete When:**
- ✅ Can automatically collect training data
- ✅ Model achieves 70%+ precision on test data
- ✅ Real-time predictions work (<1s latency)
- ✅ Validated on 3+ different streamers

**Production Ready When:**
- ✅ Precision ≥ 75%
- ✅ Recall ≥ 85%
- ✅ Video clipping works
- ✅ Runs 24/7 without intervention
