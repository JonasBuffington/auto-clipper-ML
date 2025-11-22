# Auto-Clip ML: Developer Guide

> **Quick Start for New Contributors**  
> This document explains the project architecture, goals, and how to contribute effectively.

---

## 🎯 Project Goal

Build an **ML-powered system** that automatically detects "clip-worthy" moments in Twitch streams by analyzing chat patterns.

### Core Innovation
Instead of hardcoded rules, we use **viewers' clip creation behavior as ground truth**:
- Monitor chat continuously
- Mark 30-second windows *before* clips as positive examples
- Train a Random Forest classifier to recognize these patterns
- Deploy for real-time clip detection

---

## � Architecture Overview

```
auto-clipper-ML/
├── data_collection/      # VOD mining & live stream monitoring
│   ├── mine_vods.py     # Download past VODs + chat + clips
│   ├── monitor_live_stream.py   # Real-time chat logger
│   ├── detect_clip_events.py    # Clip event poller
│   └── build_training_data.py   # Window labeling
├── ml/                   # Machine learning pipeline  
│   ├── features.py      # Feature extraction (10 chat-based features)
│   ├── extract_features.py      # Batch feature generation
│   ├── train.py         # Random Forest training
│   └── visualize_features.py    # Statistical analysis & plots
├── utils/               # Shared utilities
│   ├── twitch_client.py         # Twitch API wrapper
│   ├── chat_parser.py           # IRC message parser
│   └── twitch_downloader.py     # TwitchDownloaderCLI wrapper
└── training_data/       # Generated datasets
    ├── chat_*.csv                # Raw chat logs
    ├── dataset_*.csv             # Labeled windows
    └── features/features_*.csv   # ML-ready feature matrices
```

---

## 🧠 How It Works

### 1. Data Collection

**VOD Mining** (Fastest):
```bash
python data_collection/mine_vods.py jynxzi --limit 10
```
- Downloads chat logs from past broadcasts
- Fetches clips created during the VOD
- Labels 30-second windows before each clip as positive examples

**Live Monitoring** (Real-time):
```bash
python data_collection/collect_data.py jynxzi
```
- Monitors live chat via WebSocket
- Polls Twitch API for new clips
- Combines into labeled dataset

### 2. Feature Extraction

From raw chat → 10 numerical features:

| Category | Features |
|----------|----------|
| **Velocity** | `msg_count`, `msgs_per_sec` |
| **Engagement** | `unique_chatters`, `chatter_ratio` |
| **Content** | `avg_msg_length`, `caps_ratio`, `emote_ratio`, `question_ratio` |
| **Diversity** | `gini_coefficient` (word distribution) |
| **Sentiment** | `sentiment_score` (hype vs. shock lexicon) |

```bash
python ml/extract_features.py
```

**Key Insight**: Shorter messages (`LUL`, `POG`) correlate with clips (Cohen's d = -0.50)

### 3. Model Training

**Random Forest Classifier** with:
- **Class balancing**: `class_weight='balanced'` (clips are rare ~27%)
- **Consensus weighting**: Windows with multiple clips weighted higher
- **Cross-validation**: 80/20 train/test split

```bash
python ml/train.py
```

**Current Performance**:
- Precision: 61% (when it predicts clip, it's right 61% of the time)
- Recall: 28% (catches 28% of actual clips)
- **Goal**: 70% precision, 80% recall with more data

---

## 🔧 Key Design Decisions

### Why Random Forest?
- Fast training & inference (<1s)
- Handles non-linear patterns
- Built-in feature importance
- No hyperparameter tuning required

### Why Chat-Based Features?
- Testing showed chat velocity **does** spike at clip moments
- Different patterns for different content (kills, fails, comedy)
- Generic features = works across streamers/games

### Consensus Weighting
Windows with 3+ clips in 30s get **2x weight** during training:
- Reduces noise from random single clips
- Model learns from high-agreement moments
- No circular logic (clip count not a feature)

---

## 📊 Data Analysis

Generate comprehensive analysis:
```bash
python ml/visualize_features.py
```

Outputs (saved to `training_data/visualizations/`):
- Class balance plots
- Feature distributions (histogram overlays)
- Box plots (clip vs non-clip)
- Correlation heatmaps
- Mann-Whitney U tests + Cohen's d effect sizes
- Data quality report

---

## 🗂️ Storage Optimization

**Problem**: Each VOD = ~300 MB (JSON) + 10 MB (CSV)  
**Solution**: Auto-cleanup after conversion

```bash
# Default: Delete JSON after CSV conversion (saves 95%)
python data_collection/mine_vods.py jynxzi --limit 50

# Keep JSON for debugging
python data_collection/mine_vods.py jynxzi --limit 5 --keep-json
```

See [`STORAGE_OPTIMIZATION.md`](STORAGE_OPTIMIZATION.md) for details.

---

## 🚀 Contributing Workflow

### Adding a New Feature

1. **Extract Logic** (`ml/features.py`):
```python
def _calculate_my_feature(self, window_chat: pd.DataFrame) -> float:
    # Your feature calculation
    return value

def extract_features(self, window_chat):
    # ...
    features['my_feature'] = self._calculate_my_feature(window_chat)
```

2. **Test** on small dataset:
```bash
python ml/extract_features.py  # Regenerate features
python ml/visualize_features.py  # Check significance (p < 0.05?)
```

3. **Retrain**:
```bash
python ml/train.py  # Did precision/recall improve?
```

### Improving Recall (Current Challenge)

The model only catches 28% of clips. To improve:
1. **Collect more data** (50-100 VODs, diverse streamers)
2. **Add temporal features** (spike duration, acceleration)
3. **Tune hyperparameters** (`n_estimators`, `max_depth`)
4. **Try ensemble** (combine with velocity threshold)

---

## 🔬 Statistical Validation

All features tested with:
- **Mann-Whitney U test** (non-parametric significance)
- **Cohen's d** (effect size)
- **Correlation analysis** (with `is_clip` target)

**Current Results** (p < 0.001):
- `avg_msg_length`: **d = -0.50** (large effect)
- `msg_count`: **d = 0.45** (medium effect)
- `caps_ratio`: **d = 0.38** (medium effect)

Non-significant (p > 0.05):
- `sentiment_score` (lexicon needs improvement)
- `chatter_ratio` (not predictive)

---

## 🐛 Common Issues

### ModuleNotFoundError
```bash
pip install -r requirements.txt
```

### TwitchDownloader Not Found
Download from: https://github.com/lay295/TwitchDownloader/releases  
Place `TwitchDownloaderCLI.exe` in `tools/`

### Empty Datasets
If VOD has <5 clips, it's skipped automatically. Pick popular streamers!

---

## 📚 Key References

- **Twitch API Docs**: https://dev.twitch.tv/docs/api/
- **Random Forest**: https://scikit-learn.org/stable/modules/ensemble.html#forest
- **Mann-Whitney U**: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mannwhitneyu.html

---

## 🎓 Learning Resources

New to ML? Start here:
1. **Random Forests**: https://www.youtube.com/watch?v=J4Wdy0Wc_xQ
2. **Feature Engineering**: https://www.kaggle.com/learn/feature-engineering
3. **Imbalanced Data**: https://machinelearningmastery.com/tactics-to-combat-imbalanced-classes/

---

## ✅ Quick Validation Checklist

Before mass data collection:
- [ ] Run `mine_vods.py` on 2-3 test VODs
- [ ] Verify `clip_count` column exists in datasets
- [ ] Run `extract_features.py` successfully
- [ ] Check `visualize_features.py` for feature significance
- [ ] Train model and check metrics improve
- [ ] Confirm JSON auto-cleanup works (check file sizes)

---

**Questions?** Check [`README.md`](README.md) for setup or [`implementation_plan.md`](.gemini/antigravity/brain/2703574d-76af-4c02-88a3-f87ca59fe95c/implementation_plan.md) for detailed design decisions.
