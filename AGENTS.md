# Agent Development Guide

## Project Goal

Build an ML-powered system to automatically identify clip-worthy moments from Twitch VODs using chat-based behavioral features. The system should achieve reasonable precision (40-50%) on comedy-focused streamers while maintaining interpretability and computational efficiency.

## Architecture Overview

### Data Pipeline

1. **Collection** - Mine VODs via Twitch API and TwitchDownloaderCLI
2. **Labeling** - Use official Twitch clips as ground truth
3. **Feature Extraction** - Convert chat windows to numerical features
4. **Training** - Random Forest with sample weighting
5. **Inference** - Predict on new VODs with threshold tuning

### Key Design Decisions

**Why Random Forest?**
- Interpretable feature importance
- Handles class imbalance well
- Fast training and inference
- No GPU required
- Good baseline for tabular data

**Why Chat-Only Features?**
- Audio/video features require significant compute
- Chat signals correlate with high-engagement moments
- Easier to collect and process at scale
- Sufficient for comedy/reaction content

**Why 30-Second Windows?**
- Matches typical clip length
- Balances context vs granularity
- Aligns with Twitch's clip creation behavior

## Code Structure

### Data Collection (`data_collection/`)

**mine_vods.py**
- Primary data collection script
- Downloads chat via TwitchDownloaderCLI
- Fetches clips from Twitch API
- Generates labeled datasets with 30s windows
- Implements view count filtering (8+ views)
- Auto-deletes JSON files to save space

**Key Parameters:**
- `window_size`: 30 seconds
- `step_size`: 10 seconds (overlapping windows)
- `reaction_window`: 30 seconds after chat window
- `min_views`: 8 (filters low-quality clips)

### Feature Engineering (`ml/features.py`)

**FeatureExtractor Class**
- Extracts 10 numerical features from chat windows
- Filters non-reaction messages (@ mentions, commands)
- Separates emote detection from CAPS detection

**Feature Categories:**
1. Volume: msg_count, msgs_per_sec, unique_chatters
2. Engagement: chatter_ratio, gini_coefficient
3. Content: emote_ratio, caps_ratio, avg_msg_length
4. Sentiment: sentiment_score, question_ratio

**Important Implementation Details:**
- Emote regex: `\b[A-Z][A-Z0-9]+\b` (2+ caps, no lowercase)
- CAPS only counts non-emote words to avoid double-counting
- Filters messages starting with @, /, !, $ before content analysis
- Volume features use ALL messages, content features use filtered messages

### Model Training (`ml/train.py`)

**Training Pipeline:**
1. Load features from `training_data/features/`
2. Drop metadata columns (is_clip, vod_id, window_start, clip_count)
3. Prepare sample weights based on clip_count
4. Train/test split (80/20, stratified)
5. Train Random Forest with class_weight='balanced'
6. Threshold tuning (0.2-0.6 range)
7. Save model package with optimal threshold

**Sample Weighting:**
```python
# Non-clip windows: weight = 1.0
# Clip windows: weight = 1.0 + (clip_count - 1) * 0.5
# Example: 3 clips in window = weight 2.0
```

**Threshold Selection:**
- Tests thresholds: [0.2, 0.3, 0.4, 0.5, 0.6]
- Selects threshold with highest F1 score
- Typically optimal at 0.2 (favors recall)

### Prediction (`ml/predict_vod.py`)

**Two Modes:**

1. **Single VOD:**
   ```bash
   python ml/predict_vod.py 2624604114 --top 20
   ```

2. **Batch Processing:**
   ```bash
   python ml/predict_vod.py --all --top 50
   ```

**Deduplication:**
- 3-minute window per VOD
- Keeps highest-scoring prediction in each window
- Prevents clustered predictions (7m40s, 7m50s, 8m00s)

## Development Workflow

### Adding New Features

1. Update `FeatureExtractor.extract_features()` in `ml/features.py`
2. Re-run `python ml/extract_features.py` on all datasets
3. Retrain model with `python ml/train.py`
4. Analyze feature importance in output

### Collecting New Data

1. Run `python data_collection/mine_vods.py <streamer> --limit <N>`
2. Extract features: `python ml/extract_features.py`
3. Retrain: `python ml/train.py --streamer <streamer>`
4. Validate: `python ml/predict_vod.py --all --top 50`

### Analyzing Results

1. Generate visualizations: `python ml/visualize_features.py`
2. Check `training_data/visualizations/` for:
   - Feature distributions
   - Statistical tests (Mann-Whitney U, Cohen's d)
   - Correlation heatmaps
   - Data quality reports

## Storage Optimization

### Automatic Cleanup
- JSON chat logs deleted after CSV conversion (saves ~140MB per VOD)
- Use `--keep-json` flag to preserve if needed

### Manual Cleanup
```bash
# Remove old feature files
Remove-Item training_data\features\*.csv

# Remove predictions
Remove-Item predictions\*.csv
```

### What to Keep
- `training_data/chat_*.csv` - Expensive to re-download
- `training_data/dataset_*.csv` - Labeled windows
- `models/detector_v1.pkl` - Trained model

## Statistical Validation

### Feature Significance
All features tested with:
- Mann-Whitney U test (p < 0.05)
- Cohen's d effect size

**Strong Predictors (d > 0.4):**
- clip_count (d = 7.59) - used for weighting only
- msgs_per_sec (d = 0.59)
- unique_chatters (d = 0.58)
- gini_coefficient (d = 0.47)
- emote_ratio (d = 0.43)

**Weak Predictors (d < 0.1):**
- caps_ratio (d = 0.06)
- question_ratio (d = 0.07)

### Model Performance

**Squeex-Only Model (37 VODs, 1789 clips):**
- Precision: 9% at threshold 0.2
- Recall: 2% at threshold 0.2
- F1: 0.03
- Class imbalance: 39.85:1

**Interpretation:**
- Low precision indicates many false positives
- Low recall indicates model is very conservative
- High class imbalance makes learning difficult
- Single-streamer models show improved consistency

## Known Limitations

### Architectural
- Chat-only signals miss visual gags and silent comedy
- 30-second windows lack long-term narrative context
- Random Forest cannot learn temporal patterns
- Precision ceiling around 60-70% for chat-only approach

### Data Quality
- Not all Twitch clips are "TikTok-worthy"
- View count filtering helps but not perfect
- Streamer-specific patterns vary widely
- Low-activity streams have insufficient signal

### Feature Engineering
- CAPS detection weak on Squeex (comedy style)
- Sentiment lexicon needs expansion
- Emote regex misses custom channel emotes
- No temporal features (acceleration, momentum)

## Preferences and Conventions

### Code Style
- Use absolute file paths
- Type hints for function signatures
- Docstrings for all public functions
- No emoji in documentation or code comments

### Git Workflow
- Commit after each logical change
- Descriptive commit messages with context
- Keep training data out of version control
- Ignore tools/, logs/, .env files

### Error Handling
- Graceful degradation (skip bad VODs)
- Informative error messages
- Progress bars for long operations
- Auto-cleanup on interruption

## Future Considerations

### Potential Improvements
- Temporal features (spike acceleration, momentum)
- Streamer-specific models (comedy vs gameplay)
- Better ground truth filtering (view count + engagement)
- Ensemble methods (Random Forest + XGBoost)

### Scaling Challenges
- Audio features require GPU and storage
- Video features are computationally expensive
- Real-time inference needs optimization
- Multi-streamer models need more data

## Environment Setup

### Required Tools
- Python 3.11+
- TwitchDownloaderCLI (in tools/ directory)
- Twitch API credentials (.env file)

### Installation
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Configuration
Create `.env` file:
```
TWITCH_CLIENT_ID=your_client_id
TWITCH_CLIENT_SECRET=your_client_secret
```

## Debugging Tips

### Common Issues

**"No feature files found"**
- Run `python ml/extract_features.py` first

**"Model not found"**
- Train model with `python ml/train.py`

**Low precision/recall**
- Check class imbalance in data quality report
- Try single-streamer training
- Adjust threshold (lower = more recall, less precision)

**Empty predictions**
- Lower threshold: `--threshold 0.1`
- Check if VOD has sufficient chat activity
- Verify feature extraction completed

### Validation Checklist
1. Check data quality report for class balance
2. Verify feature distributions are reasonable
3. Confirm statistical significance (p < 0.05)
4. Test predictions on known good VODs
5. Manually review top 10 predictions for quality
