# Twitch Clip Detection ML Pipeline

A machine learning system that automatically identifies clip-worthy moments from Twitch VODs using chat-based features.

## Project Overview

This project uses Random Forest classification to predict high-engagement moments in Twitch streams by analyzing chat patterns. The system processes VOD chat logs, extracts behavioral features, and identifies moments that correlate with viewer-created clips.

### Key Results

- Precision: 9% at threshold 0.2
- Recall: 2% at threshold 0.2
- Successfully detects high-energy moments (jumpscares, jokes, reactions)
- Works best on comedy-focused streamers with consistent chat patterns

## Architecture

### Data Collection Pipeline

1. **VOD Mining** (`data_collection/mine_vods.py`)
   - Downloads chat logs via TwitchDownloaderCLI
   - Fetches clip metadata from Twitch API
   - Generates labeled datasets (30s windows, 10s step)
   - Filters clips by view count (minimum 8 views)
   - Implements consensus weighting (multiple clips = higher quality)

2. **Feature Extraction** (`ml/extract_features.py`)
   - Processes chat windows into numerical features
   - Filters non-reaction messages (mentions, commands)
   - Separates emote detection from CAPS detection
   - Preserves metadata for analysis

### Machine Learning Pipeline

1. **Feature Engineering** (`ml/features.py`)
   - 10 chat-based features:
     - Volume: `msg_count`, `msgs_per_sec`, `unique_chatters`
     - Engagement: `chatter_ratio`, `gini_coefficient`
     - Content: `emote_ratio`, `caps_ratio`, `avg_msg_length`
     - Sentiment: `sentiment_score`, `question_ratio`
   - Filters @ mentions and bot commands (/, !, $)
   - Avoids double-counting emotes as CAPS

2. **Model Training** (`ml/train.py`)
   - Random Forest classifier (100 estimators)
   - Sample weighting based on clip consensus
   - Threshold tuning (0.2-0.6 range)
   - Supports single-streamer training via `--streamer` flag

3. **Prediction** (`ml/predict_vod.py`)
   - Single VOD analysis
   - Batch processing across all VODs (`--all` flag)
   - 3-minute deduplication window
   - Generates clickable Twitch URLs

### Analysis Tools

- **Visualization** (`ml/visualize_features.py`)
  - Feature distributions and box plots
  - Correlation heatmaps
  - Statistical significance tests (Mann-Whitney U, Cohen's d)
  - Data quality reports

## Project Structure

```
auto-clipper-ML/
├── data_collection/
│   ├── mine_vods.py          # VOD + clip data collection
│   ├── detect_clip_events.py # Live clip monitoring
│   └── monitor_live_stream.py # Live chat monitoring
├── ml/
│   ├── features.py            # Feature extraction logic
│   ├── extract_features.py    # Batch feature processing
│   ├── train.py               # Model training pipeline
│   ├── predict_vod.py         # Inference tool
│   └── visualize_features.py  # Analysis and visualization
├── utils/
│   ├── twitch_client.py       # Twitch API wrapper
│   ├── twitch_downloader.py   # TwitchDownloaderCLI wrapper
│   └── chat_parser.py         # IRC chat parser
├── training_data/
│   ├── chat_*.csv             # VOD chat logs
│   ├── dataset_*.csv          # Labeled windows
│   ├── features/              # Extracted features
│   └── visualizations/        # Analysis outputs
├── models/
│   └── detector_v1.pkl        # Trained model + metadata
└── predictions/
    └── predictions_*.csv      # Inference results
```

## Usage

### Data Collection

```bash
# Mine VODs for a specific streamer
python data_collection/mine_vods.py squeex --limit 40

# Extract features from datasets
python ml/extract_features.py
```

### Training

```bash
# Train on all data
python ml/train.py

# Train on specific streamer
python ml/train.py --streamer squeex
```

### Prediction

```bash
# Predict on single VOD
python ml/predict_vod.py 2624604114

# Process all VODs and get top moments
python ml/predict_vod.py --all --top 50

# Custom threshold
python ml/predict_vod.py --all --threshold 0.15 --top 100
```

### Analysis

```bash
# Generate visualizations and statistical reports
python ml/visualize_features.py
```

## Technical Details

### Ground Truth

- Uses Twitch's official clips as labels
- Filters clips by view count (8+ views)
- Implements 30-second reaction window
- Counts clip consensus for sample weighting

### Feature Design

- Filters non-reaction messages to reduce noise
- Separates emote detection from CAPS to avoid double-counting
- Uses Gini coefficient for word diversity
- Custom sentiment lexicon for Twitch slang

### Model Optimization

- Threshold tuning for precision/recall trade-off
- Class balancing via `class_weight='balanced'`
- Sample weighting based on clip consensus
- 3-minute deduplication for clustered predictions

## Dependencies

- Python 3.11+
- scikit-learn (Random Forest, metrics)
- pandas (data processing)
- numpy (numerical operations)
- matplotlib, seaborn (visualization)
- scipy (statistical tests)
- tqdm (progress bars)
- python-dotenv (environment variables)
- TwitchDownloaderCLI (external tool for chat download)

Install via:
```bash
pip install -r requirements.txt
```

## Configuration

Create a `.env` file with Twitch API credentials:
```
TWITCH_CLIENT_ID=your_client_id
TWITCH_CLIENT_SECRET=your_client_secret
```

## Limitations

- Chat-only signals have precision ceiling (~60-70%)
- Misses silent comedy and visual gags
- Requires consistent chat activity
- Best performance on high-energy, comedy-focused streams
- Single-streamer models outperform general models

## Development Notes

- All file paths use absolute paths
- Training data is preserved (expensive to re-download)
- JSON chat logs auto-deleted after CSV conversion
- Model package includes optimal threshold and feature names
- Git ignores tools/, logs/, and environment files
