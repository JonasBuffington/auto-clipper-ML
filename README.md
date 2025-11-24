# Twitch Clip Detection

An ML system that analyzes Twitch chat patterns to identify clip-worthy moments in VODs.

## Overview

This project uses Random Forest classification to detect high-engagement moments in Twitch streams by analyzing chat behavior. It processes chat logs, extracts features like message velocity and sentiment, and predicts moments that correlate with viewer-created clips.

## How It Works

1. **Data Collection**: Downloads VOD chat logs and clip metadata from Twitch
2. **Feature Extraction**: Converts 30-second chat windows into numerical features
3. **Model Training**: Trains a Random Forest classifier using clip data as ground truth
4. **Prediction**: Analyzes new VODs and ranks moments by clip-worthiness

## Features

- 12 engineered chat features (velocity, sentiment, emotes, engagement patterns)
- Streamer-specific models for better accuracy
- Real-time compatible prediction pipeline
- Batch processing across multiple VODs

## Status

This is an experimental project. The model produces subjectively funny moments when trained on sufficient streamer-specific data, though formal metrics remain low. Best used as a suggestion tool for human review rather than automated clipping.

The challenge: "Funny" is highly subjective and context-dependent. Chat spikes can indicate jumpscares, comedy bits, raids, or stream events - the model must learn to distinguish clip-worthy moments from noise.

## Usage

### Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Configure Twitch API credentials
cp .env.example .env
# Edit .env with your credentials
```

### Collect Training Data
```bash
# Download chat and clips for specific VODs
python data_collection/mine_vods.py <streamer_name> --limit <number_of_vods>
```

### Train Model
```bash
# Train on all data
python ml/train.py

# Or train on specific streamer
python ml/train.py --streamer squeex
```

### Predict Clip Moments
```bash
# Analyze single VOD
python ml/predict_vod.py <vod_id>

# Process all collected VODs
python ml/predict_vod.py --all --top 40

# Filter to specific streamer
python ml/predict_vod.py --all --top 40 --streamer northernlion
```

## Project Structure

```
auto-clipper-ML/
├── data_collection/       # VOD and clip data collection
├── ml/                    # Feature extraction, training, prediction
├── utils/                 # Twitch API and helper utilities
├── training_data/         # Chat logs and extracted features
└── models/               # Trained model files
```

##Technical Stack

- **ML**: scikit-learn (Random Forest)
- **NLP**: VADER sentiment analysis
- **Data**: pandas, numpy
- **Twitch**: twitch-python, TwitchDownloaderCLI

## Limitations

- Performs best on comedy streamers with active chat
- Requires 20-30+ VODs per streamer for good results
- Struggles with low-activity streams or very high-view outliers
- Multi-streamer models show degraded performance vs single-streamer

## License

MIT
