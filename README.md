# Auto-Clip ML

**Self-learning system for automatic Twitch clip detection using machine learning**

## 🎯 What It Does

Automatically identifies clip-worthy moments from Twitch livestreams by learning from viewer behavior. The system watches what viewers clip in real-time and trains a model to recognize similar patterns, eliminating the need for manual labeling or hardcoded rules.

## 🚀 Key Innovation

**Zero manual labeling** - The system learns community-specific "clip-worthy" patterns by observing when viewers create clips, making it adaptable to any streamer's content style.

## 📋 How It Works

1. **Watch** livestream chat via Twitch IRC
2. **Detect** when viewers create clips via Twitch API
3. **Extract** chat features (velocity, engagement, content patterns)
4. **Train** Random Forest model on labeled examples
5. **Predict** future clip-worthy moments in real-time

## 🏗️ Project Structure

```
auto-clipper-ML/
├── data_collection/          # Live monitoring and clip detection
│   ├── monitor_live_stream.py
│   ├── detect_clip_events.py
│   └── build_training_data.py  (TODO)
│
├── ml/                        # Machine learning pipeline
│   ├── features.py            (TODO)
│   ├── train.py               (TODO)
│   └── predict.py             (TODO)
│
├── utils/                     # Shared utilities
│   ├── twitch_client.py       # Twitch API wrapper
│   └── chat_parser.py         # IRC message parser
│
├── models/                    # Saved ML models (.pkl files)
├── training_data/             # Labeled datasets
├── logs/                      # Chat and clip logs
└── new_plan/                  # Architecture documents
```

## 🛠️ Setup

### Prerequisites
- Python 3.11+
- Twitch Developer Account (for API access)

### Installation

1. **Clone repository**
   ```bash
   git clone <repository-url>
   cd auto-clipper-ML
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up Twitch API credentials**
   
   Get your credentials from: https://dev.twitch.tv/console/apps
   
   ```bash
   # Create .env file
   echo "TWITCH_CLIENT_ID=your_client_id_here" > .env
   echo "TWITCH_CLIENT_SECRET=your_client_secret_here" >> .env
   ```
   
   Or set environment variables:
   ```bash
   export TWITCH_CLIENT_ID="your_client_id"
   export TWITCH_CLIENT_SECRET="your_client_secret"
   ```

## 📊 Usage

### Monitor Live Chat

```bash
python data_collection/monitor_live_stream.py <channel> [duration_seconds]

# Example: Monitor xQc's chat for 1 hour
python data_collection/monitor_live_stream.py xqc 3600
```

Outputs: `logs/<channel>_<timestamp>.csv` with all chat messages

### Detect Clip Events

```bash
python data_collection/detect_clip_events.py <channel> [poll_interval] [duration_seconds]

# Example: Poll for clips every 30 seconds for 1 hour
python data_collection/detect_clip_events.py xqc 30 3600
```

Outputs: `logs/<channel>_clips_<timestamp>.csv` with clip metadata

### Build Training Data (Coming Soon)

```bash
python data_collection/build_training_data.py <chat_log> <clip_log>
```

Combines chat and clip logs into labeled training dataset.

## 🎓 ML Pipeline (Coming Soon)

### Train Model
```bash
python ml/train.py --data training_data/dataset.csv --output models/detector_v1.pkl
```

### Real-time Prediction
```bash
python ml/predict.py --channel xqc --model models/detector_v1.pkl
```

## 📈 Development Roadmap

### ✅ Week 1: Data Collection (IN PROGRESS)
- [x] Twitch API wrapper
- [x] IRC chat parser  
- [x] Live stream monitor
- [x] Clip event detector
- [ ] Training data builder
- [ ] Overnight data collection run

### 📅 Week 2: ML Training & Validation
- [ ] Feature extraction (15 core features)
- [ ] Random Forest training
- [ ] Evaluation pipeline
- [ ] Target: 70%+ precision, 80%+ recall

### 📅 Week 3: Real-Time Integration
- [ ] Real-time inference engine
- [ ] Live validation testing
- [ ] Performance optimization
- [ ] Documentation & polish

## 🎯 Success Metrics

**Technical MVP Goals:**
- ✅ Automated training data collection
- Precision ≥ 70% (most detections are good)
- Recall ≥ 80% (catches most clip moments)
- Latency < 1s (real-time capable)

## 📚 Documentation

See `new_plan/` directory for detailed architecture:
- `00_LEARNINGS.md` - Technical insights from initial testing
- `01_EXECUTIVE_SUMMARY.md` - Project overview and value prop
- `02_ARCHITECTURE.md` - System design and ML approach
- `03_ROADMAP.md` - Implementation timeline

## 🤝 Contributing

This is currently a solo research project. Feedback and suggestions welcome!

## 📝 License

MIT License (or specify your license)

## 🔗 Resources

- [Twitch API Documentation](https://dev.twitch.tv/docs/api/)
- [Twitch IRC Guide](https://dev.twitch.tv/docs/irc/)
- [TwitchDownloaderCLI](https://github.com/lay295/TwitchDownloader)
