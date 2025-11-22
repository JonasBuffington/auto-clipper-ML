# Storage Optimization Guide

## Current Storage Usage

Each VOD generates approximately:
- **Raw JSON**: 140-350 MB (chat in TwitchDownloaderCLI format)
- **CSV**: 5-10 MB (parsed chat messages)
- **Features CSV**: 0.5-1 MB (ML-ready features)
- **Total**: ~150-360 MB per VOD

With 100 VODs, this would be **15-35 GB**!

## Optimization Strategies

### 1. Automatic JSON Cleanup (Recommended)

The VOD miner now has automatic cleanup:
- After converting JSON → CSV, the JSON file is deleted
- Saves ~140 MB per VOD (95% reduction)
- **Controlled by**: `--keep-json` flag

```bash
# Delete JSON after conversion (default)
python data_collection/mine_vods.py jynxzi --limit 10

# Keep JSON files (for debugging)
python data_collection/mine_vods.py jynxzi --limit 10 --keep-json
```

### 2. Compress Old Datasets

For datasets you've already processed, compress them:

```powershell
# Compress all JSON files
Get-ChildItem training_data\*.json | ForEach-Object {
    Compress-Archive -Path $_.FullName -DestinationPath "$($_.FullName).zip" -Force
    Remove-Item $_.FullName
}

# Later, decompress if needed
Expand-Archive training_data\chat_123456.json.zip -DestinationPath training_data\
```

### 3. Archive Old VODs

Move processed VODs to an archive folder:

```powershell
# After feature extraction
New-Item -ItemType Directory -Force -Path training_data\archive
Move-Item training_data\chat_*.csv training_data\archive\
Move-Item training_data\dataset_*.csv training_data\archive\
```

Only keep `features\features_*.csv` for training.

### 4. Selective Collection

Instead of mining all VODs:
- Target high-clip-rate VODs only
- Stop early if VOD has <5 clips

```python
# In mine_vods.py, check clip count before downloading chat
if len(clips) < 5:
    print(f"Skipping VOD {vod_id} - only {len(clips)} clips")
    continue
```

## Expected Savings

| Strategy | Space Saved | Trade-off |
|----------|-------------|-----------|
| Auto JSON cleanup | 95% (~140 MB/VOD) | Can't re-parse chat |
| Compress JSON | 80-90% | Need to decompress first |
| Archive CSVs | 5-10 MB/VOD | Less accessible |
| Selective collection | N/A | Fewer training samples |

## Recommended Workflow

```bash
# 1. Collect with auto-cleanup (default)
python data_collection/mine_vods.py jynxzi --limit 50

# 2. Extract features
python ml/extract_features.py

# 3. Archive raw CSVs (optional)
New-Item -ItemType Directory -Force -Path training_data\archive
Move-Item training_data\chat_*.csv training_data\archive\
Move-Item training_data\dataset_*.csv training_data\archive\

# 4. Train on features only
python ml/train.py
```

Storage: **~50 MB for 50 VODs** vs. 18 GB with no cleanup!
