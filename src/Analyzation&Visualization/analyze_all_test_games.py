#!/usr/bin/env python3
"""
Analyze RMSE distribution across ALL test games
"""

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import sys
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Import dynamic seq2seq model components via spec
MODEL_PATH = ROOT / "src/models/Seq2Seq_MultiStep_LSTM/MultiStep_LSTM_DynamicWeight.py"
spec = importlib.util.spec_from_file_location("dynamic_seq2seq", MODEL_PATH)
dynamic_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = dynamic_module
spec.loader.exec_module(dynamic_module)

HierarchicalSeq2Seq = dynamic_module.HierarchicalSeq2Seq
DynamicWeightDataset = dynamic_module.DynamicWeightDataset
collate_fn = dynamic_module.collate_fn
TEAM_X1_FEATURES = dynamic_module.TEAM_X1_FEATURES
TEAM_X2_FEATURES = dynamic_module.TEAM_X2_FEATURES
PLAYER_FEATURE_ORDER = dynamic_module.PLAYER_FEATURE_ORDER
ENCODER_LENGTH = dynamic_module.ENCODER_LENGTH
FORECAST_HORIZON = dynamic_module.FORECAST_HORIZON

print("="*60)
print("ANALYZING ALL TEST GAMES")
print("="*60)

# Load data
print("\nLoading data...")
df = pd.read_parquet("Data/processed/featured_data.parquet")

unique_matches = df['match_id'].unique()
train_ids, val_ids = train_test_split(
    unique_matches,
    test_size=0.2,
    random_state=42,
    shuffle=True,
)
val_set = set(val_ids)

print(f"✓ Total validation games: {len(val_set)}")

# Load model checkpoint
checkpoint_path = "results/seq2seq_dynamic/seq2seq_dynamic_weight.pth"
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
config = checkpoint.get("config", {})

feature_scaler = StandardScaler()
feature_scaler.mean_ = np.array(checkpoint["scaler_mean"])
feature_scaler.scale_ = np.array(checkpoint["scaler_scale"])
feature_scaler.var_ = feature_scaler.scale_ ** 2
feature_scaler.n_features_in_ = feature_scaler.mean_.shape[0]
feature_scaler.n_samples_seen_ = 1

target_scaler = StandardScaler()
target_scaler.mean_ = np.array(checkpoint["target_scaler_mean"])
target_scaler.scale_ = np.array(checkpoint["target_scaler_scale"])
target_scaler.var_ = target_scaler.scale_ ** 2
target_scaler.n_features_in_ = target_scaler.mean_.shape[0]
target_scaler.n_samples_seen_ = 1

val_dataset = DynamicWeightDataset(
    parquet_path="Data/processed/featured_data.parquet",
    encoder_length=ENCODER_LENGTH,
    horizon=FORECAST_HORIZON,
    stride=1,
    scaler=feature_scaler,
    target_scaler=target_scaler,
    fit_scaler=False,
    fit_target_scaler=False,
    match_filter=val_set,
)

val_loader = torch.utils.data.DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=False,
    collate_fn=collate_fn,
)

model = HierarchicalSeq2Seq(
    hidden_dim=config.get("hidden_dim", 128),
    proj_dim=config.get("proj_dim", 128),
    team_embed_dim=config.get("team_embed_dim", 32),
    teacher_forcing_ratio=0.0,
    condition_on_hidden=config.get("condition_on_hidden", True),
    horizon=FORECAST_HORIZON,
    recurrent_dropout=config.get("recurrent_dropout", 0.0),
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

target_sigma = target_scaler.scale_[0]
target_mu = target_scaler.mean_[0]

print("✓ Model loaded")
print(f"\nProcessing all {len(val_dataset)} validation games...")

all_rmses = []
all_maes = []

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

    with torch.no_grad():
    for idx, batch in enumerate(val_loader):
        x1 = batch.x1.to(device)
        x2 = batch.x2.to(device)
        players = batch.players.to(device)
        decoder_input = batch.decoder_input.to(device)
        target_raw = batch.target_raw.numpy().squeeze(0)

        preds_scaled = model(x1, x2, players, decoder_input, teacher_forcing_ratio=0.0)
        preds_raw = (preds_scaled.cpu().numpy().squeeze(0) * target_sigma) + target_mu

        rmse = np.sqrt(np.mean((preds_raw - target_raw) ** 2))
        mae = np.mean(np.abs(preds_raw - target_raw))
    
    all_rmses.append(rmse)
    all_maes.append(mae)

        if (idx + 1) % 20 == 0:
            print(f"  Processed {idx + 1}/{len(val_loader)} games...")

print(f"\n✓ Processed {len(all_rmses)} games")

# Convert to numpy arrays
all_rmses = np.array(all_rmses)
all_maes = np.array(all_maes)

# Calculate statistics
print(f"\n{'='*60}")
print("RMSE DISTRIBUTION ANALYSIS")
print(f"{'='*60}")

# Count by threshold
count_under_1000 = np.sum(all_rmses < 1000)
count_under_2000 = np.sum(all_rmses < 2000)
count_under_3000 = np.sum(all_rmses < 3000)
count_over_3000 = np.sum(all_rmses > 3000)
count_over_5000 = np.sum(all_rmses > 5000)

total_games = len(all_rmses)

print(f"\nTotal test games analyzed: {total_games}")
print(f"\nRMSE Thresholds:")
print(f"  RMSE < 1,000 gold:  {count_under_1000:4d} games ({count_under_1000/total_games*100:5.1f}%)")
print(f"  RMSE < 2,000 gold:  {count_under_2000:4d} games ({count_under_2000/total_games*100:5.1f}%)")
print(f"  RMSE < 3,000 gold:  {count_under_3000:4d} games ({count_under_3000/total_games*100:5.1f}%)")
print(f"  RMSE > 3,000 gold:  {count_over_3000:4d} games ({count_over_3000/total_games*100:5.1f}%)")
print(f"  RMSE > 5,000 gold:  {count_over_5000:4d} games ({count_over_5000/total_games*100:5.1f}%)")

print(f"\nDetailed Statistics:")
print(f"  Mean RMSE:   {np.mean(all_rmses):8.2f} gold")
print(f"  Median RMSE: {np.median(all_rmses):8.2f} gold")
print(f"  Std Dev:     {np.std(all_rmses):8.2f} gold")
print(f"  Min RMSE:    {np.min(all_rmses):8.2f} gold")
print(f"  Max RMSE:    {np.max(all_rmses):8.2f} gold")
print(f"  25th %ile:   {np.percentile(all_rmses, 25):8.2f} gold")
print(f"  75th %ile:   {np.percentile(all_rmses, 75):8.2f} gold")

# Create histogram
print(f"\nCreating RMSE distribution plot...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram
ax1 = axes[0]
bins = np.arange(0, max(2000, all_rmses.max() + 100), 100)
counts, edges, patches = ax1.hist(all_rmses, bins=bins, edgecolor='black', alpha=0.7, color='steelblue')

# Color code by threshold
for i, patch in enumerate(patches):
    if edges[i] < 1000:
        patch.set_facecolor('green')
        patch.set_alpha(0.7)
    elif edges[i] < 3000:
        patch.set_facecolor('steelblue')
        patch.set_alpha(0.7)
    else:
        patch.set_facecolor('coral')
        patch.set_alpha(0.7)

ax1.axvline(x=1000, color='green', linestyle='--', linewidth=2, label='RMSE = 1,000')
ax1.axvline(x=3000, color='red', linestyle='--', linewidth=2, label='RMSE = 3,000')
ax1.axvline(x=np.mean(all_rmses), color='purple', linestyle='-', linewidth=2.5, label=f'Mean = {np.mean(all_rmses):.0f}')
ax1.axvline(x=np.median(all_rmses), color='orange', linestyle='-', linewidth=2.5, label=f'Median = {np.median(all_rmses):.0f}')

ax1.set_xlabel('RMSE (Gold)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Number of Games', fontsize=12, fontweight='bold')
ax1.set_title(f'RMSE Distribution - All {total_games} Test Games', fontsize=13, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3, axis='y')

# Cumulative distribution
ax2 = axes[1]
sorted_rmses = np.sort(all_rmses)
cumulative = np.arange(1, len(sorted_rmses) + 1) / len(sorted_rmses) * 100

ax2.plot(sorted_rmses, cumulative, linewidth=2.5, color='steelblue')
ax2.axvline(x=1000, color='green', linestyle='--', linewidth=2, alpha=0.7)
ax2.axvline(x=3000, color='red', linestyle='--', linewidth=2, alpha=0.7)
ax2.axhline(y=50, color='orange', linestyle=':', linewidth=2, alpha=0.7)

ax2.set_xlabel('RMSE (Gold)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Cumulative Percentage (%)', fontsize=12, fontweight='bold')
ax2.set_title('Cumulative RMSE Distribution', fontsize=13, fontweight='bold')
ax2.grid(True, alpha=0.3)

# Add annotations
ax2.text(1000, 5, '1K', fontsize=10, color='green', fontweight='bold')
ax2.text(3000, 5, '3K', fontsize=10, color='red', fontweight='bold')

plt.suptitle('Endgame Forecasting Model: Test Set Performance Analysis', 
             fontsize=15, fontweight='bold', y=1.00)
plt.tight_layout()
plot_path = 'results/seq2seq_dynamic/test_rmse_distribution.png'
plt.savefig(plot_path, dpi=300, bbox_inches='tight')
print(f"✓ Distribution plot saved to: {plot_path}")

print(f"\n{'='*60}")
print("ANALYSIS COMPLETE")
print(f"{'='*60}")

