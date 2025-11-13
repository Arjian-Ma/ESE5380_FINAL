#!/usr/bin/env python3
"""
Visualize 20 games from each performance category:
- Excellent: RMSE < 1,000
- Good: 1,000 <= RMSE < 2,000
- Moderate: 2,000 <= RMSE < 3,000
- Challenging: RMSE > 3,000
"""

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import sys
sys.path.append('src')

# Import dynamic seq2seq model components
import importlib.util
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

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
ALL_FEATURE_COLUMNS = dynamic_module.ALL_FEATURE_COLUMNS

print("="*60)
print("CATEGORIZING TEST GAMES BY PERFORMANCE")
print("="*60)

# Load data
print("\nLoading data...")
df = pd.read_parquet("Data/processed/featured_data.parquet")

unique_matches = df['match_id'].unique()
train_ids, val_ids = train_test_split(
    unique_matches, test_size=0.2, random_state=42, shuffle=True
)
val_set = set(val_ids)

print(f"✓ Validation set: {len(val_set)} matches")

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
    recurrent_dropout=config.get("recurrent_dropout", 0.2),
)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

target_sigma = target_scaler.scale_[0]
target_mu = target_scaler.mean_[0]

print("✓ Model loaded")

print(f"\nCategorizing validation games by RMSE...")
categories = {
    'excellent': [],  # < 1000
    'good': [],       # 1000-2000
    'moderate': [],   # 2000-3000
    'challenging': [] # > 3000
}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

with torch.no_grad():
    for idx, batch in enumerate(val_loader):
        match_id = batch.match_ids[0]
        match_data = df[df['match_id'] == match_id].copy().sort_values('frame_idx').reset_index(drop=True)

        if len(match_data) < ENCODER_LENGTH + FORECAST_HORIZON:
            continue

        x1 = batch.x1.to(device)
        x2 = batch.x2.to(device)
        players = batch.players.to(device)
        decoder_input = batch.decoder_input.to(device)
        target_raw = batch.target_raw.numpy().squeeze(0)

        preds_scaled = model(x1, x2, players, decoder_input, teacher_forcing_ratio=0.0)
        preds_raw = (preds_scaled.cpu().numpy().squeeze(0) * target_sigma) + target_mu

        rmse = np.sqrt(np.mean((preds_raw - target_raw) ** 2))

        history_frames = match_data['frame_idx'].values[:ENCODER_LENGTH]
        history_gold = match_data['Total_Gold_Difference'].values[:ENCODER_LENGTH]

        future_frames = match_data['frame_idx'].values[ENCODER_LENGTH:ENCODER_LENGTH + len(preds_raw)]
        future_gold = match_data['Total_Gold_Difference'].values[ENCODER_LENGTH:ENCODER_LENGTH + len(preds_raw)]

        result = {
            'match_id': match_id,
            'history_frames': history_frames,
            'history_gold': history_gold,
            'future_frames': future_frames,
            'future_gold': future_gold,
            'pred_future': preds_raw,
            'rmse': rmse,
        }

        if rmse < 1000:
            categories['excellent'].append(result)
        elif rmse < 2000:
            categories['good'].append(result)
        elif rmse < 3000:
            categories['moderate'].append(result)
        else:
            categories['challenging'].append(result)

        if (idx + 1) % 20 == 0:
            print(f"  Processed {idx + 1}/{len(val_loader)} games...")

print(f"\n{'='*60}")
print("CATEGORIZATION COMPLETE")
print(f"{'='*60}")
print(f"Excellent (RMSE < 1,000):      {len(categories['excellent'])} games")
print(f"Good (1,000 ≤ RMSE < 2,000):   {len(categories['good'])} games")
print(f"Moderate (2,000 ≤ RMSE < 3,000): {len(categories['moderate'])} games")
print(f"Challenging (RMSE ≥ 3,000):    {len(categories['challenging'])} games")

# Select 20 games from each category
np.random.seed(400)

selected_by_category = {}
for cat_name, games in categories.items():
    if len(games) >= 20:
        selected_by_category[cat_name] = np.random.choice(len(games), size=20, replace=False)
    else:
        selected_by_category[cat_name] = list(range(len(games)))
    print(f"Selected {len(selected_by_category[cat_name])} games from '{cat_name}' category")

# Create visualization for each category
category_titles = {
    'excellent': 'Excellent Predictions (RMSE < 1,000)',
    'good': 'Good Predictions (1,000 ≤ RMSE < 2,000)',
    'moderate': 'Moderate Predictions (2,000 ≤ RMSE < 3,000)',
    'challenging': 'Challenging Predictions (RMSE ≥ 3,000)'
}

category_colors = {
    'excellent': 'green',
    'good': 'steelblue',
    'moderate': 'orange',
    'challenging': 'red'
}

for cat_name, indices in selected_by_category.items():
    print(f"\nCreating visualization for '{cat_name}' category...")

    fig = plt.figure(figsize=(24, 20))

    for plot_idx, game_idx in enumerate(indices):
        game = categories[cat_name][game_idx]
        ax = plt.subplot(5, 4, plot_idx + 1)

        history_frames = game['history_frames']
        history_gold = game['history_gold']
        future_frames = game['future_frames']
        future_gold = game['future_gold']
        pred_future = game['pred_future']

        # Plot known history
        ax.plot(
            history_frames,
            history_gold,
            'b-',
            label='Known',
            linewidth=2,
            marker='o',
            markersize=2.5,
            alpha=0.6,
        )

        # Plot real endgame
        ax.plot(
            future_frames,
            future_gold,
            color=category_colors[cat_name],
            linestyle='-',
            label='Real',
            linewidth=3,
            marker='*',
            markersize=7,
            alpha=0.9,
            zorder=5,
        )

        # Plot predicted endgame
        ax.plot(
            future_frames[: len(pred_future)],
            pred_future,
            'r--',
            label='Pred',
            linewidth=2.5,
            marker='D',
            markersize=5,
            alpha=0.8,
            zorder=4,
        )

        # Vertical line at cutoff
        ax.axvline(
            x=history_frames[-1],
            color='orange',
            linestyle=':',
            linewidth=1.5,
            alpha=0.6,
        )

        # Shade forecast region
        if len(future_frames) > 0:
            ax.axvspan(future_frames[0], future_frames[-1], alpha=0.12, color='yellow')

        ax.axhline(y=0, color='k', linestyle=':', linewidth=0.8, alpha=0.5)

        ax.set_xlabel('Frame', fontsize=7)
        ax.set_ylabel('Gold', fontsize=7)

        ax.set_title(
            f'G{plot_idx + 1}: RMSE={game["rmse"]:.0f}',
            fontsize=8,
            fontweight='bold',
        )
        ax.legend(fontsize=5, loc='best')
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=6)

    plt.suptitle(
        f'{category_titles[cat_name]} - Endgame Forecasting',
        fontsize=18,
        fontweight='bold',
        y=0.995,
    )
    plt.tight_layout()
    out_path = Path('results/seq2seq_dynamic') / f'endgame_{cat_name}_games.png'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved to: {out_path}")
    plt.close()

print(f"\n{'='*60}")
print("ALL VISUALIZATIONS COMPLETE")
print(f"{'='*60}")
print("\nGenerated files:")
print("  1. results/seq2seq_dynamic/endgame_excellent_games.png  - 20 games with RMSE < 1,000")
print("  2. results/seq2seq_dynamic/endgame_good_games.png       - 20 games with 1,000 ≤ RMSE < 2,000")
print("  3. results/seq2seq_dynamic/endgame_moderate_games.png   - 20 games with 2,000 ≤ RMSE < 3,000")
print("  4. results/seq2seq_dynamic/endgame_challenging_games.png - 20 games with RMSE ≥ 3,000")

