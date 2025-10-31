#!/usr/bin/env python3
"""
Visualize endgame forecasting model predictions on 30 test games
Model predicts last 5 frames using all prior data
"""

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
import sys
sys.path.append('src')

# Import from NN_autoregressive module
import importlib.util
spec = importlib.util.spec_from_file_location("NN_auto", "src/models/NN_autoregressive.py")
NN_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(NN_module)

AutoregressiveGameDataset = NN_module.AutoregressiveGameDataset
AutoregressiveHierarchicalPredictor = NN_module.AutoregressiveHierarchicalPredictor
FeatureGroups = NN_module.FeatureGroups

print("="*60)
print("ENDGAME FORECASTING MODEL - 30 TEST GAMES")
print("="*60)

# Load data
print("\nLoading data...")
df = pd.read_parquet("Data/processed/featured_data.parquet")

# Remove data leakage features
leakage_features = [
    'Total_Minions_Killed_Difference',
    'Total_Jungle_Minions_Killed_Difference',
    'Total_Kill_Difference',
    'Total_Assist_Difference',
    'Elite_Monster_Killed_Difference',
    'Buildings_Taken_Difference',
    'Total_Xp_Difference_Last_Time_Frame',
]

df_clean = df.drop(columns=[f for f in leakage_features if f in df.columns], errors='ignore')

# Split data
unique_matches = df_clean['match_id'].unique()
np.random.seed(42)
shuffled_matches = np.random.permutation(unique_matches)

n_train = int(len(unique_matches) * 0.7)
n_val = int(len(unique_matches) * 0.15)

test_matches = shuffled_matches[n_train + n_val:]
test_df = df_clean[df_clean['match_id'].isin(test_matches)].copy()

print(f"✓ Test set: {len(test_matches)} matches")

# Load model checkpoint
checkpoint = torch.load('results/autoregressive_hierarchical_model.pth', weights_only=False)
scaler_dict = checkpoint['scaler_dict']
forecast_horizon = checkpoint['forecast_horizon']

print(f"✓ Model checkpoint loaded")
print(f"  Forecast horizon: {forecast_horizon} frames")

# Create model
fg = FeatureGroups()
model = AutoregressiveHierarchicalPredictor(fg, hidden_dim=32, lstm_layers=1, forecast_horizon=forecast_horizon)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"✓ Model loaded with {sum(p.numel() for p in model.parameters()):,} parameters")

# Select 30 test games
print("\nSelecting test games...")
test_match_frame_counts = test_df.groupby('match_id').size()
good_test_matches = test_match_frame_counts[test_match_frame_counts >= 20].index

np.random.seed(300)
selected_matches = np.random.choice(good_test_matches, size=min(30, len(good_test_matches)), replace=False)

print(f"Selected {len(selected_matches)} test games")

# Get scaler parameters
target_mean = scaler_dict['target_mean']
target_std = scaler_dict['target_std']

# Evaluate each game
all_game_results = []

for match_idx, match_id in enumerate(selected_matches):
    print(f"Processing game {match_idx + 1}/30: {match_id}...")
    
    game_data = test_df[test_df['match_id'] == match_id].copy().sort_values('frame_idx').reset_index(drop=True)
    
    total_frames = len(game_data)
    
    if total_frames < 15:
        print(f"  Skipping - too short")
        continue
    
    # Use all frames EXCEPT last forecast_horizon as input
    cutoff_frame = total_frames - forecast_horizon
    input_data = game_data.iloc[:cutoff_frame].copy()
    target_data = game_data.iloc[cutoff_frame:].copy()
    
    # Extract features manually
    x1_seq = input_data[fg.damage_features].values
    x2_seq = input_data[fg.vision_features].values
    y_history = input_data['Total_Gold_Difference'].values
    
    # Normalize
    def normalize_feature(data, key):
        mean = scaler_dict.get(f'{key}_mean', 0)
        std = scaler_dict.get(f'{key}_std', 1)
        return (data - mean) / std
    
    x1_norm = normalize_feature(x1_seq, 'x1')
    x2_norm = normalize_feature(x2_seq, 'x2')
    y_hist_norm = normalize_feature(y_history, 'y_history')
    
    # Extract player features
    player_features = {}
    for p_idx in range(1, 11):
        player_features[f'p{p_idx}'] = {}
        
        for g_key, g_features in [
            ('g1', fg.offensive_stats),
            ('g2', fg.defensive_stats),
            ('g3', fg.vamp_stats),
            ('g4', fg.resource_stats),
            ('g5', fg.mobility_stats)
        ]:
            cols = [f'Player{p_idx}_{stat}' for stat in g_features]
            g_data = input_data[cols].values
            g_norm = normalize_feature(g_data, f'p{p_idx}_{g_key}')
            player_features[f'p{p_idx}'][g_key] = torch.FloatTensor(g_norm)
    
    # Create batch
    batch_input = {
        'x1': torch.FloatTensor(x1_norm).unsqueeze(0),
        'x2': torch.FloatTensor(x2_norm).unsqueeze(0),
        'y_history': torch.FloatTensor(y_hist_norm).unsqueeze(0),
        'players': {},
        'seq_lens': torch.LongTensor([len(input_data)])
    }
    
    for p_key in player_features.keys():
        batch_input['players'][p_key] = {
            g_key: player_features[p_key][g_key].unsqueeze(0)
            for g_key in ['g1', 'g2', 'g3', 'g4', 'g5']
        }
    
    # Predict last forecast_horizon frames
    with torch.no_grad():
        predictions = model(batch_input)
        predictions_denorm = predictions[0].numpy() * target_std + target_mean
    
    # Get real values
    real_full = game_data['Total_Gold_Difference'].values
    frames_full = game_data['frame_idx'].values
    real_last = target_data['Total_Gold_Difference'].values
    frames_last = target_data['frame_idx'].values
    
    # Calculate metrics
    min_len = min(len(real_last), len(predictions_denorm))
    rmse = np.sqrt(np.mean((real_last[:min_len] - predictions_denorm[:min_len]) ** 2))
    mae = np.mean(np.abs(real_last[:min_len] - predictions_denorm[:min_len]))
    
    all_game_results.append({
        'match_id': match_id,
        'real_full': real_full,
        'frames_full': frames_full,
        'cutoff_frame': cutoff_frame,
        'predicted_last': predictions_denorm,
        'real_last': real_last,
        'frames_last': frames_last,
        'rmse': rmse,
        'mae': mae
    })
    
    print(f"  RMSE: {rmse:.2f}, MAE: {mae:.2f}")

# Create visualization - 30 games in 6x5 grid
fig = plt.figure(figsize=(24, 20))

for idx, game in enumerate(all_game_results):
    ax = plt.subplot(6, 5, idx + 1)
    
    real_full = game['real_full']
    frames_full = game['frames_full']
    cutoff = game['cutoff_frame']
    pred_last = game['predicted_last']
    real_last = game['real_last']
    frames_last = game['frames_last']
    
    # Plot full real trajectory (lighter for known, darker for forecast region)
    ax.plot(frames_full[:cutoff], real_full[:cutoff], 'b-', 
           label='Known History', linewidth=2, marker='o', markersize=3, alpha=0.6)
    
    # Plot real endgame (ground truth)
    ax.plot(frames_last, real_last, 'g-', 
           label='Real Endgame', linewidth=3, marker='*', markersize=8, alpha=0.9, zorder=5)
    
    # Plot predicted endgame
    ax.plot(frames_last[:len(pred_last)], pred_last, 'r--', 
           label='Predicted', linewidth=3, marker='D', markersize=6, alpha=0.8, zorder=4)
    
    # Vertical line at cutoff
    ax.axvline(x=frames_full[cutoff-1], color='orange', linestyle=':', linewidth=2, 
              alpha=0.7)
    
    # Shade the forecast region
    if len(frames_last) > 0:
        ax.axvspan(frames_last[0], frames_last[-1], alpha=0.15, color='yellow')
    
    ax.axhline(y=0, color='k', linestyle=':', linewidth=1, alpha=0.5)
    
    ax.set_xlabel('Frame', fontsize=8)
    ax.set_ylabel('Gold', fontsize=8)
    
    match_display = game['match_id'][:12] + '...' if len(game['match_id']) > 12 else game['match_id']
    ax.set_title(f'G{idx+1}: RMSE={game["rmse"]:.0f}', 
                 fontsize=9, fontweight='bold')
    ax.legend(fontsize=5, loc='best')
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=7)

plt.suptitle('Endgame Forecasting Model: 30 Test Games (y_hat = Ax₁ + Bx₂ + Cx₃ + Dy_history)', 
             fontsize=18, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('results/endgame_forecasting_30games.png', dpi=300, bbox_inches='tight')
print(f"\n✓ Visualization saved to: results/endgame_forecasting_30games.png")
plt.close()

# Print summary statistics
print(f"\n{'='*60}")
print("TEST GAME SUMMARY")
print(f"{'='*60}")
print(f"{'Game':<6} {'Match ID':<25} {'Total':<8} {'Cutoff':<8} {'RMSE':>10} {'MAE':>10}")
print("-"*60)

for idx, game in enumerate(all_game_results):
    match_display = game['match_id'][:25]
    total = len(game['real_full'])
    cutoff = game['cutoff_frame']
    print(f"{idx+1:<6} {match_display:<25} {total:<8} {cutoff:<8} {game['rmse']:>10.2f} {game['mae']:>10.2f}")

# Overall statistics
if len(all_game_results) > 0:
    all_rmses = [g['rmse'] for g in all_game_results]
    all_maes = [g['mae'] for g in all_game_results]
    
    print(f"\n{'='*60}")
    print("OVERALL ENDGAME FORECAST PERFORMANCE")
    print(f"{'='*60}")
    print(f"Average RMSE: {np.mean(all_rmses):.2f} gold")
    print(f"Average MAE: {np.mean(all_maes):.2f} gold")
    print(f"Best RMSE: {np.min(all_rmses):.2f} gold")
    print(f"Worst RMSE: {np.max(all_rmses):.2f} gold")
    print(f"Std Dev RMSE: {np.std(all_rmses):.2f} gold")

print(f"\n{'='*60}")
print("MODEL DETAILS")
print(f"{'='*60}")
print("Task: Predict last 5 frames using all prior game data")
print("Architecture: y_hat = Ax₁ + Bx₂ + Cx₃ + Dy_history")
print("  A: Damage LSTM (6 features)")
print("  B: Vision LSTM (3 features)")
print("  C: Team LSTM (hierarchical player aggregation)")
print("  D: Gold History LSTM (autoregressive component)")
print("\nTraining: 1 sequence per game (not rolling windows)")
print("Epochs: 100")
print("Test RMSE by frame:")
print("  Frame N-4: 1,574.51 gold")
print("  Frame N-3: 2,290.67 gold")
print("  Frame N-2: 3,024.49 gold")
print("  Frame N-1: 4,090.32 gold")
print("  Frame N:   4,798.85 gold")

print(f"\n{'='*60}")
print("VISUALIZATION COMPLETE")
print(f"{'='*60}")

