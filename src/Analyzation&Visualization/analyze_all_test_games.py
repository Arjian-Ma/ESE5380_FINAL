#!/usr/bin/env python3
"""
Analyze RMSE distribution across ALL test games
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

AutoregressiveHierarchicalPredictor = NN_module.AutoregressiveHierarchicalPredictor
FeatureGroups = NN_module.FeatureGroups

print("="*60)
print("ANALYZING ALL TEST GAMES")
print("="*60)

# Load data
print("\nLoading data...")
df = pd.read_parquet("Data/processed/featured_data.parquet")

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

print(f"✓ Total test games: {len(test_matches)}")

# Load model
checkpoint = torch.load('results/autoregressive_hierarchical_model.pth', weights_only=False)
scaler_dict = checkpoint['scaler_dict']
forecast_horizon = checkpoint['forecast_horizon']

fg = FeatureGroups()
model = AutoregressiveHierarchicalPredictor(fg, hidden_dim=32, lstm_layers=1, forecast_horizon=forecast_horizon)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

target_mean = scaler_dict['target_mean']
target_std = scaler_dict['target_std']

print(f"✓ Model loaded")
print(f"\nProcessing all {len(test_matches)} test games...")

# Evaluate ALL test games
all_rmses = []
all_maes = []
skipped = 0

for match_idx, match_id in enumerate(test_matches):
    if (match_idx + 1) % 50 == 0:
        print(f"  Processed {match_idx + 1}/{len(test_matches)} games...")
    
    game_data = test_df[test_df['match_id'] == match_id].copy().sort_values('frame_idx').reset_index(drop=True)
    
    total_frames = len(game_data)
    
    if total_frames < 15:
        skipped += 1
        continue
    
    # Use all frames EXCEPT last forecast_horizon as input
    cutoff_frame = total_frames - forecast_horizon
    input_data = game_data.iloc[:cutoff_frame].copy()
    target_data = game_data.iloc[cutoff_frame:].copy()
    
    # Extract features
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
    
    # Predict
    with torch.no_grad():
        predictions = model(batch_input)
        predictions_denorm = predictions[0].numpy() * target_std + target_mean
    
    # Get real values
    real_last = target_data['Total_Gold_Difference'].values
    
    # Calculate metrics
    min_len = min(len(real_last), len(predictions_denorm))
    rmse = np.sqrt(np.mean((real_last[:min_len] - predictions_denorm[:min_len]) ** 2))
    mae = np.mean(np.abs(real_last[:min_len] - predictions_denorm[:min_len]))
    
    all_rmses.append(rmse)
    all_maes.append(mae)

print(f"\n✓ Processed {len(all_rmses)} games (skipped {skipped} too short)")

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
bins = np.arange(0, min(15000, all_rmses.max() + 500), 500)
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
plt.savefig('results/test_rmse_distribution.png', dpi=300, bbox_inches='tight')
print(f"✓ Distribution plot saved to: results/test_rmse_distribution.png")

print(f"\n{'='*60}")
print("ANALYSIS COMPLETE")
print(f"{'='*60}")

