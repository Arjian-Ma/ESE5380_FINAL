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

# Import from NN_autoregressive module
import importlib.util
spec = importlib.util.spec_from_file_location("NN_auto", "src/models/NN_autoregressive.py")
NN_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(NN_module)

AutoregressiveHierarchicalPredictor = NN_module.AutoregressiveHierarchicalPredictor
FeatureGroups = NN_module.FeatureGroups

print("="*60)
print("CATEGORIZING TEST GAMES BY PERFORMANCE")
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

print(f"✓ Test set: {len(test_matches)} matches")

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

# Helper function to predict a game
def predict_game(match_id, game_data):
    total_frames = len(game_data)
    if total_frames < 15:
        return None
    
    cutoff_frame = total_frames - forecast_horizon
    input_data = game_data.iloc[:cutoff_frame].copy()
    target_data = game_data.iloc[cutoff_frame:].copy()
    
    # Extract and normalize features
    x1_seq = input_data[fg.damage_features].values
    x2_seq = input_data[fg.vision_features].values
    y_history = input_data['Total_Gold_Difference'].values
    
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
    
    real_last = target_data['Total_Gold_Difference'].values
    min_len = min(len(real_last), len(predictions_denorm))
    rmse = np.sqrt(np.mean((real_last[:min_len] - predictions_denorm[:min_len]) ** 2))
    
    return {
        'match_id': match_id,
        'real_full': game_data['Total_Gold_Difference'].values,
        'frames_full': game_data['frame_idx'].values,
        'cutoff_frame': cutoff_frame,
        'predicted_last': predictions_denorm,
        'real_last': real_last,
        'frames_last': target_data['frame_idx'].values,
        'rmse': rmse
    }

# Categorize all test games
print(f"\nCategorizing all test games by RMSE...")
categories = {
    'excellent': [],  # < 1000
    'good': [],       # 1000-2000
    'moderate': [],   # 2000-3000
    'challenging': [] # > 3000
}

for match_idx, match_id in enumerate(test_matches):
    if (match_idx + 1) % 100 == 0:
        print(f"  Categorized {match_idx + 1}/{len(test_matches)} games...")
    
    game_data = test_df[test_df['match_id'] == match_id].copy().sort_values('frame_idx').reset_index(drop=True)
    result = predict_game(match_id, game_data)
    
    if result is None:
        continue
    
    rmse = result['rmse']
    
    if rmse < 1000:
        categories['excellent'].append(result)
    elif rmse < 2000:
        categories['good'].append(result)
    elif rmse < 3000:
        categories['moderate'].append(result)
    else:
        categories['challenging'].append(result)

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
        
        real_full = game['real_full']
        frames_full = game['frames_full']
        cutoff = game['cutoff_frame']
        pred_last = game['predicted_last']
        real_last = game['real_last']
        frames_last = game['frames_last']
        
        # Plot known history
        ax.plot(frames_full[:cutoff], real_full[:cutoff], 'b-', 
               label='Known', linewidth=2, marker='o', markersize=2.5, alpha=0.6)
        
        # Plot real endgame
        ax.plot(frames_last, real_last, color=category_colors[cat_name], linestyle='-',
               label='Real', linewidth=3, marker='*', markersize=7, alpha=0.9, zorder=5)
        
        # Plot predicted endgame
        ax.plot(frames_last[:len(pred_last)], pred_last, 'r--', 
               label='Pred', linewidth=2.5, marker='D', markersize=5, alpha=0.8, zorder=4)
        
        # Vertical line at cutoff
        ax.axvline(x=frames_full[cutoff-1], color='orange', linestyle=':', linewidth=1.5, alpha=0.6)
        
        # Shade forecast region
        if len(frames_last) > 0:
            ax.axvspan(frames_last[0], frames_last[-1], alpha=0.12, color='yellow')
        
        ax.axhline(y=0, color='k', linestyle=':', linewidth=0.8, alpha=0.5)
        
        ax.set_xlabel('Frame', fontsize=7)
        ax.set_ylabel('Gold', fontsize=7)
        
        ax.set_title(f'G{plot_idx+1}: RMSE={game["rmse"]:.0f}', 
                     fontsize=8, fontweight='bold')
        ax.legend(fontsize=5, loc='best')
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=6)
    
    plt.suptitle(f'{category_titles[cat_name]} - Endgame Forecasting', 
                 fontsize=18, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(f'results/endgame_{cat_name}_games.png', dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved to: results/endgame_{cat_name}_games.png")
    plt.close()

print(f"\n{'='*60}")
print("ALL VISUALIZATIONS COMPLETE")
print(f"{'='*60}")
print("\nGenerated files:")
print("  1. results/endgame_excellent_games.png  - 20 games with RMSE < 1,000")
print("  2. results/endgame_good_games.png       - 20 games with 1,000 ≤ RMSE < 2,000")
print("  3. results/endgame_moderate_games.png   - 20 games with 2,000 ≤ RMSE < 3,000")
print("  4. results/endgame_challenging_games.png - 20 games with RMSE ≥ 3,000")

