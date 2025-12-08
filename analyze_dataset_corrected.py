#!/usr/bin/env python3
"""
Analyze featured_data.parquet to compute correct dataset statistics
"""

import pandas as pd
import numpy as np
import json
from tqdm import tqdm

print("Loading data...")
df = pd.read_parquet("Data/processed/featured_data.parquet")

print(f"\n{'='*60}")
print("CORRECTED DATASET STATISTICS")
print(f"{'='*60}\n")

# Basic statistics
n_matches = df['match_id'].nunique()
n_rows = len(df)
n_cols = len(df.columns)

print("1. BASIC INFORMATION")
print("-" * 60)
print(f"Total temporal observations (rows): {n_rows:,}")
print(f"Total features (columns): {n_cols}")
print(f"Number of matches: {n_matches:,}")

# Frames per game
frames_per_game = df.groupby('match_id').size()
print(f"\n2. FRAMES PER GAME")
print("-" * 60)
print(f"  Median: {frames_per_game.median():.1f}")
print(f"  Mean: {frames_per_game.mean():.2f}")
print(f"  Max: {frames_per_game.max()}")
print(f"  Min: {frames_per_game.min()}")
print(f"  Std: {frames_per_game.std():.2f}")

# Duration statistics
print(f"\n3. MATCH DURATION (MINUTES)")
print("-" * 60)
match_durations = []
unique_match_ids = df['match_id'].unique()
print(f"Computing durations for {len(unique_match_ids):,} matches...")
for match_id in tqdm(unique_match_ids, desc="Processing matches", unit="match"):
    match_df = df[df['match_id'] == match_id]
    if len(match_df) > 0:
        timestamps = match_df['timestamp'].values
        duration = timestamps.max() - timestamps.min()
        match_durations.append(duration)

match_durations = np.array(match_durations)

# Check if timestamps are in seconds or minutes
if match_durations.max() > 100:
    match_durations_min = match_durations / 60.0
    print("(Timestamps converted from seconds to minutes)")
else:
    match_durations_min = match_durations

print(f"  Median: {np.median(match_durations_min):.1f}")
print(f"  Mean: {np.mean(match_durations_min):.2f}")
print(f"  Max: {np.max(match_durations_min):.1f}")
print(f"  Min: {np.min(match_durations_min):.1f}")
print(f"  Std: {np.std(match_durations_min):.2f}")

# Participants - check if we have player columns
print(f"\n4. PARTICIPANTS")
print("-" * 60)
# Check for player team columns
player_team_cols = [col for col in df.columns if 'Player' in col and '_Team' in col]
if player_team_cols:
    # Sample a match to check participants
    sample_match = df[df['match_id'] == df['match_id'].iloc[0]]
    first_frame = sample_match.iloc[0]
    n_players_in_sample = sum([1 for col in player_team_cols if pd.notna(first_frame[col])])
    print(f"Players per match (from sample): {n_players_in_sample}")
    print(f"Expected: 10 (standard League of Legends format)")
    print(f"All matches have 10 participants: Checking...")
    
    # Check all matches
    all_have_10 = True
    for match_id in df['match_id'].unique()[:100]:  # Sample check
        match_df = df[df['match_id'] == match_id]
        if len(match_df) > 0:
            first_frame = match_df.iloc[0]
            n_players = sum([1 for col in player_team_cols if pd.notna(first_frame[col])])
            if n_players != 10:
                all_have_10 = False
                break
    print(f"  (Sample check: {'All have 10' if all_have_10 else 'Some may not have 10'})")

# Missing values
print(f"\n5. MISSING VALUES")
print("-" * 60)
missing_stats = df.isnull().sum()
missing_cols = missing_stats[missing_stats > 0].sort_values(ascending=False)
print(f"Columns with missing values: {len(missing_cols)}")
if len(missing_cols) > 0:
    print("\nColumns with missing values:")
    for col, count in missing_cols.items():
        pct = (count / len(df)) * 100
        print(f"  {col}: {count:,} ({pct:.2f}%)")
else:
    print("  No missing values found")

# Gold lead reversal
print(f"\n6. GOLD LEAD REVERSAL (10min → end)")
print("-" * 60)
if 'Total_Gold_Difference' in df.columns:
    reversals = 0
    total_analyzed = 0
    unique_match_ids = df['match_id'].unique()
    print(f"Analyzing gold lead reversals for {len(unique_match_ids):,} matches...")
    
    for match_id in tqdm(unique_match_ids, desc="Analyzing reversals", unit="match"):
        match_df = df[df['match_id'] == match_id].sort_values('timestamp')
        if len(match_df) < 2:
            continue
        
        timestamps = match_df['timestamp'].values
        # Determine if timestamps are in seconds or minutes
        if timestamps.max() > 100:  # Likely seconds
            ten_min_threshold = 600  # 10 minutes in seconds
        else:  # Likely minutes
            ten_min_threshold = 10
        
        # Find frame closest to 10 minutes
        ten_min_frame = match_df[match_df['timestamp'] <= ten_min_threshold]
        if len(ten_min_frame) == 0:
            continue
        
        ten_min_gold = ten_min_frame.iloc[-1]['Total_Gold_Difference']
        final_gold = match_df.iloc[-1]['Total_Gold_Difference']
        
        # Check if sign flipped (accounting for zero)
        if pd.notna(ten_min_gold) and pd.notna(final_gold):
            if (ten_min_gold > 0 and final_gold < 0) or (ten_min_gold < 0 and final_gold > 0):
                reversals += 1
            total_analyzed += 1
    
    if total_analyzed > 0:
        reversal_pct = (reversals / total_analyzed) * 100
        print(f"Matches with gold lead reversal: {reversals:,}/{total_analyzed:,} ({reversal_pct:.2f}%)")
    else:
        print("Could not analyze (no valid matches)")
else:
    print("Total_Gold_Difference column not found")

# Feature breakdown
print(f"\n7. FEATURE BREAKDOWN")
print("-" * 60)
id_cols = [col for col in df.columns if col in ['match_id', 'frame_idx', 'timestamp', 'Y_won']]
team_diff_cols = [col for col in df.columns if 'Difference' in col or 'Diff' in col]
player_cols = [col for col in df.columns if 'Player' in col]
other_cols = [col for col in df.columns if col not in id_cols + team_diff_cols + player_cols]

print(f"  Identifier columns: {len(id_cols)}")
print(f"  Team difference columns: {len(team_diff_cols)}")
print(f"  Player-level columns: {len(player_cols)}")
print(f"  Other columns: {len(other_cols)}")
print(f"  Total: {len(id_cols) + len(team_diff_cols) + len(player_cols) + len(other_cols)}")

# Summary table
print(f"\n{'='*60}")
print("SUMMARY TABLE")
print(f"{'='*60}")
print(f"{'Metric':<40} {'Value':<20}")
print("-" * 60)
print(f"{'Matches':<40} {n_matches:,}")
print(f"{'Temporal observations (rows)':<40} {n_rows:,}")
print(f"{'Features (columns)':<40} {n_cols}")
print(f"{'Frames per game (median)':<40} {frames_per_game.median():.1f}")
print(f"{'Frames per game (mean)':<40} {frames_per_game.mean():.2f}")
print(f"{'Frames per game (max)':<40} {frames_per_game.max()}")
print(f"{'Duration in minutes (median)':<40} {np.median(match_durations_min):.1f}")
print(f"{'Duration in minutes (mean)':<40} {np.mean(match_durations_min):.2f}")
print(f"{'Duration in minutes (max)':<40} {np.max(match_durations_min):.1f}")

if len(missing_cols) > 0:
    print(f"{'Columns with missing values':<40} {len(missing_cols)}")
    for col in missing_cols.head(3).index:
        pct = (missing_stats[col] / len(df)) * 100
        print(f"  - {col}: {pct:.2f}%")

if 'Total_Gold_Difference' in df.columns and total_analyzed > 0:
    print(f"{'Gold-lead sign flip (10m → end)':<40} {reversal_pct:.2f}%")

print(f"\n{'='*60}")

# Save results
results = {
    "matches": int(n_matches),
    "temporal_observations": int(n_rows),
    "features": int(n_cols),
    "frames_per_game": {
        "median": float(frames_per_game.median()),
        "mean": float(frames_per_game.mean()),
        "max": int(frames_per_game.max()),
        "min": int(frames_per_game.min()),
        "std": float(frames_per_game.std())
    },
    "duration_minutes": {
        "median": float(np.median(match_durations_min)),
        "mean": float(np.mean(match_durations_min)),
        "max": float(np.max(match_durations_min)),
        "min": float(np.min(match_durations_min)),
        "std": float(np.std(match_durations_min))
    },
    "missing_values": {col: {"count": int(count), "percentage": float((count/n_rows)*100)} 
                          for col, count in missing_cols.items()} if len(missing_cols) > 0 else {},
    "gold_lead_reversal": {
        "count": int(reversals),
        "total_analyzed": int(total_analyzed),
        "percentage": float(reversal_pct)
    } if 'Total_Gold_Difference' in df.columns and total_analyzed > 0 else {}
}

with open("corrected_dataset_statistics.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nResults saved to corrected_dataset_statistics.json")

