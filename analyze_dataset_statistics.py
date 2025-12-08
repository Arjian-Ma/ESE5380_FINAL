#!/usr/bin/env python3
"""
Analyze featured_data.parquet to compute correct dataset statistics
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Load the data
data_path = Path("Data/processed/featured_data.parquet")
print(f"Loading data from {data_path}...")
df = pd.read_parquet(data_path)

print(f"\n{'='*60}")
print("DATASET STATISTICS ANALYSIS")
print(f"{'='*60}\n")

# Basic info
print("1. BASIC INFORMATION")
print("-" * 60)
print(f"Total rows (temporal observations): {len(df):,}")
print(f"Total columns (features): {len(df.columns):,}")
print(f"Column names (first 10): {list(df.columns[:10])}")

# Match statistics
print(f"\n2. MATCH STATISTICS")
print("-" * 60)
unique_matches = df['match_id'].unique()
n_matches = len(unique_matches)
print(f"Number of matches: {n_matches}")

# Frames per game
frames_per_game = df.groupby('match_id').size()
print(f"\nFrames per game:")
print(f"  Median: {frames_per_game.median():.1f}")
print(f"  Mean: {frames_per_game.mean():.2f}")
print(f"  Max: {frames_per_game.max()}")
print(f"  Min: {frames_per_game.min()}")
print(f"  Std: {frames_per_game.std():.2f}")

# Duration statistics (assuming timestamp is in seconds or minutes)
if 'timestamp' in df.columns:
    # Get duration per match (last timestamp - first timestamp)
    match_durations = []
    for match_id in unique_matches:
        match_df = df[df['match_id'] == match_id]
        if len(match_df) > 0:
            timestamps = match_df['timestamp'].values
            duration = timestamps.max() - timestamps.min()
            match_durations.append(duration)
    
    match_durations = np.array(match_durations)
    
    # Check if timestamps are in seconds or minutes
    # If max duration > 100, likely in seconds, convert to minutes
    if match_durations.max() > 100:
        match_durations_min = match_durations / 60.0
        print(f"\nDuration in minutes (assuming timestamps in seconds):")
    else:
        match_durations_min = match_durations
        print(f"\nDuration in minutes:")
    
    print(f"  Median: {np.median(match_durations_min):.1f}")
    print(f"  Mean: {np.mean(match_durations_min):.2f}")
    print(f"  Max: {np.max(match_durations_min):.1f}")
    print(f"  Min: {np.min(match_durations_min):.1f}")
    print(f"  Std: {np.std(match_durations_min):.2f}")

# Participants per match
print(f"\n3. PARTICIPANTS")
print("-" * 60)
# Check if we have player columns
player_cols = [col for col in df.columns if 'Player' in col and 'Team' in col]
if player_cols:
    # Count unique players across all matches
    all_players = set()
    for match_id in unique_matches:
        match_df = df[df['match_id'] == match_id]
        if len(match_df) > 0:
            # Get first frame to check players
            first_frame = match_df.iloc[0]
            for i in range(1, 11):
                team_col = f'Player{i}_Team'
                if team_col in first_frame.index:
                    # We can't get unique player IDs from team info alone
                    # But we can check if there are player ID columns
                    pass
    
    # Check for player ID columns
    player_id_cols = [col for col in df.columns if 'player_id' in col.lower() or 'summoner' in col.lower()]
    if player_id_cols:
        print(f"Found player ID columns: {player_id_cols}")
        # Count unique players
        all_player_ids = set()
        for col in player_id_cols:
            all_player_ids.update(df[col].dropna().unique())
        print(f"Unique players: {len(all_player_ids)}")
    else:
        print("Note: Cannot determine unique players without player ID columns")
        print("Checking for player participation patterns...")
        
        # Try to infer from other columns
        # For now, we'll need to check the original data structure
        print("  (Player uniqueness requires match-level player tracking)")

# Participants completeness
print(f"\n4. PARTICIPANTS COMPLETENESS")
print("-" * 60)
# Check if all matches have exactly 10 participants
participants_per_match = []
for match_id in unique_matches:
    match_df = df[df['match_id'] == match_id]
    if len(match_df) > 0:
        # Count non-null player columns in first frame
        first_frame = match_df.iloc[0]
        player_cols_in_frame = [col for col in first_frame.index if 'Player' in col and '_Team' in col]
        n_players = len([col for col in player_cols_in_frame if pd.notna(first_frame[col])])
        participants_per_match.append(n_players)

if participants_per_match:
    participants_per_match = np.array(participants_per_match)
    print(f"Participants per match:")
    print(f"  Mean: {np.mean(participants_per_match):.1f}")
    print(f"  All matches have 10 participants: {np.all(participants_per_match == 10)}")
    print(f"  Min: {np.min(participants_per_match)}, Max: {np.max(participants_per_match)}")

# Missing values
print(f"\n5. MISSING VALUES ANALYSIS")
print("-" * 60)
missing_stats = df.isnull().sum()
missing_cols = missing_stats[missing_stats > 0].sort_values(ascending=False)
print(f"Columns with missing values: {len(missing_cols)}")
if len(missing_cols) > 0:
    print("\nTop columns with missing values:")
    for col, count in missing_cols.head(10).items():
        pct = (count / len(df)) * 100
        print(f"  {col}: {count} ({pct:.2f}%)")
else:
    print("  No missing values found")

# Gold lead reversal analysis
print(f"\n6. GOLD LEAD REVERSAL ANALYSIS")
print("-" * 60)
if 'Total_Gold_Difference' in df.columns:
    reversals = 0
    total_matches_analyzed = 0
    
    for match_id in unique_matches:
        match_df = df[df['match_id'] == match_id].sort_values('timestamp')
        if len(match_df) < 2:
            continue
        
        # Find 10-minute mark (approximately)
        # Assuming timestamps are in seconds, 10 minutes = 600 seconds
        # Or if in minutes, 10 minutes = 10
        timestamps = match_df['timestamp'].values
        if timestamps.max() > 100:  # Likely in seconds
            ten_min_sec = 600
        else:  # Likely in minutes
            ten_min_sec = 10
        
        # Find frame closest to 10 minutes
        ten_min_frame = match_df[match_df['timestamp'] <= ten_min_sec]
        if len(ten_min_frame) == 0:
            continue
        
        ten_min_gold = ten_min_frame.iloc[-1]['Total_Gold_Difference']
        final_gold = match_df.iloc[-1]['Total_Gold_Difference']
        
        # Check if sign flipped
        if (ten_min_gold > 0 and final_gold < 0) or (ten_min_gold < 0 and final_gold > 0):
            reversals += 1
        total_matches_analyzed += 1
    
    if total_matches_analyzed > 0:
        reversal_pct = (reversals / total_matches_analyzed) * 100
        print(f"Matches with gold lead reversal (10min → end): {reversals}/{total_matches_analyzed} ({reversal_pct:.2f}%)")
    else:
        print("Could not analyze gold lead reversals (timestamp format unclear)")
else:
    print("Total_Gold_Difference column not found")

# Feature dimensions summary
print(f"\n7. FEATURE DIMENSIONS SUMMARY")
print("-" * 60)
print(f"Total temporal observations (rows): {len(df):,}")
print(f"Total features (columns): {len(df.columns):,}")

# Group columns by type
id_cols = [col for col in df.columns if col in ['match_id', 'frame_idx', 'timestamp']]
team_diff_cols = [col for col in df.columns if 'Difference' in col and 'Total' in col]
player_cols = [col for col in df.columns if 'Player' in col]
other_cols = [col for col in df.columns if col not in id_cols + team_diff_cols + player_cols]

print(f"\nColumn breakdown:")
print(f"  Identifier columns: {len(id_cols)}")
print(f"  Team difference columns: {len(team_diff_cols)}")
print(f"  Player-level columns: {len(player_cols)}")
print(f"  Other columns: {len(other_cols)}")

# Player participation distribution (Gini coefficient)
print(f"\n8. PLAYER PARTICIPATION DISTRIBUTION")
print("-" * 60)
# This would require player IDs, which we may not have in the featured data
# We'll note this limitation
print("Note: Player participation analysis requires player ID tracking")
print("      This may need to be computed from the original xy_rows.csv data")

print(f"\n{'='*60}")
print("ANALYSIS COMPLETE")
print(f"{'='*60}")

# Save summary to file
summary = {
    "matches": n_matches,
    "temporal_observations": len(df),
    "features": len(df.columns),
    "frames_per_game_median": float(frames_per_game.median()),
    "frames_per_game_mean": float(frames_per_game.mean()),
    "frames_per_game_max": int(frames_per_game.max()),
    "frames_per_game_min": int(frames_per_game.min()),
    "frames_per_game_std": float(frames_per_game.std()),
}

if 'timestamp' in df.columns and len(match_durations) > 0:
    summary["duration_minutes_median"] = float(np.median(match_durations_min))
    summary["duration_minutes_mean"] = float(np.mean(match_durations_min))
    summary["duration_minutes_max"] = float(np.max(match_durations_min))
    summary["duration_minutes_min"] = float(np.min(match_durations_min))

if len(missing_cols) > 0:
    summary["missing_value_columns"] = {col: {"count": int(count), "percentage": float((count/len(df))*100)} 
                                        for col, count in missing_cols.items()}

if 'Total_Gold_Difference' in df.columns and total_matches_analyzed > 0:
    summary["gold_lead_reversal_count"] = reversals
    summary["gold_lead_reversal_percentage"] = float(reversal_pct)

import json
with open("dataset_statistics.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\nSummary saved to dataset_statistics.json")

