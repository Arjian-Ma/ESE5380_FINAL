#!/usr/bin/env python3
"""
Gradient Boosting Classifier for League of Legends match prediction
Classification version predicting win/loss (Y_won) instead of regression
Predicts at a specific frame_idx (e.g., 15 minutes into the game)
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import os
from tqdm import tqdm
from datetime import datetime

# Configuration
PREDICTION_FRAME_IDX = 10  # Predict at 15 minutes (frame_idx = 15)
OUTPUT_DIR = "results/Model_GradientBoostTree_Classification"

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("\n" + "="*60)
print("GRADIENT BOOSTING CLASSIFIER - WIN PREDICTION")
print("="*60)
print(f"Prediction Frame Index: {PREDICTION_FRAME_IDX}")
print(f"Output Directory: {OUTPUT_DIR}")
print("="*60)

# Load data
print("\n" + "="*60)
print("LOADING DATA")
print("="*60)
print("Loading data from parquet file...")
df = pd.read_parquet("Data/processed/featured_data.parquet")

print(f"✓ Full data loaded: {df.shape}")
print(f"Frame index range: {df['frame_idx'].min()} to {df['frame_idx'].max()}")

# Filter data: only use frames up to PREDICTION_FRAME_IDX
print(f"\nFiltering data for frame_idx <= {PREDICTION_FRAME_IDX}...")
df_filtered = df[df['frame_idx'] <= PREDICTION_FRAME_IDX].copy()
print(f"Filtered data shape: {df_filtered.shape}")

# Check game durations and filter out games shorter than PREDICTION_FRAME_IDX
print(f"\nChecking game durations...")
game_durations = df_filtered.groupby('match_id')['frame_idx'].max()
games_to_keep = game_durations[game_durations >= PREDICTION_FRAME_IDX].index
print(f"Total games: {len(df_filtered['match_id'].unique())}")
print(f"Games with duration >= {PREDICTION_FRAME_IDX}: {len(games_to_keep)}")
print(f"Games to exclude (too short): {len(df_filtered['match_id'].unique()) - len(games_to_keep)}")

df_filtered = df_filtered[df_filtered['match_id'].isin(games_to_keep)].copy()
print(f"Final filtered data shape: {df_filtered.shape}")

# Consolidate all frames 0 to PREDICTION_FRAME_IDX into a single row per match
# This concatenates features from all frames horizontally
print(f"\nConsolidating frames 0 to {PREDICTION_FRAME_IDX} into single rows per match...")
print("This will create one row per match with features from all frames concatenated")

# Get feature columns first (exclude match_id, frame_idx, timestamp, Y_won)
exclude_cols_temp = ['match_id', 'frame_idx', 'timestamp', 'Y_won']
feature_cols = [col for col in df_filtered.columns if col not in exclude_cols_temp]

def consolidate_match_frames(group):
    """Consolidate all frames for a match into a single row"""
    # Sort by frame_idx to ensure consistent ordering
    group_sorted = group.sort_values('frame_idx')
    
    # Get Y_won (should be same for all frames, take first)
    y_won = group_sorted['Y_won'].iloc[0]
    match_id = group_sorted['match_id'].iloc[0]
    
    # Concatenate features from each frame
    consolidated_features = {}
    for idx, row in group_sorted.iterrows():
        frame_idx = int(row['frame_idx'])
        for col in feature_cols:
            # Add frame suffix to feature name
            consolidated_features[f"{col}_frame{frame_idx}"] = row[col]
    
    # Add match_id and Y_won
    consolidated_features['match_id'] = match_id
    consolidated_features['Y_won'] = y_won
    
    return pd.Series(consolidated_features)

# Group by match_id and consolidate
print("Processing matches...")
consolidated_rows = []
for match_id, group in tqdm(df_filtered.groupby('match_id'), desc="Consolidating matches"):
    consolidated_row = consolidate_match_frames(group)
    consolidated_rows.append(consolidated_row)

df_consolidated = pd.DataFrame(consolidated_rows)
print(f"Consolidated data shape: {df_consolidated.shape}")
print(f"Expected shape: ({len(games_to_keep)}, {len(feature_cols) * (PREDICTION_FRAME_IDX + 1) + 2})")

# Check Y_won distribution (now per match, not per frame)
print(f"\nY_won distribution (per match):")
print(df_consolidated['Y_won'].value_counts())
print(f"Total matches: {len(df_consolidated)}")
print(f"Class balance: {df_consolidated['Y_won'].mean():.3f} (1 = win)")

# Keep all features - no leakage removal for this trial
print(f"\nKeeping all features (no leakage removal for this trial)")

# Split data by match_id (70% train, 15% val, 15% test)
unique_matches = df_consolidated['match_id'].unique()
n_matches = len(unique_matches)
print(f"\nTotal unique matches: {n_matches}")

np.random.seed(42)
shuffled_matches = np.random.permutation(unique_matches)

n_train = int(n_matches * 0.7)
n_val = int(n_matches * 0.15)

train_matches = shuffled_matches[:n_train]
val_matches = shuffled_matches[n_train:n_train + n_val]
test_matches = shuffled_matches[n_train + n_val:]

train_df = df_consolidated[df_consolidated['match_id'].isin(train_matches)].copy()
val_df = df_consolidated[df_consolidated['match_id'].isin(val_matches)].copy()
test_df = df_consolidated[df_consolidated['match_id'].isin(test_matches)].copy()

print(f"\nData split:")
print(f"Train: {train_df.shape} ({len(train_matches)} matches)")
print(f"Val: {val_df.shape} ({len(val_matches)} matches)")
print(f"Test: {test_df.shape} ({len(test_matches)} matches)")

# Prepare features and labels
label_col = 'Y_won'
exclude_cols = ['match_id', label_col]
feature_columns = [col for col in df_consolidated.columns if col not in exclude_cols]

print(f"\nNumber of features: {len(feature_columns)}")
print(f"Features per frame: {len(feature_columns) // (PREDICTION_FRAME_IDX + 1)}")
print(f"Total frames: {PREDICTION_FRAME_IDX + 1}")
print(f"First 10 features: {feature_columns[:10]}")

# Prepare X and y
X_train = train_df[feature_columns].values
y_train = train_df[label_col].values

X_val = val_df[feature_columns].values
y_val = val_df[label_col].values

X_test = test_df[feature_columns].values
y_test = test_df[label_col].values

# Handle any NaN values
X_train = np.nan_to_num(X_train, nan=0.0)
X_val = np.nan_to_num(X_val, nan=0.0)
X_test = np.nan_to_num(X_test, nan=0.0)

print(f"\nTrain samples: {len(X_train)}")
print(f"Val samples: {len(X_val)}")
print(f"Test samples: {len(X_test)}")

# Train Gradient Boosting Classifier
print("\n" + "="*60)
print("TRAINING GRADIENT BOOSTING CLASSIFIER")
print("="*60)

n_estimators = 200
gb_model = GradientBoostingClassifier(
    n_estimators=n_estimators,
    learning_rate=0.1,
    max_depth=5,
    min_samples_split=2,
    min_samples_leaf=1,
    subsample=1.0,
    random_state=42,
    verbose=0,
    warm_start=True
)

# Track metrics during training
train_accuracies = []
val_accuracies = []
train_f1_scores = []
val_f1_scores = []

print(f"Training with {n_estimators} estimators...")

# Train incrementally to track metrics
for i in tqdm(range(1, n_estimators + 1), desc="Training", unit="estimator"):
    gb_model.set_params(n_estimators=i)
    gb_model.fit(X_train, y_train)
    
    # Calculate metrics every 10 estimators for efficiency
    if i % 10 == 0 or i == n_estimators:
        train_pred = gb_model.predict(X_train)
        val_pred = gb_model.predict(X_val)
        
        train_acc = accuracy_score(y_train, train_pred)
        val_acc = accuracy_score(y_val, val_pred)
        train_f1 = f1_score(y_train, train_pred)
        val_f1 = f1_score(y_val, val_pred)
        
        train_accuracies.append((i, train_acc))
        val_accuracies.append((i, val_acc))
        train_f1_scores.append((i, train_f1))
        val_f1_scores.append((i, val_f1))

print("\n✓ Training complete!")

# Make predictions
y_train_pred = gb_model.predict(X_train)
y_val_pred = gb_model.predict(X_val)
y_test_pred = gb_model.predict(X_test)

# Get prediction probabilities (winning rate)
y_train_proba = gb_model.predict_proba(X_train)[:, 1]
y_val_proba = gb_model.predict_proba(X_val)[:, 1]
y_test_proba = gb_model.predict_proba(X_test)[:, 1]

# Calculate metrics for all sets
def print_metrics(y_true, y_pred, y_proba, set_name):
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_proba)
    except ValueError:
        auc = 0.0
    
    print(f"\n{'='*60}")
    print(f"{set_name} METRICS")
    print(f"{'='*60}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"ROC AUC: {auc:.4f}")
    print(f"Average Winning Rate (predicted): {y_proba.mean():.4f}")
    print(f"Actual Win Rate: {y_true.mean():.4f}")
    
    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc
    }

train_metrics = print_metrics(y_train, y_train_pred, y_train_proba, "TRAINING SET")
val_metrics = print_metrics(y_val, y_val_pred, y_val_proba, "VALIDATION SET")
test_metrics = print_metrics(y_test, y_test_pred, y_test_proba, "TEST SET")

# Feature importance analysis
feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': gb_model.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\n{'='*60}")
print("TOP 20 MOST IMPORTANT FEATURES")
print(f"{'='*60}")
print(feature_importance.head(20).to_string(index=False))

# Create comprehensive visualization
fig = plt.figure(figsize=(20, 16))

# Plot 1: Training and Validation Accuracy over iterations
plt.subplot(3, 3, 1)
train_iters, train_acc_vals = zip(*train_accuracies)
val_iters, val_acc_vals = zip(*val_accuracies)
plt.plot(train_iters, train_acc_vals, 'b-', label='Training Accuracy', linewidth=2)
plt.plot(val_iters, val_acc_vals, 'r-', label='Validation Accuracy', linewidth=2)
plt.axhline(y=test_metrics['accuracy'], color='g', linestyle='--', linewidth=2, 
            label=f"Test Accuracy: {test_metrics['accuracy']:.4f}")
plt.xlabel('Number of Estimators', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title(f'Training and Validation Accuracy (Frame {PREDICTION_FRAME_IDX})', fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.ylim([0.5, 1.0])

# Plot 2: Training and Validation F1 Score over iterations
plt.subplot(3, 3, 2)
train_iters, train_f1_vals = zip(*train_f1_scores)
val_iters, val_f1_vals = zip(*val_f1_scores)
plt.plot(train_iters, train_f1_vals, 'b-', label='Training F1', linewidth=2)
plt.plot(val_iters, val_f1_vals, 'r-', label='Validation F1', linewidth=2)
plt.axhline(y=test_metrics['f1'], color='g', linestyle='--', linewidth=2, 
            label=f"Test F1: {test_metrics['f1']:.4f}")
plt.xlabel('Number of Estimators', fontsize=12)
plt.ylabel('F1 Score', fontsize=12)
plt.title(f'Training and Validation F1 Score (Frame {PREDICTION_FRAME_IDX})', fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.ylim([0.5, 1.0])

# Plot 3: ROC Curve for Test Set
plt.subplot(3, 3, 3)
fpr, tpr, thresholds = roc_curve(y_test, y_test_proba)
plt.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC Curve (AUC = {test_metrics["auc"]:.4f})')
plt.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Random Classifier')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title(f'ROC Curve - Test Set (Frame {PREDICTION_FRAME_IDX})', fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)

# Plot 4: Confusion Matrix - Test Set
plt.subplot(3, 3, 4)
cm = confusion_matrix(y_test, y_test_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
plt.xlabel('Predicted', fontsize=12)
plt.ylabel('Actual', fontsize=12)
plt.title(f'Confusion Matrix - Test Set (Frame {PREDICTION_FRAME_IDX})', fontsize=14, fontweight='bold')
plt.xticks([0.5, 1.5], ['Lose (0)', 'Win (1)'])
plt.yticks([0.5, 1.5], ['Lose (0)', 'Win (1)'])

# Plot 5: Winning Rate Distribution - Test Set
plt.subplot(3, 3, 5)
plt.hist(y_test_proba[y_test == 0], bins=30, alpha=0.5, label='Actual Losses', color='red', edgecolor='black')
plt.hist(y_test_proba[y_test == 1], bins=30, alpha=0.5, label='Actual Wins', color='green', edgecolor='black')
plt.xlabel('Predicted Winning Rate', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.title(f'Predicted Winning Rate Distribution - Test Set (Frame {PREDICTION_FRAME_IDX})', fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3, axis='y')

# Plot 6: Top 20 Feature Importances
plt.subplot(3, 3, 6)
top_features = feature_importance.head(20)
plt.barh(range(len(top_features)), top_features['importance'], color='steelblue', edgecolor='k')
plt.yticks(range(len(top_features)), top_features['feature'], fontsize=9)
plt.xlabel('Importance', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.title(f'Top 20 Feature Importances (Frame {PREDICTION_FRAME_IDX})', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.grid(True, alpha=0.3, axis='x')

# Plot 7: Predicted vs Actual Winning Rate by Match
plt.subplot(3, 3, 7)
# Group by match_id and calculate average predicted winning rate
test_df_with_pred = test_df.copy()
test_df_with_pred['predicted_win_rate'] = y_test_proba
test_df_with_pred['predicted_class'] = y_test_pred

match_stats = test_df_with_pred.groupby('match_id').agg({
    'Y_won': 'first',  # Should be same for all rows in a match
    'predicted_win_rate': 'mean',
    'predicted_class': 'first'
}).reset_index()

plt.scatter(match_stats['Y_won'], match_stats['predicted_win_rate'], 
           alpha=0.6, s=50, edgecolors='k', linewidth=0.5)
plt.axhline(y=0.5, color='r', linestyle='--', linewidth=2, label='Decision Threshold (0.5)')
plt.xlabel('Actual Outcome (0=Lose, 1=Win)', fontsize=12)
plt.ylabel('Predicted Winning Rate', fontsize=12)
plt.title(f'Predicted Win Rate vs Actual Outcome - Test Set (Frame {PREDICTION_FRAME_IDX})', 
          fontsize=14, fontweight='bold')
plt.xticks([0, 1], ['Lose', 'Win'])
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)

# Plot 8: Metrics Comparison
plt.subplot(3, 3, 8)
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1', 'ROC AUC']
train_vals = [train_metrics['accuracy'], train_metrics['precision'], 
              train_metrics['recall'], train_metrics['f1'], train_metrics['auc']]
val_vals = [val_metrics['accuracy'], val_metrics['precision'], 
            val_metrics['recall'], val_metrics['f1'], val_metrics['auc']]
test_vals = [test_metrics['accuracy'], test_metrics['precision'], 
             test_metrics['recall'], test_metrics['f1'], test_metrics['auc']]

x = np.arange(len(metrics_names))
width = 0.25

plt.bar(x - width, train_vals, width, label='Train', color='blue', alpha=0.7, edgecolor='k')
plt.bar(x, val_vals, width, label='Val', color='orange', alpha=0.7, edgecolor='k')
plt.bar(x + width, test_vals, width, label='Test', color='green', alpha=0.7, edgecolor='k')

plt.xlabel('Metrics', fontsize=12)
plt.ylabel('Score', fontsize=12)
plt.title(f'Metrics Comparison (Frame {PREDICTION_FRAME_IDX})', fontsize=14, fontweight='bold')
plt.xticks(x, metrics_names, rotation=45, ha='right')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3, axis='y')
plt.ylim([0, 1.1])

# Plot 9: Classification Report Visualization
plt.subplot(3, 3, 9)
report = classification_report(y_test, y_test_pred, output_dict=True, zero_division=0)
report_df = pd.DataFrame(report).transpose()
report_df = report_df.iloc[:-3, :4]  # Remove support and averages, keep precision, recall, f1

sns.heatmap(report_df, annot=True, fmt='.3f', cmap='YlOrRd', cbar=True, 
            xticklabels=['Precision', 'Recall', 'F1-Score', 'Support'],
            yticklabels=['Class 0 (Lose)', 'Class 1 (Win)'])
plt.title(f'Classification Report - Test Set (Frame {PREDICTION_FRAME_IDX})', fontsize=14, fontweight='bold')
plt.ylabel('Class', fontsize=12)
plt.xlabel('Metric', fontsize=12)

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/gradient_boosting_classification_results_frame{PREDICTION_FRAME_IDX}.png', 
            dpi=300, bbox_inches='tight')
print(f"\n{'='*60}")
print(f"✓ Comprehensive visualization saved as '{OUTPUT_DIR}/gradient_boosting_classification_results_frame{PREDICTION_FRAME_IDX}.png'")
print(f"{'='*60}")

# Create detailed feature importance plot
plt.figure(figsize=(12, 10))
top_features = feature_importance.head(30)
plt.barh(range(len(top_features)), top_features['importance'], color='steelblue', edgecolor='k', linewidth=0.5)
plt.yticks(range(len(top_features)), top_features['feature'])
plt.xlabel('Importance', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.title(f'Top 30 Feature Importances - Gradient Boosting Classifier (Frame {PREDICTION_FRAME_IDX})', 
          fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/gradient_boosting_classification_feature_importance_frame{PREDICTION_FRAME_IDX}.png', 
            dpi=300, bbox_inches='tight')
print(f"✓ Feature importance plot saved as '{OUTPUT_DIR}/gradient_boosting_classification_feature_importance_frame{PREDICTION_FRAME_IDX}.png'")

# Save feature importance to CSV
feature_importance.to_csv(f'{OUTPUT_DIR}/feature_importance_frame{PREDICTION_FRAME_IDX}.csv', index=False)
print(f"✓ Feature importance CSV saved as '{OUTPUT_DIR}/feature_importance_frame{PREDICTION_FRAME_IDX}.csv'")

# Create winning rate analysis plot
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Winning rate by threshold
axes[0, 0].hist(y_test_proba, bins=50, alpha=0.7, color='steelblue', edgecolor='black')
axes[0, 0].axvline(x=0.5, color='r', linestyle='--', linewidth=2, label='Threshold (0.5)')
axes[0, 0].set_xlabel('Predicted Winning Rate', fontsize=12)
axes[0, 0].set_ylabel('Frequency', fontsize=12)
axes[0, 0].set_title(f'Distribution of Predicted Winning Rates - Test Set (Frame {PREDICTION_FRAME_IDX})', 
                     fontsize=14, fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3, axis='y')

# Calibration plot: Predicted probability vs Actual frequency
axes[0, 1].hist(y_test_proba[y_test == 1], bins=20, alpha=0.5, label='Wins', color='green', edgecolor='black')
axes[0, 1].hist(y_test_proba[y_test == 0], bins=20, alpha=0.5, label='Losses', color='red', edgecolor='black')
axes[0, 1].set_xlabel('Predicted Winning Rate', fontsize=12)
axes[0, 1].set_ylabel('Frequency', fontsize=12)
axes[0, 1].set_title(f'Predicted Win Rate by Actual Outcome - Test Set (Frame {PREDICTION_FRAME_IDX})', 
                     fontsize=14, fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3, axis='y')

# Precision-Recall curve
from sklearn.metrics import precision_recall_curve, average_precision_score
precision, recall, pr_thresholds = precision_recall_curve(y_test, y_test_proba)
avg_precision = average_precision_score(y_test, y_test_proba)
axes[1, 0].plot(recall, precision, 'b-', linewidth=2, label=f'PR Curve (AP = {avg_precision:.4f})')
axes[1, 0].set_xlabel('Recall', fontsize=12)
axes[1, 0].set_ylabel('Precision', fontsize=12)
axes[1, 0].set_title(f'Precision-Recall Curve - Test Set (Frame {PREDICTION_FRAME_IDX})', 
                     fontsize=14, fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Winning rate accuracy by bins
bins = np.linspace(0, 1, 11)
bin_centers = (bins[:-1] + bins[1:]) / 2
bin_indices = np.digitize(y_test_proba, bins) - 1
bin_accuracies = []
for i in range(len(bins) - 1):
    mask = bin_indices == i
    if mask.sum() > 0:
        bin_accuracies.append(accuracy_score(y_test[mask], y_test_pred[mask]))
    else:
        bin_accuracies.append(np.nan)

axes[1, 1].bar(bin_centers, bin_accuracies, width=0.08, alpha=0.7, color='steelblue', edgecolor='black')
axes[1, 1].axhline(y=test_metrics['accuracy'], color='r', linestyle='--', linewidth=2, 
                   label=f'Overall Accuracy: {test_metrics["accuracy"]:.4f}')
axes[1, 1].set_xlabel('Predicted Winning Rate Bin', fontsize=12)
axes[1, 1].set_ylabel('Accuracy', fontsize=12)
axes[1, 1].set_title(f'Accuracy by Predicted Win Rate Bins - Test Set (Frame {PREDICTION_FRAME_IDX})', 
                     fontsize=14, fontweight='bold')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3, axis='y')
axes[1, 1].set_ylim([0, 1.1])

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/gradient_boosting_classification_winrate_analysis_frame{PREDICTION_FRAME_IDX}.png', 
            dpi=300, bbox_inches='tight')
print(f"✓ Winning rate analysis plot saved as '{OUTPUT_DIR}/gradient_boosting_classification_winrate_analysis_frame{PREDICTION_FRAME_IDX}.png'")

print(f"\n{'='*60}")
print("TRAINING COMPLETE")
print(f"{'='*60}")
print(f"\nSummary:")
print(f"  - Prediction Frame: {PREDICTION_FRAME_IDX}")
print(f"  - Test Accuracy: {test_metrics['accuracy']:.4f}")
print(f"  - Test F1 Score: {test_metrics['f1']:.4f}")
print(f"  - Test ROC AUC: {test_metrics['auc']:.4f}")
print(f"  - Average Predicted Win Rate: {y_test_proba.mean():.4f}")
print(f"  - Actual Win Rate: {y_test.mean():.4f}")
print(f"{'='*60}\n")

"""
The generated plots show the following:

1. COMPREHENSIVE RESULTS PLOT (9 subplots):
   a) Training/Validation Accuracy: Shows how model accuracy improves during training.
      - Higher is better. Large gap between train/val suggests overfitting.
   b) Training/Validation F1 Score: Balanced metric considering precision and recall.
      - F1 = 2*(precision*recall)/(precision+recall). Higher is better.
   c) ROC Curve: Shows true positive rate vs false positive rate at different thresholds.
      - Area under curve (AUC) closer to 1.0 = better classifier.
      - Diagonal line = random guessing (AUC = 0.5).
   d) Confusion Matrix: Shows actual vs predicted classifications.
      - Top-left: True Negatives (correctly predicted losses)
      - Top-right: False Positives (predicted win but actually lost)
      - Bottom-left: False Negatives (predicted loss but actually won)
      - Bottom-right: True Positives (correctly predicted wins)
   e) Winning Rate Distribution: Histogram of predicted probabilities.
      - Shows if model is confident (peaks near 0 and 1) or uncertain (spread).
      - Green = actual wins, Red = actual losses.
   f) Top 20 Feature Importances: Most important features for prediction.
      - Higher importance = feature contributes more to predictions.
   g) Predicted vs Actual: Scatter plot of predicted win rate vs actual outcome.
      - Points near (0, low) = correct loss predictions.
      - Points near (1, high) = correct win predictions.
      - Points in middle = uncertain predictions.
   h) Metrics Comparison: Bar chart comparing all metrics across train/val/test.
      - Shows if model generalizes well (similar scores across sets).
   i) Classification Report Heatmap: Precision, recall, F1 for each class.
      - Precision: Of predicted wins, how many were actually wins?
      - Recall: Of actual wins, how many did we predict correctly?

2. FEATURE IMPORTANCE PLOT:
   - Top 30 most important features for win prediction.
   - Helps understand what game factors matter most.

3. WINNING RATE ANALYSIS PLOT (4 subplots):
   a) Distribution of Predicted Winning Rates: Overall probability distribution.
      - Shows model's confidence distribution across all test matches.
   b) Predicted Win Rate by Actual Outcome: Separated by wins/losses.
      - Good model: wins have high predicted rates, losses have low rates.
   c) Precision-Recall Curve: Shows precision vs recall at different thresholds.
      - Higher area = better balance between precision and recall.
   d) Accuracy by Win Rate Bins: How accurate is the model at different confidence levels?
      - High accuracy in extreme bins (0-0.2, 0.8-1.0) = model is well-calibrated.

INTERPRETATION GUIDE:
- Accuracy > 0.7: Good performance
- F1 Score > 0.7: Good balance of precision and recall
- ROC AUC > 0.8: Excellent discrimination ability
- If predicted win rate ≈ actual win rate: Model is well-calibrated
- If feature importance shows game stats (gold, kills, etc.) at top: Model learned meaningful patterns
- Large train/val gap: Model may be overfitting (memorizing training data)
"""
