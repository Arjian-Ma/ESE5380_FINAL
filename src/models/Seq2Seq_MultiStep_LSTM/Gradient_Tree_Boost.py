"""
Gradient Boosting Tree model to predict winning rate at 15 minutes
Uses Total_Gold_Difference and Total_Xp_Difference from frames 0-15 as features
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import os
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_PATH = Path("Data/processed/featured_data.parquet")
RESULTS_DIR = Path("results/Model_GradientBoost_15Min")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Number of frames to use as features (0-14 = 15 frames)
# Target is frame 15, so we use frames 0-14 as features to avoid data leakage
NUM_FEATURE_FRAMES = 15  # frames 0 through 14
TARGET_FRAME = 15  # predict gold difference at frame 15

print("\n" + "="*60)
print("GRADIENT BOOSTING TREE - 15 MINUTE WINNING RATE PREDICTION")
print("="*60)

# Load data
print("\nLoading data...")
df = pd.read_parquet(DATA_PATH)
print(f"✓ Data loaded: {df.shape}")

# Sort by match_id and frame_idx to ensure proper ordering
df = df.sort_values(['match_id', 'frame_idx']).reset_index(drop=True)

# Extract features and targets
print("\nExtracting features from frames 0-14...")
print("Features: Total_Gold_Difference and Total_Xp_Difference from frames 0-14")
print("Target: Win/Loss label (binary classification)")
print("Note: If no win/loss column exists, will derive from final gold difference")

samples = []
targets = []
match_ids_list = []

# Check if Y_won column exists
if 'Y_won' in df.columns:
    print("✓ Found Y_won column in data - will use as win/loss label")
    use_y_won = True
else:
    print("⚠ Y_won column not found. Will derive from final gold difference per match.")
    use_y_won = False

for match_id in tqdm(df['match_id'].unique(), desc="Processing matches"):
    match_data = df[df['match_id'] == match_id].copy()
    match_data = match_data.sort_values('frame_idx').reset_index(drop=True)
    
    # Need frames 0-15 (0-14 for features, 15 for target)
    frames_0_to_15 = match_data[match_data['frame_idx'] <= TARGET_FRAME].copy()
    
    # Need at least TARGET_FRAME + 1 frames (0-15)
    if len(frames_0_to_15) < TARGET_FRAME + 1:
        continue
    
    # Extract gold and XP differences for frames 0-14 (features)
    gold_diffs = []
    xp_diffs = []
    
    for frame in range(NUM_FEATURE_FRAMES):
        frame_data = frames_0_to_15[frames_0_to_15['frame_idx'] == frame]
        
        if len(frame_data) > 0:
            gold_diff = frame_data['Total_Gold_Difference'].iloc[0]
            xp_diff = frame_data['Total_Xp_Difference'].iloc[0]
        else:
            # If frame is missing, use NaN (will be handled later)
            gold_diff = np.nan
            xp_diff = np.nan
        
        gold_diffs.append(gold_diff)
        xp_diffs.append(xp_diff)
    
    # Target: Win/Loss label using Y_won column
    if use_y_won:
        # Use Y_won column (should be same for all frames in a match)
        target_value = match_data['Y_won'].iloc[0]
        
        # Handle NaN values
        if pd.isna(target_value):
            continue
        
        # Convert to binary: 1 for win, 0 for loss
        # Y_won is typically boolean or 0/1, but handle different formats
        if isinstance(target_value, bool):
            target = int(target_value)
        elif isinstance(target_value, (int, float)):
            # Ensure it's 0 or 1
            target = int(target_value) if target_value in [0, 1] else (1 if target_value > 0 else 0)
        else:
            # Try string interpretation
            target_str = str(target_value).lower()
            target = 1 if 'win' in target_str or target_str == '1' or target_str == 'true' else 0
    else:
        # Fallback: use final gold difference to determine outcome
        # This is a reliable proxy: positive final gold difference = team 1 wins
        # Get the final frame of the match (last frame_idx)
        final_frame = match_data.iloc[-1]
        final_gold_diff = final_frame['Total_Gold_Difference']
        # Positive gold difference = team 1 wins (1), negative = team 1 loses (0)
        # Note: This assumes team 1 is the reference team (positive gold diff = team 1 ahead)
        target = 1 if final_gold_diff > 0 else 0
    
    # Create feature vector: [gold_0, gold_1, ..., gold_14, xp_0, xp_1, ..., xp_14]
    features = gold_diffs + xp_diffs
    
    samples.append(features)
    targets.append(target)
    match_ids_list.append(match_id)

print(f"\n✓ Extracted {len(samples)} samples")

# Convert to numpy arrays
X = np.array(samples)
y = np.array(targets)

# Handle NaN values (forward fill for missing frames)
print("\nHandling missing values...")
X_df = pd.DataFrame(X)
X_df = X_df.ffill(axis=1).fillna(0)  # Forward fill, then fill remaining with 0
X = X_df.values

# Remove samples with NaN targets (for classification, y should be 0 or 1, no NaN)
# But check if there are any invalid values
valid_mask = np.isfinite(y) & (y >= 0) & (y <= 1)
X = X[valid_mask]
y = y[valid_mask].astype(int)  # Ensure integer labels
match_ids_list = [mid for i, mid in enumerate(match_ids_list) if valid_mask[i]]

print(f"✓ Valid samples after cleaning: {len(X)}")

# Split data by match_id (70% train, 15% val, 15% test)
unique_matches = list(set(match_ids_list))
n_matches = len(unique_matches)
print(f"\nTotal unique matches: {n_matches}")

np.random.seed(42)
shuffled_matches = np.random.permutation(unique_matches)

n_train = int(n_matches * 0.7)
n_val = int(n_matches * 0.15)

train_matches = set(shuffled_matches[:n_train])
val_matches = set(shuffled_matches[n_train:n_train + n_val])
test_matches = set(shuffled_matches[n_train + n_val:])

# Create train/val/test splits
train_mask = np.array([mid in train_matches for mid in match_ids_list])
val_mask = np.array([mid in val_matches for mid in match_ids_list])
test_mask = np.array([mid in test_matches for mid in match_ids_list])

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]

print(f"\nData split:")
print(f"Train: {len(X_train)} samples ({len(train_matches)} matches)")
print(f"Val: {len(X_val)} samples ({len(val_matches)} matches)")
print(f"Test: {len(X_test)} samples ({len(test_matches)} matches)")

# Feature names for visualization
feature_names = (
    [f'Gold_Diff_Frame_{i}' for i in range(NUM_FEATURE_FRAMES)] +
    [f'XP_Diff_Frame_{i}' for i in range(NUM_FEATURE_FRAMES)]
)

print(f"\nFeature names: {len(feature_names)} features")
print(f"  - Gold differences: frames 0-{NUM_FEATURE_FRAMES-1}")
print(f"  - XP differences: frames 0-{NUM_FEATURE_FRAMES-1}")
print(f"  - Target: Win/Loss (binary classification)")

# Train Gradient Boosting model (Classifier for binary win/loss prediction)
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
    subsample=0.8,
    random_state=42,
    verbose=0,
    warm_start=True
)

# Track losses during training
train_losses = []
val_losses = []

print(f"Training with {n_estimators} estimators...")

# Train incrementally to track loss
for i in tqdm(range(1, n_estimators + 1), desc="Training", unit="estimator"):
    gb_model.set_params(n_estimators=i)
    gb_model.fit(X_train, y_train)
    
    # Calculate losses every 10 estimators for efficiency
    if i % 10 == 0 or i == n_estimators:
        train_pred = gb_model.predict(X_train)
        val_pred = gb_model.predict(X_val)
        
        # For classification, use accuracy as the metric
        train_acc = accuracy_score(y_train, train_pred)
        val_acc = accuracy_score(y_val, val_pred)
        
        train_losses.append((i, 1 - train_acc))  # Error rate
        val_losses.append((i, 1 - val_acc))  # Error rate

print("\n✓ Training complete!")

# Make predictions
y_train_pred = gb_model.predict(X_train)
y_val_pred = gb_model.predict(X_val)
y_test_pred = gb_model.predict(X_test)

# Calculate metrics for classification
def print_metrics(y_true, y_pred, y_proba, set_name):
    acc = accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_proba)
    except:
        auc = np.nan
    
    print(f"\n{'='*60}")
    print(f"{set_name} METRICS")
    print(f"{'='*60}")
    print(f"Accuracy: {acc:.4f}")
    print(f"AUC-ROC: {auc:.4f}")
    print(f"\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=['Loss', 'Win']))
    print(f"\nConfusion Matrix:")
    cm = confusion_matrix(y_true, y_pred)
    print(cm)
    
    return acc, auc

# Get prediction probabilities for AUC calculation
y_train_proba = gb_model.predict_proba(X_train)[:, 1]
y_val_proba = gb_model.predict_proba(X_val)[:, 1]
y_test_proba = gb_model.predict_proba(X_test)[:, 1]

# Calculate metrics
train_acc, train_auc = print_metrics(y_train, y_train_pred, y_train_proba, "TRAINING SET")
val_acc, val_auc = print_metrics(y_val, y_val_pred, y_val_proba, "VALIDATION SET")
test_acc, test_auc = print_metrics(y_test, y_test_pred, y_test_proba, "TEST SET")

# Feature importance analysis
feature_importance = pd.DataFrame({
    'feature': feature_names,
    'importance': gb_model.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\n{'='*60}")
print("TOP 15 MOST IMPORTANT FEATURES")
print(f"{'='*60}")
print(feature_importance.head(15).to_string(index=False))

# Create comprehensive visualization
fig = plt.figure(figsize=(18, 12))

# Plot 1: Training and Validation Loss over iterations
plt.subplot(2, 3, 1)
train_iters, train_loss_vals = zip(*train_losses)
val_iters, val_loss_vals = zip(*val_losses)
plt.plot(train_iters, train_loss_vals, 'b-', label='Training Error Rate', linewidth=2)
plt.plot(val_iters, val_loss_vals, 'r-', label='Validation Error Rate', linewidth=2)
plt.axhline(y=1-test_acc, color='g', linestyle='--', linewidth=2, label=f'Test Error Rate: {1-test_acc:.4f}')
plt.xlabel('Number of Estimators', fontsize=12)
plt.ylabel('Error Rate', fontsize=12)
plt.title('Gradient Boosting - Training and Validation Error Rate', fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)

# Add text annotation for final values
plt.text(0.02, 0.98, 
         f'Final Train Acc: {train_acc:.4f}\nFinal Val Acc: {val_acc:.4f}\nTest Acc: {test_acc:.4f}',
         transform=plt.gca().transAxes, fontsize=10, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Plot 2: ROC Curve
plt.subplot(2, 3, 2)
fpr_train, tpr_train, _ = roc_curve(y_train, y_train_proba)
fpr_test, tpr_test, _ = roc_curve(y_test, y_test_proba)
plt.plot(fpr_train, tpr_train, 'b-', label=f'Train (AUC={train_auc:.3f})', linewidth=2)
plt.plot(fpr_test, tpr_test, 'r-', label=f'Test (AUC={test_auc:.3f})', linewidth=2)
plt.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 3: Confusion Matrix for Test Set
plt.subplot(2, 3, 3)
cm = confusion_matrix(y_test, y_test_pred)
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Test Set: Confusion Matrix', fontsize=14, fontweight='bold')
plt.colorbar()
tick_marks = np.arange(2)
plt.xticks(tick_marks, ['Loss', 'Win'])
plt.yticks(tick_marks, ['Loss', 'Win'])
thresh = cm.max() / 2.
for i, j in np.ndindex(cm.shape):
    plt.text(j, i, format(cm[i, j], 'd'),
             horizontalalignment="center",
             color="white" if cm[i, j] > thresh else "black")
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)

# Plot 4: Prediction Probabilities Distribution
plt.subplot(2, 3, 4)
plt.hist(y_test_proba[y_test == 0], bins=20, alpha=0.5, label='Loss', color='red', edgecolor='black')
plt.hist(y_test_proba[y_test == 1], bins=20, alpha=0.5, label='Win', color='green', edgecolor='black')
plt.xlabel('Predicted Probability (Win)', fontsize=12)
plt.ylabel('Frequency', fontsize=12)
plt.title('Test Set: Prediction Probabilities Distribution', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 5: Accuracy by Class
plt.subplot(2, 3, 5)
cm = confusion_matrix(y_test, y_test_pred)
class_acc = cm.diagonal() / cm.sum(axis=1)
classes = ['Loss', 'Win']
plt.bar(classes, class_acc, color=['red', 'green'], alpha=0.7, edgecolor='black')
plt.ylabel('Accuracy', fontsize=12)
plt.title('Test Set: Accuracy by Class', fontsize=14, fontweight='bold')
plt.ylim([0, 1])
for i, acc in enumerate(class_acc):
    plt.text(i, acc + 0.02, f'{acc:.3f}', ha='center', fontsize=11, fontweight='bold')
plt.grid(True, alpha=0.3, axis='y')

# Plot 6: Top 15 Feature Importances
plt.subplot(2, 3, 6)
top_features = feature_importance.head(15)
plt.barh(range(len(top_features)), top_features['importance'], color='steelblue', edgecolor='k')
plt.yticks(range(len(top_features)), top_features['feature'], fontsize=9)
plt.xlabel('Importance', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.title('Top 15 Feature Importances', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig(RESULTS_DIR / 'gradient_boosting_15min_results.png', dpi=300, bbox_inches='tight')
print(f"\n✓ Visualization saved as '{RESULTS_DIR / 'gradient_boosting_15min_results.png'}'")

# Create detailed feature importance plot
plt.figure(figsize=(12, 10))
top_features = feature_importance.head(32)  # Show all features
plt.barh(range(len(top_features)), top_features['importance'], color='steelblue', edgecolor='k', linewidth=0.5)
plt.yticks(range(len(top_features)), top_features['feature'], fontsize=9)
plt.xlabel('Importance', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.title(f'All Feature Importances (Gold and XP Differences from Frames 0-{NUM_FEATURE_FRAMES-1})', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'gradient_boosting_15min_feature_importance.png', dpi=300, bbox_inches='tight')
print(f"✓ Feature importance plot saved as '{RESULTS_DIR / 'gradient_boosting_15min_feature_importance.png'}'")

# Save feature importance to CSV
feature_importance.to_csv(RESULTS_DIR / 'feature_importance_15min.csv', index=False)
print(f"✓ Feature importance saved as '{RESULTS_DIR / 'feature_importance_15min.csv'}'")

# Save model summary
summary = {
    'model': 'Gradient Boosting Classifier',
    'n_estimators': n_estimators,
    'learning_rate': 0.1,
    'max_depth': 5,
    'features': f'Total_Gold_Difference and Total_Xp_Difference from frames 0-{NUM_FEATURE_FRAMES-1}',
    'target': 'Win/Loss (Binary Classification)',
    'train_accuracy': float(train_acc),
    'train_auc': float(train_auc),
    'val_accuracy': float(val_acc),
    'val_auc': float(val_auc),
    'test_accuracy': float(test_acc),
    'test_auc': float(test_auc),
}

import json
with open(RESULTS_DIR / 'model_summary.json', 'w') as f:
    json.dump(summary, f, indent=2)

print(f"\n✓ Model summary saved as '{RESULTS_DIR / 'model_summary.json'}'")

print(f"\n{'='*60}")
print("TRAINING COMPLETE")
print(f"{'='*60}")
print(f"\nModel predicts win/loss at 15 minutes using:")
print(f"  - Total_Gold_Difference from frames 0-{NUM_FEATURE_FRAMES-1}")
print(f"  - Total_Xp_Difference from frames 0-{NUM_FEATURE_FRAMES-1}")
print(f"\nTarget: Win/Loss (Binary Classification)")
print(f"Test Accuracy: {test_acc:.4f}")
print(f"Test AUC-ROC: {test_auc:.4f}")

