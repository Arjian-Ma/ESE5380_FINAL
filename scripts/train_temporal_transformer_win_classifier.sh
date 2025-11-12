#!/bin/bash

# Script to train the Temporal Transformer win probability classifier.
# Usage: ./scripts/train_temporal_transformer_win_classifier.sh [options]

set -e

# Default configuration (override via env vars or CLI args)
FEATURE_LIST="${FEATURE_LIST:-specified}"
NUM_EPOCHS="${NUM_EPOCHS:-30}"
PATIENCE="${PATIENCE:-10}"
BATCH_SIZE="${BATCH_SIZE:-64}"
LEARNING_RATE="${LEARNING_RATE:-0.0001}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
DROPOUT="${DROPOUT:-0.1}"
D_MODEL="${D_MODEL:-256}"
NHEAD="${NHEAD:-8}"
NUM_LAYERS="${NUM_LAYERS:-4}"
DIM_FEEDFORWARD="${DIM_FEEDFORWARD:-512}"
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-40}"
MIN_SEQUENCE_LENGTH="${MIN_SEQUENCE_LENGTH:-5}"
SEQUENCE_STRIDE="${SEQUENCE_STRIDE:-2}"
MODEL_SAVE_DIR="${MODEL_SAVE_DIR:-models/win_transformer_classifier}"
CHECKPOINT_NAME="${CHECKPOINT_NAME:-temporal_transformer_win_classifier.pth}"
BEST_CHECKPOINT_NAME="${BEST_CHECKPOINT_NAME:-temporal_transformer_win_classifier_best.pth}"
CURVE_SAVE_PATH="${CURVE_SAVE_PATH:-results/Model_Transformer/win_classifier_training_curves.png}"

while [[ $# -gt 0 ]]; do
    case $1 in
        --feature_list)
            FEATURE_LIST="$2"; shift 2 ;;
        --num_epochs)
            NUM_EPOCHS="$2"; shift 2 ;;
        --patience)
            PATIENCE="$2"; shift 2 ;;
        --batch_size)
            BATCH_SIZE="$2"; shift 2 ;;
        --learning_rate)
            LEARNING_RATE="$2"; shift 2 ;;
        --weight_decay)
            WEIGHT_DECAY="$2"; shift 2 ;;
        --dropout)
            DROPOUT="$2"; shift 2 ;;
        --d_model)
            D_MODEL="$2"; shift 2 ;;
        --nhead)
            NHEAD="$2"; shift 2 ;;
        --num_layers)
            NUM_LAYERS="$2"; shift 2 ;;
        --dim_feedforward)
            DIM_FEEDFORWARD="$2"; shift 2 ;;
        --max_sequence_length)
            MAX_SEQUENCE_LENGTH="$2"; shift 2 ;;
        --min_sequence_length)
            MIN_SEQUENCE_LENGTH="$2"; shift 2 ;;
        --sequence_stride)
            SEQUENCE_STRIDE="$2"; shift 2 ;;
        --model_save_dir)
            MODEL_SAVE_DIR="$2"; shift 2 ;;
        --checkpoint_name)
            CHECKPOINT_NAME="$2"; shift 2 ;;
        --best_checkpoint_name)
            BEST_CHECKPOINT_NAME="$2"; shift 2 ;;
        --curve_save_path)
            CURVE_SAVE_PATH="$2"; shift 2 ;;
        --help|-h)
            cat <<EOF
Usage: $0 [options]

Options:
  --feature_list PATH           Feature list (CSV path, "specified", "None", or comma-separated)
  --num_epochs N                Number of training epochs (default: $NUM_EPOCHS)
  --patience N                  Early stopping patience (default: $PATIENCE)
  --batch_size N                Batch size (default: $BATCH_SIZE)
  --learning_rate FLOAT         Learning rate (default: $LEARNING_RATE)
  --weight_decay FLOAT          Weight decay (default: $WEIGHT_DECAY)
  --dropout FLOAT               Dropout rate (default: $DROPOUT)
  --d_model N                   Transformer hidden size (default: $D_MODEL)
  --nhead N                     Number of attention heads (default: $NHEAD)
  --num_layers N                Transformer encoder layers (default: $NUM_LAYERS)
  --dim_feedforward N           Feedforward dimension (default: $DIM_FEEDFORWARD)
  --max_sequence_length N       Maximum sequence length (default: $MAX_SEQUENCE_LENGTH)
  --min_sequence_length N       Minimum sequence length (default: $MIN_SEQUENCE_LENGTH)
  --sequence_stride N           Sequence stride (default: $SEQUENCE_STRIDE)
  --model_save_dir PATH         Directory to save checkpoints (default: $MODEL_SAVE_DIR)
  --checkpoint_name NAME        Final checkpoint filename (default: $CHECKPOINT_NAME)
  --best_checkpoint_name NAME   Best checkpoint filename (default: $BEST_CHECKPOINT_NAME)
  --curve_save_path PATH        Path to save training curves (default: $CURVE_SAVE_PATH)

Examples:
  $0 --num_epochs 50 --patience 10
  $0 --feature_list specified --max_sequence_length 60
  FEATURE_LIST=specified BATCH_SIZE=128 $0 --learning_rate 5e-5
EOF
            exit 0 ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1 ;;
    esac
done

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"
cd "$PROJECT_ROOT"

echo "=========================================="
echo "Temporal Transformer Win Classifier Training"
echo "=========================================="
echo "Feature List:           $FEATURE_LIST"
echo "Epochs:                 $NUM_EPOCHS"
echo "Patience:               $PATIENCE"
echo "Batch Size:             $BATCH_SIZE"
echo "Learning Rate:          $LEARNING_RATE"
echo "Weight Decay:           $WEIGHT_DECAY"
echo "Dropout:                $DROPOUT"
echo "d_model:                $D_MODEL"
echo "nhead:                  $NHEAD"
echo "num_layers:             $NUM_LAYERS"
echo "dim_feedforward:        $DIM_FEEDFORWARD"
echo "Max Sequence Length:    $MAX_SEQUENCE_LENGTH"
echo "Min Sequence Length:    $MIN_SEQUENCE_LENGTH"
echo "Sequence Stride:        $SEQUENCE_STRIDE"
echo "Model Save Dir:         $MODEL_SAVE_DIR"
echo "Checkpoint Name:        $CHECKPOINT_NAME"
echo "Best Checkpoint Name:   $BEST_CHECKPOINT_NAME"
echo "Curve Save Path:        $CURVE_SAVE_PATH"
echo "=========================================="
echo ""

CMD="python3 src/models/temporal_transformer_win_classifier.py"
CMD="$CMD --num_epochs $NUM_EPOCHS"
CMD="$CMD --patience $PATIENCE"
CMD="$CMD --batch_size $BATCH_SIZE"
CMD="$CMD --learning_rate $LEARNING_RATE"
CMD="$CMD --weight_decay $WEIGHT_DECAY"
CMD="$CMD --dropout $DROPOUT"
CMD="$CMD --d_model $D_MODEL"
CMD="$CMD --nhead $NHEAD"
CMD="$CMD --num_layers $NUM_LAYERS"
CMD="$CMD --dim_feedforward $DIM_FEEDFORWARD"
CMD="$CMD --max_sequence_length $MAX_SEQUENCE_LENGTH"
CMD="$CMD --min_sequence_length $MIN_SEQUENCE_LENGTH"
CMD="$CMD --sequence_stride $SEQUENCE_STRIDE"
CMD="$CMD --model_save_dir \"$MODEL_SAVE_DIR\""
CMD="$CMD --checkpoint_name \"$CHECKPOINT_NAME\""
CMD="$CMD --best_checkpoint_name \"$BEST_CHECKPOINT_NAME\""
CMD="$CMD --curve_save_path \"$CURVE_SAVE_PATH\""

if [ -n "$FEATURE_LIST" ]; then
    CMD="$CMD --feature_list \"$FEATURE_LIST\""
fi

eval $CMD
STATUS=$?

if [ $STATUS -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✅ Transformer win classifier training completed!"
    echo "=========================================="
else
    echo ""
    echo "=========================================="
    echo "❌ Training failed!"
    echo "=========================================="
    exit $STATUS
fi


