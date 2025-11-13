#!/usr/bin/env python3
"""
Analyze a trained win-probability classifier at fixed game times.

For each requested minute mark (e.g., 10/20/30/40):
  - Evaluate games that reach at least that timestamp
  - Select the slice whose final timestamp is the latest frame <= threshold
  - Report accuracy and confusion matrix
  - Plot precision-recall curve alongside the confusion matrix

Supports both LSTM and Temporal Transformer classifiers.
"""

from __future__ import annotations

import argparse
import math
import os
import pickle
from collections import defaultdict
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    auc,
)

import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataloader import load_data_splits  # noqa: E402
from models.lstm_win_classifier import (  # noqa: E402
    WinRateLSTM,
    WinRateSequenceDataset,
    collate_fn,
    get_specified_features,
)
from models.temporal_transformer_win_classifier import (  # noqa: E402
    TemporalTransformerClassifier,
)


def load_checkpoint(model_path: str):
    checkpoint = torch.load(model_path, map_location="cpu")
    if "feature_scaler" in checkpoint and checkpoint["feature_scaler"] is not None:
        checkpoint["feature_scaler"] = pickle.loads(checkpoint["feature_scaler"])
    else:
        checkpoint["feature_scaler"] = None
    return checkpoint


def _resolve_feature_list(
    raw_feature_cols,
    dataset_columns: List[str],
):
    if raw_feature_cols is None:
        return [col for col in dataset_columns if col not in {"match_id", "frame_idx", "timestamp", "Y_won"}]

    if isinstance(raw_feature_cols, str):
        if raw_feature_cols.lower() == "specified":
            raw_feature_cols = get_specified_features()
        elif raw_feature_cols.lower() == "none":
            return [col for col in dataset_columns if col not in {"match_id", "frame_idx", "timestamp", "Y_won"}]
        elif raw_feature_cols.endswith(".csv"):
            csv_features = get_specified_features(raw_feature_cols)
            raw_feature_cols = csv_features
        else:
            raw_feature_cols = [feat.strip() for feat in raw_feature_cols.split(",") if feat.strip()]

    available = set(dataset_columns)
    filtered = [feat for feat in raw_feature_cols if feat in available and feat not in {"Y_won"}]
    missing = [feat for feat in raw_feature_cols if feat not in available]
    if missing:
        print(f"⚠ Warning: {len(missing)} features missing from dataset; ignoring (showing up to 5): {missing[:5]}")
    if not filtered:
        raise ValueError("No valid features available after filtering; please check feature list and dataset columns.")
    return filtered


def build_test_dataset(
    feature_cols_raw,
    scaler,
    args_from_ckpt: Dict,
) -> WinRateSequenceDataset:
    project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    data_splits_dir = os.path.join(project_root, "data", "splits")
    _, _, test_data = load_data_splits(data_splits_dir)

    max_len = args_from_ckpt.get("max_sequence_length", 40)
    min_len = args_from_ckpt.get("min_sequence_length", 5)
    stride = args_from_ckpt.get("sequence_stride", 2)

    feature_cols = _resolve_feature_list(feature_cols_raw, test_data.columns.tolist())

    dataset = WinRateSequenceDataset(
        test_data,
        feature_cols=feature_cols,
        target_col="Y_won",
        max_sequence_length=max_len,
        min_sequence_length=min_len,
        sequence_stride=stride,
        scaler=scaler,
        fit_scaler=False,
    )
    return dataset


def select_indices_for_stage(
    dataset: WinRateSequenceDataset,
    threshold_ms: int,
) -> List[int]:
    per_match: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for idx, match_id in enumerate(dataset.match_ids):
        ts = dataset.end_timestamps[idx]
        per_match[match_id].append((ts, idx))

    selected = []
    for match_id, entries in per_match.items():
        entries.sort(key=lambda x: x[0])
        if entries[-1][0] < threshold_ms:
            continue  # game shorter than threshold
        # choose the slice closest to but not exceeding the threshold
        candidate = None
        for ts, idx in entries:
            if ts <= threshold_ms:
                candidate = (ts, idx)
            else:
                break
        if candidate is not None:
            selected.append(candidate[1])
    return selected


def run_inference(
    model: torch.nn.Module,
    dataset: WinRateSequenceDataset,
    indices: List[int],
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    if not indices:
        return np.array([]), np.array([])

    subset = torch.utils.data.Subset(dataset, indices)
    loader = torch.utils.data.DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    model.eval()
    probs_all = []
    labels_all = []

    with torch.no_grad():
        for batch in loader:
            sequences = batch["sequences"].to(device)
            lengths = batch["lengths"].to(device)
            labels = batch["labels"].to(device).squeeze()

            logits = model(sequences, lengths)
            probs = torch.sigmoid(logits)

            probs_all.append(probs.cpu().numpy())
            labels_all.append(labels.cpu().numpy())

    if probs_all:
        probs_concat = np.concatenate(probs_all)
        labels_concat = np.concatenate(labels_all)
    else:
        probs_concat = np.array([])
        labels_concat = np.array([])

    return probs_concat, labels_concat


def build_model(model_type: str, checkpoint: Dict, device: torch.device) -> torch.nn.Module:
    args = checkpoint.get("args", {})
    input_size = checkpoint.get("input_size")

    if model_type == "lstm":
        model = WinRateLSTM(
            input_size=input_size,
            hidden_size=args.get("hidden_size", 128),
            num_layers=args.get("num_layers", 2),
            dropout=args.get("dropout", 0.3),
            bidirectional=args.get("bidirectional", False),
        )
    elif model_type == "transformer":
        model = TemporalTransformerClassifier(
            input_size=input_size,
            d_model=args.get("d_model", 256),
            nhead=args.get("nhead", 8),
            num_layers=args.get("num_layers", 4),
            dim_feedforward=args.get("dim_feedforward", 512),
            dropout=args.get("dropout", 0.1),
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    return model


def plot_results(stage_metrics: List[Dict], output_path: str):
    if not stage_metrics:
        print("No stages to plot.")
        return

    rows = len(stage_metrics)
    fig, axes = plt.subplots(rows, 3, figsize=(18, 4 * rows))
    if rows == 1:
        axes = np.array([axes])

    for row_idx, metrics in enumerate(stage_metrics):
        cm_ax, pr_ax, acc_ax = axes[row_idx]

        cm = metrics["confusion_matrix"]
        im = cm_ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
        cm_ax.figure.colorbar(im, ax=cm_ax, fraction=0.046, pad=0.04)
        cm_ax.set_title(f"{metrics['label']} – Confusion Matrix")
        cm_ax.set_xticks([0, 1])
        cm_ax.set_yticks([0, 1])
        cm_ax.set_xticklabels(["Pred 0", "Pred 1"])
        cm_ax.set_yticklabels(["True 0", "True 1"])
        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                cm_ax.text(
                    j,
                    i,
                    int(cm[i, j]),
                    ha="center",
                    va="center",
                    color="white" if cm[i, j] > thresh else "black",
                )

        precision = metrics["precision"]
        recall = metrics["recall"]
        pr_auc = metrics["pr_auc"]
        pr_ax.plot(recall, precision, label=f"AUC={pr_auc:.3f}")
        pr_ax.set_xlabel("Recall")
        pr_ax.set_ylabel("Precision")
        pr_ax.set_title(f"{metrics['label']} – Precision-Recall Curve")
        pr_ax.set_xlim([0.0, 1.05])
        pr_ax.set_ylim([0.0, 1.05])
        pr_ax.grid(True)
        pr_ax.legend(loc="lower left")

        bin_centers = np.array(metrics["bin_centers"])
        bin_accuracy = np.array(metrics["bin_accuracy"])
        bin_actual = np.array(metrics["bin_actual"])
        bin_predicted = np.array(metrics["bin_predicted"])
        bin_counts = np.array(metrics["bin_counts"])
        bin_edges = np.array(metrics["bin_edges"])

        bin_width = 0.8 * (bin_edges[1] - bin_edges[0]) if len(bin_edges) > 1 else 0.15
        acc_ax.bar(bin_centers, np.nan_to_num(bin_accuracy, nan=0.0), width=bin_width, alpha=0.35, label="Bin Accuracy")
        acc_ax.plot(bin_centers, bin_actual, "-o", label="Actual Win Rate")
        acc_ax.plot(bin_centers, bin_predicted, "--x", label="Mean Predicted Prob")
        acc_ax.set_xlabel("Predicted Win Probability")
        acc_ax.set_ylabel("Rate")
        acc_ax.set_ylim([0.0, 1.05])
        acc_ax.set_title(
            f"{metrics['label']} – Accuracy by Probability Bin\nOverall acc: {metrics['accuracy']:.3f}"
        )
        acc_ax.grid(True, axis="y", alpha=0.3)
        for x, count in zip(bin_centers, bin_counts):
            if count > 0:
                acc_ax.text(x, 0.02, str(count), ha="center", va="bottom", fontsize=8, rotation=90)
        acc_ax.legend(loc="lower right")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✓ Saved stage analysis plots to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze win classifier accuracy at specific game times",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model_path", type=str, required=True, help="Path to classifier checkpoint")
    parser.add_argument(
        "--model_type",
        type=str,
        choices=["lstm", "transformer"],
        default=None,
        help="Classifier backbone type (auto-detected if omitted)",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default="10,20,30,40",
        help="Comma separated minute marks to evaluate (e.g., '10,20,30,40')",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=256,
        help="Batch size during evaluation",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Where to save the confusion matrix + PR curves figure "
             "(defaults to results/Classifier_Analysis/<model_name>/stage_metrics.png)",
    )

    args = parser.parse_args()

    stages_minutes = [int(s.strip()) for s in args.stages.split(",") if s.strip()]
    if not stages_minutes:
        raise ValueError("No valid stages provided.")

    checkpoint = load_checkpoint(args.model_path)
    state_dict_keys = checkpoint.get("model_state_dict", {}).keys()

    def detect_model_type(keys) -> str:
        if any(k.startswith("input_projection") or k.startswith("transformer_encoder") for k in keys):
            return "transformer"
        if any(k.startswith("lstm.") for k in keys):
            return "lstm"
        return "lstm"

    detected_type = detect_model_type(state_dict_keys)
    model_type = args.model_type or detected_type
    if args.model_type and args.model_type != detected_type:
        print(
            f"⚠ Requested model_type '{args.model_type}' does not match checkpoint architecture '{detected_type}'. "
            f"Using '{detected_type}' instead."
        )
        model_type = detected_type
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_type, checkpoint, device)

    dataset = build_test_dataset(checkpoint.get("feature_cols"), checkpoint.get("feature_scaler"), checkpoint.get("args", {}))

    model_basename = os.path.splitext(os.path.basename(args.model_path))[0]
    default_dir = os.path.join("results", "Classifier_Analysis", model_basename)
    os.makedirs(default_dir, exist_ok=True)
    output_path = args.output_path or os.path.join(default_dir, "stage_metrics.png")

    stage_metrics = []
    batch_size = args.batch_size

    for minutes in stages_minutes:
        threshold_ms = minutes * 60 * 1000
        indices = select_indices_for_stage(dataset, threshold_ms)

        if not indices:
            print(f"⚠ No qualifying sequences for {minutes} minutes (games too short). Skipping.")
            continue

        probs, labels = run_inference(model, dataset, indices, batch_size, device)
        if probs.size == 0:
            print(f"⚠ No predictions produced for {minutes} minutes. Skipping.")
            continue

        preds = (probs >= 0.5).astype(int)
        acc = accuracy_score(labels, preds)
        cm = confusion_matrix(labels, preds, labels=[0, 1])
        prec_scalar = precision_score(labels, preds, zero_division=0)
        recall_scalar = recall_score(labels, preds, zero_division=0)
        f1_scalar = f1_score(labels, preds, zero_division=0)

        try:
            precision, recall, _ = precision_recall_curve(labels, probs)
            pr_auc = auc(recall, precision)
        except ValueError:
            precision = np.array([0, 1])
            recall = np.array([0, 1])
            pr_auc = float("nan")

        bin_edges = np.linspace(0.0, 1.0, 6)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        bin_actual = []
        bin_predicted = []
        bin_accuracy = []
        bin_counts = []
        for idx_bin in range(len(bin_edges) - 1):
            lower = bin_edges[idx_bin]
            upper = bin_edges[idx_bin + 1]
            if idx_bin == len(bin_edges) - 2:
                mask = (probs >= lower) & (probs <= upper)
            else:
                mask = (probs >= lower) & (probs < upper)
            count = int(mask.sum())
            bin_counts.append(count)
            if count > 0:
                bin_actual.append(float(labels[mask].mean()))
                bin_predicted.append(float(probs[mask].mean()))
                bin_accuracy.append(float((preds[mask] == labels[mask]).mean()))
            else:
                bin_actual.append(float("nan"))
                bin_predicted.append(float("nan"))
                bin_accuracy.append(float("nan"))

        stage_metrics.append(
            {
                "label": f"{minutes} min (n={len(labels)})",
                "minutes": minutes,
                "samples": len(labels),
                "accuracy": acc,
                "precision_scalar": prec_scalar,
                "recall_scalar": recall_scalar,
                "f1_scalar": f1_scalar,
                "confusion_matrix": cm,
                "precision": precision,
                "recall": recall,
                "pr_auc": pr_auc,
                "bin_edges": bin_edges.tolist(),
                "bin_centers": bin_centers.tolist(),
                "bin_actual": bin_actual,
                "bin_predicted": bin_predicted,
                "bin_accuracy": bin_accuracy,
                "bin_counts": bin_counts,
            }
        )

        print(f"=== {minutes} minute mark ===")
        print(f"Samples: {len(labels)}")
        print(f"Accuracy: {acc:.4f}")
        print("Confusion matrix:")
        print(cm)
        print(f"PR AUC: {pr_auc:.4f}")
        print("")

    if stage_metrics:
        print("=" * 60)
        print("STAGE SUMMARY (classification metrics)")
        print("=" * 60)
        header = f"{'Stage':<10}{'Samples':>10}{'Accuracy':>12}{'Precision':>12}{'Recall':>12}{'F1':>10}"
        print(header)
        print("-" * len(header))
        for metrics in stage_metrics:
            stage_label = f"{metrics['minutes']}m"
            samples = metrics["samples"]
            print(
                f"{stage_label:<10}"
                f"{samples:>10}"
                f"{metrics['accuracy']:>12.4f}"
                f"{metrics['precision_scalar']:>12.4f}"
                f"{metrics['recall_scalar']:>12.4f}"
                f"{metrics['f1_scalar']:>10.4f}"
            )
        print("")

    plot_results(stage_metrics, output_path)


if __name__ == "__main__":
    main()


