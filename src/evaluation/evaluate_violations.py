"""
Violation-Level Evaluation — Precision / Recall / F1 for Helmet Violations

Compares the set of track_ids flagged as violations by the system
against a ground-truth list of track_ids that are KNOWN to have committed
a violation (annotated manually or via rules).

Unlike MOT evaluation (which measures tracking quality), this measures
DETECTION quality: did the system correctly flag riders without helmets?

Usage:
    # 1. Generate predictions on a test video
    uv run python -m src.pipeline.main \
        --source test.mp4 --export-mot mot_output --no-kafka

    # 2. Extract violated track IDs from the CSV log
    #    (requires running pipeline with ViolationAnalyzer enabled)

    # 3. Create ground-truth violations CSV manually or via annotator
    #    gt_violations.csv columns: track_id, start_frame, end_frame, violation_type

    # 4. Evaluate
    uv run python -m src.evaluation.evaluate_violations \
        --gt gt_violations.csv \
        --pred benchmark/confirmed_violations.csv \
        --output benchmark/violation_eval.json

Metrics produced:
    - Precision  = TP / (TP + FP)
    - Recall     = TP / (TP + FN)
    - F1-Score   = 2 * P * R / (P + R)
    - TP, FP, FN counts
    - Per-track analysis (which tracks were missed / falsely flagged)
"""

import csv
import json
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict
from loguru import logger


def load_gt_violations(path: Path) -> set[int]:
    """
    Load ground-truth violation track IDs from CSV.

    Expected columns: track_id, start_frame, end_frame, violation_type
    Only 'no_helmet' type rows are included.
    """
    track_ids: set[int] = set()
    if not path.exists():
        logger.warning(f"GT file not found: {path}")
        return track_ids

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            vtype = row.get("violation_type", "no_helmet").strip().lower()
            if vtype in ("no_helmet", "no helmet", "pelanggaran"):
                try:
                    track_ids.add(int(row["track_id"]))
                except (KeyError, ValueError):
                    continue
    return track_ids


def load_pred_violations(path: Path) -> set[int]:
    """
    Load predicted violation track IDs from ViolationAnalyzer output CSV.

    Expected columns: timestamp, frame_number, track_id, confidence, ...
    """
    track_ids: set[int] = set()
    if not path.exists():
        logger.warning(f"Pred file not found: {path}")
        return track_ids

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                track_ids.add(int(row["track_id"]))
            except (KeyError, ValueError):
                continue
    return track_ids


def evaluate_violations(
    gt_track_ids: set[int],
    pred_track_ids: set[int],
) -> dict:
    """
    Compute violation-level precision, recall, F1.

    Args:
        gt_track_ids:   Set of track IDs that truly committed a violation
        pred_track_ids: Set of track IDs the system flagged as violations

    Returns:
        Dict with precision, recall, f1, tp, fp, fn, plus per-track lists
    """
    tp_set = gt_track_ids & pred_track_ids
    fp_set = pred_track_ids - gt_track_ids
    fn_set = gt_track_ids - pred_track_ids

    tp = len(tp_set)
    fp = len(fp_set)
    fn = len(fn_set)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "tp_count": tp,
        "fp_count": fp,
        "fn_count": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "tp_track_ids": sorted(tp_set),
        "fp_track_ids": sorted(fp_set),
        "fn_track_ids": sorted(fn_set),
    }


def print_results(results: dict, title: str = "Violation Evaluation Results"):
    """Pretty-print evaluation table."""
    print()
    print("=" * 65)
    print(f"  {title}")
    print("=" * 65)

    print(f"\n  {'Metric':<20} {'Value':>15}")
    print("-" * 40)
    print(f"  {'Precision':<20} {results['precision']:>14.4f}")
    print(f"  {'Recall':<20} {results['recall']:>14.4f}")
    print(f"  {'F1-Score':<20} {results['f1_score']:>14.4f}")

    print("-" * 40)
    print(f"  {'True Positives':<20} {results['tp_count']:>15d}")
    print(f"  {'False Positives':<20} {results['fp_count']:>15d}")
    print(f"  {'False Negatives':<20} {results['fn_count']:>15d}")
    print("=" * 65)

    if results["fp_track_ids"]:
        print(f"\n  FP tracks (falsely flagged): {results['fp_track_ids']}")
    if results["fn_track_ids"]:
        print(f"  FN tracks (missed violations): {results['fn_track_ids']}")
    print()


def run_evaluation(
    gt_path: Path,
    pred_path: Path,
    output_json: Path | None = None,
) -> dict:
    """End-to-end violation evaluation."""
    logger.info(f"Loading GT violations from: {gt_path}")
    logger.info(f"Loading predicted violations from: {pred_path}")

    gt_ids = load_gt_violations(gt_path)
    pred_ids = load_pred_violations(pred_path)

    if not gt_ids:
        logger.error("Ground truth is empty! Create gt_violations.csv first.")
        return {}

    if not pred_ids:
        logger.warning("Predictions are empty — system detected zero violations.")

    logger.info(f"GT violation tracks: {len(gt_ids)}")
    logger.info(f"Pred violation tracks: {len(pred_ids)}")

    results = evaluate_violations(gt_ids, pred_ids)
    print_results(results)

    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        logger.info(f"Results saved to: {output_json}")

    return results


# ── Standalone CLI ──────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Violation-Level Evaluation — Precision / Recall / F1"
    )
    parser.add_argument(
        "--gt", type=str, required=True,
        help="Ground truth violations CSV (track_id, start_frame, end_frame, violation_type)"
    )
    parser.add_argument(
        "--pred", type=str, required=True,
        help="Predicted violations CSV (output from ViolationAnalyzer)"
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Optional JSON output path for results"
    )
    args = parser.parse_args()

    out_path = Path(args.output) if args.output else None
    run_evaluation(
        gt_path=Path(args.gt),
        pred_path=Path(args.pred),
        output_json=out_path,
    )
