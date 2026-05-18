"""
Analyze Rejections — CLI Report Generator for ViolationAnalyzer CSVs

Reads rejected_violations.csv and streak_resets.csv produced by the
ViolationAnalyzer, then generates:

  1. Console summary table (counts by reason, avg confidence, thresholds)
  2. Suggested threshold tuning (data-driven recommendations)
  3. JSON report with full statistics for Bab 4 / thesis documentation

Usage:
    uv run python scripts/analyze_rejections.py \
        --rejected benchmark/rejected_violations.csv \
        --streaks benchmark/streak_resets.csv \
        --output benchmark/rejection_analysis.json
"""

import csv
import json
import argparse
import numpy as np
from pathlib import Path
from collections import defaultdict
from loguru import logger


def analyze_rejected(path: Path) -> dict:
    """Parse rejected_violations.csv and return structured stats."""
    if not path.exists():
        return {"error": f"File not found: {path}"}

    reasons: dict[str, list[float]] = defaultdict(list)
    frames: dict[str, list[int]] = defaultdict(list)
    bboxes: dict[str, list[tuple]] = defaultdict(list)
    total = 0

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            reason = row["reason"]
            try:
                conf = float(row["confidence"])
                frame = int(row["frame_number"])
                reasons[reason].append(conf)
                frames[reason].append(frame)
                bboxes[reason].append((
                    int(row["bbox_x1"]), int(row["bbox_y1"]),
                    int(row["bbox_x2"]), int(row["bbox_y2"]),
                ))
                total += 1
            except (KeyError, ValueError):
                continue

    stats: dict[str, dict] = {}
    for reason, confs in reasons.items():
        if not confs:
            continue
        stats[reason] = {
            "count": len(confs),
            "pct_of_total": round(len(confs) / total * 100, 2) if total else 0,
            "confidence": {
                "mean": round(float(np.mean(confs)), 4),
                "median": round(float(np.median(confs)), 4),
                "min": round(float(np.min(confs)), 4),
                "max": round(float(np.max(confs)), 4),
                "p25": round(float(np.percentile(confs, 25)), 4),
                "p75": round(float(np.percentile(confs, 75)), 4),
            },
            "frames_span": {
                "first": min(frames[reason]),
                "last": max(frames[reason]),
            },
        }

    return {
        "total_rejected": total,
        "per_reason": stats,
        "file": str(path),
    }


def analyze_streak_resets(path: Path) -> dict:
    """Parse streak_resets.csv and return stats."""
    if not path.exists():
        return {"error": f"File not found: {path}"}

    last_streaks: list[int] = []
    missing_frames: list[int] = []
    would_have_confirmed = 0
    total = 0

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                streak = int(row["last_streak"])
                missing = int(row["missing_frames"])
                last_streaks.append(streak)
                missing_frames.append(missing)
                if row.get("would_have_confirmed", "False").lower() == "true":
                    would_have_confirmed += 1
                total += 1
            except (KeyError, ValueError):
                continue

    if not last_streaks:
        return {"error": "No valid streak reset entries"}

    return {
        "total_resets": total,
        "would_have_confirmed_near_miss": would_have_confirmed,
        "last_streak": {
            "mean": round(float(np.mean(last_streaks)), 2),
            "median": int(np.median(last_streaks)),
            "max": int(np.max(last_streaks)),
            "min": int(np.min(last_streaks)),
        },
        "missing_frames_before_reset": {
            "mean": round(float(np.mean(missing_frames)), 2),
            "median": int(np.median(missing_frames)),
            "max": int(np.max(missing_frames)),
            "min": int(np.min(missing_frames)),
        },
        "file": str(path),
    }


def generate_recommendations(rejected: dict, streaks: dict) -> list[dict]:
    """
    Data-driven recommendations based on rejection statistics.

    Returns list of dicts with keys: category, finding, recommendation, impact
    """
    recs: list[dict] = []
    per_reason = rejected.get("per_reason", {})

    # --- Low confidence analysis ---
    if "low_confidence" in per_reason:
        lc = per_reason["low_confidence"]
        conf_max = lc["confidence"]["max"]
        conf_p75 = lc["confidence"]["p75"]
        count = lc["count"]

        if conf_max >= 0.45 and conf_p75 >= 0.4:
            recs.append({
                "category": "violation_min_confidence",
                "finding": f"{count} candidates rejected due to low confidence. "
                           f"Max rejected confidence={conf_max:.3f}, P75={conf_p75:.3f}.",
                "recommendation": (
                    "Consider lowering violation_min_confidence if visual review shows "
                    "many near-misses (0.40-0.45 range) are actual riders without helmets."
                ),
                "impact": "High — could reduce FN (missed violations).",
            })
        else:
            recs.append({
                "category": "violation_min_confidence",
                "finding": f"{count} low-confidence rejects, but max={conf_max:.3f} "
                           f"is well below current threshold.",
                "recommendation": "Current threshold appears well-calibrated.",
                "impact": "Low",
            })

    # --- Not on motorcycle analysis ---
    if "not_on_motorcycle" in per_reason:
        nom = per_reason["not_on_motorcycle"]
        count = nom["count"]
        recs.append({
            "category": "association_iou_threshold",
            "finding": f"{count} candidates rejected because IoA < threshold.",
            "recommendation": (
                "Review rejected/frames. If many are actually riders on motorcycles "
                "but IoA was low (motorcycle box too small / far), consider lowering "
                f"association_iou_threshold or improving motorcycle detection."
            ),
            "impact": "Medium — affects rider-motorcycle spatial validation.",
        })

    # --- Already violated analysis ---
    if "already_violated" in per_reason:
        av = per_reason["already_violated"]
        count = av["count"]
        recs.append({
            "category": "deduplication",
            "finding": f"{count} duplicate rejections (track_id already flagged).",
            "recommendation": (
                "Normal behavior. If count is unexpectedly high, check whether "
                "ByteTrack is reassigning new track IDs to the same rider."
            ),
            "impact": "Low — informational only.",
        })

    # --- Streak reset analysis ---
    if "would_have_confirmed_near_miss" in streaks:
        near_miss = streaks["would_have_confirmed_near_miss"]
        if near_miss > 0:
            recs.append({
                "category": "violation_patience_frames",
                "finding": f"{near_miss} streak resets occurred when streak was ≥2 "
                           f"(near-miss confirmations).",
                "recommendation": (
                    "Increasing violation_patience_frames may allow these riders "
                    f"to reach confirmation threshold ({per_reason.get('low_confidence', {}).get('confidence', {}).get('threshold', 'N=3')}). "
                    "Trade-off: slightly more latency before violation trigger."
                ),
                "impact": "Medium — reduces FN at cost of slight detection delay.",
            })

    return recs


def print_report(rejected: dict, streaks: dict, recs: list[dict]):
    """Print formatted report to console."""
    print("\n" + "=" * 70)
    print("  REJECTION ANALYSIS REPORT")
    print("=" * 70)

    # --- Rejected violations ---
    print(f"\n  Rejected Candidates: {rejected.get('total_rejected', 0)}")
    print("-" * 50)
    per_reason = rejected.get("per_reason", {})
    if per_reason:
        print(f"  {'Reason':<22} {'Count':>8} {'%':>6} {'Mean Conf':>10}")
        print("  " + "-" * 48)
        for reason, stats in sorted(per_reason.items(), key=lambda x: -x[1]["count"]):
            c = stats["confidence"]
            print(
                f"  {reason:<22} {stats['count']:>8} "
                f"{stats['pct_of_total']:>5.1f}% {c['mean']:>9.4f}"
            )
            print(f"    conf range [{c['min']:.3f}, {c['max']:.3f}]  "
                  f"median={c['median']:.3f}  p75={c['p75']:.3f}")
    else:
        print("  No rejection data.")

    # --- Streak resets ---
    print(f"\n  Streak Resets: {streaks.get('total_resets', 0)}")
    print("-" * 50)
    if "last_streak" in streaks:
        ls = streaks["last_streak"]
        mf = streaks["missing_frames_before_reset"]
        print(f"    Last streak before reset: mean={ls['mean']}, max={ls['max']}, min={ls['min']}")
        print(f"    Missing frames tolerated: mean={mf['mean']}, max={mf['max']}")
        near = streaks.get("would_have_confirmed_near_miss", 0)
        print(f"    Near-misses (streak ≥2): {near}")
    else:
        print("  No streak reset data.")

    # --- Recommendations ---
    print("\n" + "=" * 70)
    print("  RECOMMENDATIONS")
    print("=" * 70)
    if recs:
        for i, r in enumerate(recs, 1):
            print(f"\n  [{i}] {r['category'].upper()}")
            print(f"      Finding:       {r['finding']}")
            print(f"      Action:        {r['recommendation']}")
            print(f"      Impact:        {r['impact']}")
    else:
        print("  No recommendations generated.")

    print("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze ViolationAnalyzer CSV outputs and suggest tuning"
    )
    parser.add_argument(
        "--rejected", type=str, default="benchmark/rejected_violations.csv",
        help="Path to rejected_violations.csv"
    )
    parser.add_argument(
        "--streaks", type=str, default="benchmark/streak_resets.csv",
        help="Path to streak_resets.csv"
    )
    parser.add_argument(
        "--output", type=str, default="benchmark/rejection_analysis.json",
        help="Output JSON report path"
    )
    args = parser.parse_args()

    rejected_path = Path(args.rejected)
    streaks_path = Path(args.streaks)
    output_path = Path(args.output)

    logger.info(f"Analyzing rejections from: {rejected_path}")
    logger.info(f"Analyzing streak resets from: {streaks_path}")

    rejected_stats = analyze_rejected(rejected_path)
    streak_stats = analyze_streak_resets(streaks_path)
    recommendations = generate_recommendations(rejected_stats, streak_stats)

    print_report(rejected_stats, streak_stats, recommendations)

    # Write JSON report
    report = {
        "rejected_analysis": rejected_stats,
        "streak_reset_analysis": streak_stats,
        "recommendations": recommendations,
        "generated_at": __import__("datetime").datetime.now().isoformat(),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Report saved to: {output_path}")


if __name__ == "__main__":
    main()
