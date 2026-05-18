"""
Violation Analyzer — Log Rejected Candidates & Streak Resets

Records every violation candidate that was rejected by the temporal/spatial
filters so analysts can study false positives and tune thresholds.

Usage:
    # Integrated into ViolationDetector (see evaluate_violations.py)
    analyzer = ViolationAnalyzer(output_dir="benchmark")

    # Or standalone after a pipeline run
    uv run python -m src.evaluation.violation_analyzer --csv benchmark/rejected_violations.csv

Output files:
    rejected_violations.csv  — every rejected candidate with reason & bbox
    streak_resets.csv        — every streak reset with context
    rejected/                — optional frame crops for visual review
"""

import csv
import cv2
import time
import numpy as np
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
from loguru import logger

from src.utils.schemas import ViolationEvent


class ViolationAnalyzer:
    """
    Logs rejected violation candidates and streak resets for later analysis.

    Rejection reasons:
        low_confidence      — nh_confidence < violation_min_confidence
        not_on_motorcycle   — IoA with any motorcycle < association_iou_threshold
        already_violated    — track_id already in _violated_ids (dedup)
        no_tracker_id       — detection has no ByteTrack assignment
        missing_streak      — streak reset due to occlusion / classification flip
    """

    def __init__(
        self,
        output_dir: str = "benchmark",
        save_rejected_frames: bool = False,
        jpeg_quality: int = 70,
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.save_rejected_frames = save_rejected_frames
        self.jpeg_quality = jpeg_quality

        # --- In-memory buffers ---
        self.rejected: list[dict] = []
        self.streak_resets: list[dict] = []
        self.confirmed: list[dict] = []

        # --- Counters ---
        self._reason_counts: dict[str, int] = defaultdict(int)

        logger.info(
            f"ViolationAnalyzer: output_dir='{self.output_dir}', "
            f"save_frames={save_rejected_frames}"
        )

    # ── Public API ────────────────────────────────────────────────────

    def log_rejected(
        self,
        track_id: int,
        frame_number: int,
        confidence: float,
        bbox: tuple[float, float, float, float],
        reason: str,
        camera_id: str = "",
        class_id: int = -1,
        frame: np.ndarray | None = None,
    ):
        """
        Log a candidate violation that was rejected by a filter.

        Args:
            bbox: (x1, y1, x2, y2)
            reason: One of low_confidence, not_on_motorcycle, already_violated,
                    no_tracker_id
            frame: Optional full BGR frame — if provided and save_rejected_frames
                   is True, a cropped screenshot is written to rejected/<reason>/
        """
        ts = datetime.now(timezone.utc)
        entry = {
            "timestamp": ts.isoformat(),
            "frame_number": frame_number,
            "track_id": track_id,
            "reason": reason,
            "confidence": round(float(confidence), 4),
            "bbox_x1": int(bbox[0]),
            "bbox_y1": int(bbox[1]),
            "bbox_x2": int(bbox[2]),
            "bbox_y2": int(bbox[3]),
            "camera_id": camera_id,
            "class_id": class_id,
        }
        self.rejected.append(entry)
        self._reason_counts[reason] += 1

        if frame is not None and self.save_rejected_frames:
            self._save_rejected_frame(frame, entry, reason)

    def log_streak_reset(
        self,
        track_id: int,
        frame_number: int,
        last_streak: int,
        missing_frames: int,
        patience: int,
        camera_id: str = "",
    ):
        """
        Log when a no-helmet streak is reset because the track disappeared
        or the classification flipped.
        """
        ts = datetime.now(timezone.utc)
        entry = {
            "timestamp": ts.isoformat(),
            "frame_number": frame_number,
            "track_id": track_id,
            "last_streak": last_streak,
            "missing_frames": missing_frames,
            "patience_limit": patience,
            "would_have_confirmed": last_streak >= 2,  # heuristic flag
            "camera_id": camera_id,
        }
        self.streak_resets.append(entry)

    def log_confirmed(self, violation: ViolationEvent):
        """Log a confirmed ViolationEvent for reference."""
        self.confirmed.append({
            "timestamp": violation.timestamp.isoformat(),
            "frame_number": violation.frame_number,
            "track_id": violation.track_id,
            "confidence": round(violation.confidence, 4),
            "violation_type": violation.violation_type,
            "camera_id": violation.camera_id,
        })

    def flush(self):
        """Write all buffered data to CSV files."""
        if self.rejected:
            self._write_csv(
                self.output_dir / "rejected_violations.csv",
                self.rejected,
                [
                    "timestamp", "frame_number", "track_id", "reason",
                    "confidence", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
                    "camera_id", "class_id",
                ],
            )
            logger.info(
                f"ViolationAnalyzer: wrote {len(self.rejected)} rejected entries"
            )

        if self.streak_resets:
            self._write_csv(
                self.output_dir / "streak_resets.csv",
                self.streak_resets,
                [
                    "timestamp", "frame_number", "track_id", "last_streak",
                    "missing_frames", "patience_limit", "would_have_confirmed",
                    "camera_id",
                ],
            )
            logger.info(
                f"ViolationAnalyzer: wrote {len(self.streak_resets)} streak resets"
            )

        if self.confirmed:
            self._write_csv(
                self.output_dir / "confirmed_violations.csv",
                self.confirmed,
                [
                    "timestamp", "frame_number", "track_id",
                    "confidence", "violation_type", "camera_id",
                ],
            )

    @property
    def summary(self) -> dict:
        """Quick in-memory summary."""
        return {
            "total_rejected": len(self.rejected),
            "total_streak_resets": len(self.streak_resets),
            "total_confirmed": len(self.confirmed),
            "rejection_reasons": dict(self._reason_counts),
        }

    def close(self):
        """Flush and cleanup."""
        self.flush()
        logger.info(f"ViolationAnalyzer closed. Summary: {self.summary}")

    # ── Internals ───────────────────────────────────────────────────────

    def _save_rejected_frame(
        self,
        frame: np.ndarray,
        entry: dict,
        reason: str,
    ):
        """Crop and save a rejected candidate frame for visual review."""
        reason_dir = self.output_dir / "rejected" / reason
        reason_dir.mkdir(parents=True, exist_ok=True)

        h, w = frame.shape[:2]
        x1 = max(0, entry["bbox_x1"])
        y1 = max(0, entry["bbox_y1"])
        x2 = min(w, entry["bbox_x2"])
        y2 = min(h, entry["bbox_y2"])

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            crop = frame  # fallback to full frame

        ts_str = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")[:-3]
        fname = f"{reason}__f{entry['frame_number']}__t{entry['track_id']}__{ts_str}.jpg"
        fpath = reason_dir / fname

        encode_params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        cv2.imwrite(str(fpath), crop, encode_params)

    @staticmethod
    def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]):
        """Atomically write a list of dicts to CSV."""
        if not rows:
            return

        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)


# ── Standalone CLI ──────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Print a quick summary of rejected_violations.csv"
    )
    parser.add_argument(
        "--csv", type=str, default="benchmark/rejected_violations.csv",
        help="Path to rejected_violations.csv"
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        logger.error(f"File not found: {csv_path}")
        exit(1)

    counts: dict[str, int] = defaultdict(int)
    confidences: dict[str, list[float]] = defaultdict(list)
    total = 0

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            reason = row["reason"]
            counts[reason] += 1
            confidences[reason].append(float(row["confidence"]))
            total += 1

    print(f"\nRejected Violations Summary ({total} total)\n")
    print(f"{'Reason':<22} {'Count':>8} {'%':>6} {'Avg Conf':>10}")
    print("-" * 50)
    for reason, cnt in sorted(counts.items(), key=lambda x: -x[1]):
        pct = cnt / total * 100 if total else 0
        avg_conf = np.mean(confidences[reason]) if confidences[reason] else 0
        print(f"{reason:<22} {cnt:>8} {pct:>5.1f}% {avg_conf:>9.3f}")
    print()
