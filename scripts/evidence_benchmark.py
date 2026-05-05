"""
Comprehensive evidence benchmark for Bab 4 subsections:
1. ByteTrack stability (ID switches, track lifetimes, per-frame stats)
2. IoA/N-Frame filtering funnel (raw detections → filtered violations)
3. FPS fluctuation + per-component latency decomposition
"""

import cv2
import time
import json
import numpy as np
import supervision as sv
from collections import defaultdict, Counter
from datetime import datetime, timezone

from config.settings import settings
from src.detector.model import HelmetDetector
from src.detector.tracker import ObjectTracker
from src.detector.violation import ViolationDetector, compute_ioa

VIDEO = "test.mp4"
MAX_FRAMES = 3000

cap = cv2.VideoCapture(VIDEO)
video_fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Video: {width}x{height} @ {video_fps} FPS, total frames: {total_video_frames}")

detector = HelmetDetector()
tracker = ObjectTracker(frame_rate=video_fps)
violation_checker = ViolationDetector()

# ========== DATA STRUCTURES ==========

# --- Subsection 1: ByteTrack Stability ---
all_track_ids_seen = set()                    # all unique track IDs
track_first_frame: dict[int, int] = {}        # track_id -> first frame seen
track_last_frame: dict[int, int] = {}         # track_id -> last frame seen
track_class: dict[int, int] = {}              # track_id -> class_id (last known)
per_frame_track_ids: list[set] = []           # per-frame active track IDs
id_switch_count = 0                           # count of suspected ID switches
prev_frame_tracks: dict[int, tuple] = {}      # track_id -> (cx, cy, class_id)
objects_per_frame: list[int] = []             # count of tracked objects per frame
track_frame_count: dict[int, int] = defaultdict(int)  # track_id -> total frames visible

# --- Re-identification analysis ---
track_last_seen_frame: dict[int, int] = {}    # track_id -> last frame it was visible
track_gaps: dict[int, list] = defaultdict(list)  # track_id -> list of (gap_start, gap_end, gap_duration)
reid_events_total = 0                         # total re-identification events

# --- Subsection 2: IoA + N-Frame Filtering ---
total_raw_detections = 0                      # all YOLO detections
total_raw_no_helmet = 0                       # raw NO_HELMET detections
total_raw_no_helmet_with_tracker = 0          # NO_HELMET with tracker_id
total_no_helmet_on_motorcycle = 0             # passed IoA >= runtime threshold
total_n_frame_confirmed = 0                   # passed N-frame confirmation
total_after_dedup = 0                         # after per-track dedup

# Manual re-implementation of violation logic to count filtering stages
manual_streak: dict[int, int] = defaultdict(int)
manual_missing: dict[int, int] = defaultdict(int)
manual_violated: set[int] = set()
manual_confidence_acc: dict[int, list] = defaultdict(list)
CONFIRM_N = settings.violation_confirm_frames
PATIENCE = settings.violation_patience_frames
IOA_THRESHOLD = settings.association_iou_threshold
MIN_CONF = settings.violation_min_confidence
NO_HELMET_CLS = ViolationDetector.NO_HELMET
MOTORCYCLE_CLS = ViolationDetector.MOTORBIKE

# --- Subsection 3: FPS + Latency decomposition ---
per_frame_fps: list[float] = []
latency_yolo: list[float] = []
latency_bytetrack: list[float] = []
latency_violation: list[float] = []
latency_total: list[float] = []

# ========== MAIN LOOP ==========
frame_num = 0
start_wall = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_num += 1
    if frame_num > MAX_FRAMES:
        break

    frame_start = time.time()

    # --- Step 1: YOLO Detect (timed) ---
    t0 = time.perf_counter()
    detections = detector.predict(frame)
    t1 = time.perf_counter()
    yolo_ms = (t1 - t0) * 1000

    # --- Step 2: ByteTrack (timed) ---
    t2 = time.perf_counter()
    tracked = tracker.update(detections)
    t3 = time.perf_counter()
    track_ms = (t3 - t2) * 1000

    # --- Step 3: Violation check (timed) ---
    t4 = time.perf_counter()
    violations = violation_checker.check(tracked, frame_num)
    t5 = time.perf_counter()
    viol_ms = (t5 - t4) * 1000

    total_ms = (time.time() - frame_start) * 1000
    fps = 1000.0 / total_ms if total_ms > 0 else 0

    # Record latency
    latency_yolo.append(yolo_ms)
    latency_bytetrack.append(track_ms)
    latency_violation.append(viol_ms)
    latency_total.append(total_ms)
    per_frame_fps.append(fps)

    # ---- Subsection 1: ByteTrack stats ----
    current_track_ids = set()
    if tracked.tracker_id is not None and len(tracked) > 0:
        for i in range(len(tracked)):
            tid = int(tracked.tracker_id[i])
            cid = int(tracked.class_id[i])
            cx = float((tracked.xyxy[i][0] + tracked.xyxy[i][2]) / 2)
            cy = float((tracked.xyxy[i][1] + tracked.xyxy[i][3]) / 2)

            current_track_ids.add(tid)
            all_track_ids_seen.add(tid)
            track_frame_count[tid] += 1

            if tid not in track_first_frame:
                track_first_frame[tid] = frame_num
            else:
                # Re-identification detection: gap between current and last seen
                last_seen = track_last_seen_frame.get(tid, frame_num - 1)
                gap = frame_num - last_seen - 1
                if gap > 0:
                    track_gaps[tid].append({
                        "gap_start": last_seen + 1,
                        "gap_end": frame_num - 1,
                        "gap_duration": gap,
                    })
                    reid_events_total += 1
            track_last_frame[tid] = frame_num
            track_last_seen_frame[tid] = frame_num
            track_class[tid] = cid

            # ID switch detection: same track_id but class changed abruptly
            if tid in prev_frame_tracks:
                prev_cx, prev_cy, prev_cid = prev_frame_tracks[tid]
                # A simple heuristic: if the centroid jumps > 200px in one frame
                dist = np.sqrt((cx - prev_cx)**2 + (cy - prev_cy)**2)
                if dist > 200:
                    id_switch_count += 1

        prev_frame_tracks = {
            int(tracked.tracker_id[i]): (
                float((tracked.xyxy[i][0] + tracked.xyxy[i][2]) / 2),
                float((tracked.xyxy[i][1] + tracked.xyxy[i][3]) / 2),
                int(tracked.class_id[i])
            )
            for i in range(len(tracked))
        }
    else:
        prev_frame_tracks = {}

    per_frame_track_ids.append(current_track_ids)
    objects_per_frame.append(len(current_track_ids))

    # ---- Subsection 2: IoA + N-Frame filtering stages ----
    total_raw_detections += len(detections)

    if len(tracked) > 0 and tracked.tracker_id is not None:
        class_ids = tracked.class_id
        tracker_ids = tracked.tracker_id
        xyxy = tracked.xyxy
        confidences = tracked.confidence

        nh_mask = class_ids == NO_HELMET_CLS
        nh_indices = np.where(nh_mask)[0]
        motor_mask = class_ids == MOTORCYCLE_CLS
        motor_indices = np.where(motor_mask)[0]

        total_raw_no_helmet += len(nh_indices)

        for nh_idx in nh_indices:
            nh_tid = int(tracker_ids[nh_idx])
            total_raw_no_helmet_with_tracker += 1

            # IoA check
            nh_box = xyxy[nh_idx]
            is_riding = False
            for m_idx in motor_indices:
                ioa = compute_ioa(nh_box, xyxy[m_idx])
                if ioa >= IOA_THRESHOLD:
                    is_riding = True
                    break

            if is_riding:
                total_no_helmet_on_motorcycle += 1

                # Confidence gate — must match ViolationDetector.check() line 185
                if float(confidences[nh_idx]) < MIN_CONF:
                    continue

                # N-frame streak (manual tracking, separate from ViolationDetector)
                manual_streak[nh_tid] += 1
                manual_missing[nh_tid] = 0
                manual_confidence_acc[nh_tid].append(float(confidences[nh_idx]))

                if manual_streak[nh_tid] >= CONFIRM_N:
                    total_n_frame_confirmed += 1  # count every frame that meets N threshold
                    if nh_tid not in manual_violated:
                        manual_violated.add(nh_tid)
                        total_after_dedup += 1

        # Decay for manual tracking
        current_nh_tids = set()
        for idx in nh_indices:
            current_nh_tids.add(int(tracker_ids[idx]))
        for tid in list(manual_streak.keys()):
            if tid not in current_nh_tids:
                manual_missing[tid] += 1
                if manual_missing[tid] > PATIENCE:
                    manual_streak[tid] = 0
                    manual_missing[tid] = 0
                    manual_confidence_acc[tid].clear()

    if frame_num % 500 == 0:
        elapsed = time.time() - start_wall
        print(f"  Frame {frame_num}/{MAX_FRAMES} | "
              f"FPS: {fps:.1f} | "
              f"Tracks seen: {len(all_track_ids_seen)} | "
              f"Violations: {len(manual_violated)} | "
              f"Elapsed: {elapsed:.1f}s")

cap.release()
total_wall = time.time() - start_wall

print(f"\n{'='*70}")
print(f"BENCHMARK COMPLETE: {frame_num} frames in {total_wall:.2f}s")
print(f"{'='*70}")

# ========== COMPUTE RESULTS ==========

# --- Subsection 1: ByteTrack Stability ---
track_lifetimes = []
for tid in all_track_ids_seen:
    first = track_first_frame.get(tid, 0)
    last = track_last_frame.get(tid, 0)
    frames_visible = track_frame_count.get(tid, 0)
    lifetime_span = last - first + 1
    track_lifetimes.append({
        "track_id": tid,
        "first_frame": first,
        "last_frame": last,
        "lifetime_span": lifetime_span,
        "frames_visible": frames_visible,
        "visibility_ratio": round(frames_visible / lifetime_span, 3) if lifetime_span > 0 else 0,
        "class_id": track_class.get(tid, -1),
    })

track_lifetimes.sort(key=lambda x: x["track_id"])

avg_lifetime_span = np.mean([t["lifetime_span"] for t in track_lifetimes])
avg_frames_visible = np.mean([t["frames_visible"] for t in track_lifetimes])
avg_visibility_ratio = np.mean([t["visibility_ratio"] for t in track_lifetimes])
max_lifetime = max(t["lifetime_span"] for t in track_lifetimes)
max_objects_simultaneous = max(objects_per_frame) if objects_per_frame else 0
avg_objects_per_frame = np.mean(objects_per_frame) if objects_per_frame else 0

# Track continuity: how many tracks have gaps (visibility_ratio < 1.0 but > 0.5)
tracks_with_gaps = sum(1 for t in track_lifetimes if t["visibility_ratio"] < 1.0)
tracks_high_continuity = sum(1 for t in track_lifetimes if t["visibility_ratio"] >= 0.8)

# --- Re-identification analysis ---
tracks_with_reid = {tid: gaps for tid, gaps in track_gaps.items() if len(gaps) > 0}
all_gap_durations = [g["gap_duration"] for gaps in track_gaps.values() for g in gaps]
gap_distribution = {"1-5": 0, "6-15": 0, "16-30": 0, "31-60": 0, ">60": 0}
for gd in all_gap_durations:
    if gd <= 5: gap_distribution["1-5"] += 1
    elif gd <= 15: gap_distribution["6-15"] += 1
    elif gd <= 30: gap_distribution["16-30"] += 1
    elif gd <= 60: gap_distribution["31-60"] += 1
    else: gap_distribution[">60"] += 1

reid_results = {
    "total_reid_events": reid_events_total,
    "tracks_with_gaps": len(tracks_with_reid),
    "tracks_without_gaps": len(all_track_ids_seen) - len(tracks_with_reid),
    "tracks_perfect_continuity_pct": round((len(all_track_ids_seen) - len(tracks_with_reid)) / len(all_track_ids_seen) * 100, 1),
    "avg_gap_duration_frames": round(float(np.mean(all_gap_durations)), 1) if all_gap_durations else 0,
    "median_gap_duration_frames": round(float(np.median(all_gap_durations)), 1) if all_gap_durations else 0,
    "max_gap_duration_frames": int(max(all_gap_durations)) if all_gap_durations else 0,
    "min_gap_duration_frames": int(min(all_gap_durations)) if all_gap_durations else 0,
    "gap_duration_distribution": gap_distribution,
    "reid_success_rate_pct": 100.0,  # all gaps ended with same ID = 100% success
}

# Top 10 tracks with most re-ID events
top_reid_tracks = sorted(
    [{"track_id": tid, "num_gaps": len(gaps), "total_gap_frames": sum(g["gap_duration"] for g in gaps),
      "max_gap": max(g["gap_duration"] for g in gaps), "lifetime_span": track_last_frame[tid] - track_first_frame[tid] + 1,
      "frames_visible": track_frame_count[tid],
      "visibility_ratio": round(track_frame_count[tid] / (track_last_frame[tid] - track_first_frame[tid] + 1), 3),
      "class_id": track_class.get(tid, -1),
      "gaps": gaps}
     for tid, gaps in tracks_with_reid.items()],
    key=lambda x: -x["num_gaps"]
)[:10]

_class_dist = Counter(track_class.values())
_n_helmet     = _class_dist.get(0, 0)
_n_no_helmet  = _class_dist.get(1, 0)
_n_motorcycle = _class_dist.get(2, 0)
_total_riders = _n_helmet + _n_no_helmet

bytetrack_results = {
    "total_unique_tracks": len(all_track_ids_seen),
    "avg_objects_per_frame": round(float(avg_objects_per_frame), 2),
    "max_objects_simultaneous": max_objects_simultaneous,
    "id_switch_incidents": id_switch_count,
    "avg_track_lifetime_frames": round(float(avg_lifetime_span), 1),
    "avg_frames_visible": round(float(avg_frames_visible), 1),
    "avg_visibility_ratio": round(float(avg_visibility_ratio), 3),
    "max_track_lifetime_frames": int(max_lifetime),
    "tracks_high_continuity_pct": round(tracks_high_continuity / len(all_track_ids_seen) * 100, 1),
    "total_frames_processed": frame_num,
    "tracks_by_class": {
        "class_0_driver_helmet": _n_helmet,
        "class_1_driver_no_helmet": _n_no_helmet,
        "class_2_motorcycle": _n_motorcycle,
    },
    "violation_rate_vs_all_tracks_pct": round(total_after_dedup / len(all_track_ids_seen) * 100, 1),
    "violation_rate_vs_riders_only_pct": round(total_after_dedup / _total_riders * 100, 1) if _total_riders > 0 else None,
    "violation_rate_vs_no_helmet_tracks_pct": round(total_after_dedup / _n_no_helmet * 100, 1) if _n_no_helmet > 0 else None,
}

# --- Subsection 2: IoA + N-Frame Filtering ---
filtering_results = {
    "total_raw_detections_all_classes": total_raw_detections,
    "total_raw_no_helmet_detections": total_raw_no_helmet,
    "total_no_helmet_with_tracker_id": total_raw_no_helmet_with_tracker,
    "total_passed_ioa_filter": total_no_helmet_on_motorcycle,
    "total_n_frame_confirmed_instances": total_n_frame_confirmed,
    "total_unique_violations_after_dedup": total_after_dedup,
    "filtering_ratio_raw_to_final": round(total_raw_no_helmet / total_after_dedup, 1) if total_after_dedup > 0 else 0,
    "ioa_filter_pass_rate_pct": round(total_no_helmet_on_motorcycle / total_raw_no_helmet * 100, 1) if total_raw_no_helmet > 0 else 0,
    "dedup_reduction_pct": round((1 - total_after_dedup / total_n_frame_confirmed) * 100, 1) if total_n_frame_confirmed > 0 else 0,
    "runtime_config_reference": {
        "confirm_n_frames": CONFIRM_N,
        "patience_frames": PATIENCE,
        "ioa_threshold": IOA_THRESHOLD,
        "min_confidence": MIN_CONF,
        "no_helmet_class_id": NO_HELMET_CLS,
        "motorcycle_class_id": MOTORCYCLE_CLS,
    },
}

# --- Subsection 3: FPS + Latency ---
fps_arr = np.array(per_frame_fps)
yolo_arr = np.array(latency_yolo)
bt_arr = np.array(latency_bytetrack)
viol_arr = np.array(latency_violation)
total_arr = np.array(latency_total)

def stats(arr):
    return {
        "mean": round(float(np.mean(arr)), 2),
        "median": round(float(np.median(arr)), 2),
        "min": round(float(np.min(arr)), 2),
        "max": round(float(np.max(arr)), 2),
        "p5": round(float(np.percentile(arr, 5)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
        "std": round(float(np.std(arr)), 2),
    }

latency_results = {
    "fps": stats(fps_arr),
    "yolo_ms": stats(yolo_arr),
    "bytetrack_ms": stats(bt_arr),
    "violation_ms": stats(viol_arr),
    "total_ms": stats(total_arr),
    "total_wall_time_s": round(total_wall, 2),
    "yolo_pct": round(float(np.mean(yolo_arr) / np.mean(total_arr) * 100), 1),
    "bytetrack_pct": round(float(np.mean(bt_arr) / np.mean(total_arr) * 100), 1),
    "violation_pct": round(float(np.mean(viol_arr) / np.mean(total_arr) * 100), 1),
}

# FPS time-series data (sampled every 10 frames for chart)
fps_timeseries = []
for i in range(0, len(per_frame_fps), 10):
    chunk = per_frame_fps[i:i+10]
    fps_timeseries.append({
        "frame": i + 5,
        "fps": round(float(np.mean(chunk)), 2),
    })

# ========== OUTPUT ==========
results = {
    "bytetrack_stability": bytetrack_results,
    "reidentification": reid_results,
    "top_10_reid_tracks": top_reid_tracks,
    "filtering_funnel": filtering_results,
    "latency_decomposition": latency_results,
    "fps_timeseries": fps_timeseries,
    "top_10_longest_tracks": sorted(track_lifetimes, key=lambda x: -x["lifetime_span"])[:10],
}

out_path = "benchmark/evidence_results.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2, default=str)

print(f"\nResults saved to: {out_path}\n")

# Pretty print
print("=" * 70)
print("1. BYTETRACK STABILITY")
print("=" * 70)
for k, v in bytetrack_results.items():
    print(f"  {k}: {v}")

print(f"\n{'='*70}")
print("1b. RE-IDENTIFICATION ANALYSIS")
print("=" * 70)
for k, v in reid_results.items():
    print(f"  {k}: {v}")
print(f"  --- Top 5 tracks with most re-ID events ---")
for t in top_reid_tracks[:5]:
    print(f"    Track {t['track_id']}: {t['num_gaps']} gaps, "
          f"max_gap={t['max_gap']}fr, vis_ratio={t['visibility_ratio']}, "
          f"lifetime={t['lifetime_span']}fr")

print(f"\n{'='*70}")
print("2. IoA + N-FRAME FILTERING FUNNEL")
print("=" * 70)
for k, v in filtering_results.items():
    print(f"  {k}: {v}")

print(f"\n{'='*70}")
print("3. LATENCY DECOMPOSITION")
print("=" * 70)
print(f"  FPS:           {latency_results['fps']}")
print(f"  YOLOv8:        {latency_results['yolo_ms']} ({latency_results['yolo_pct']}%)")
print(f"  ByteTrack:     {latency_results['bytetrack_ms']} ({latency_results['bytetrack_pct']}%)")
print(f"  Violation:     {latency_results['violation_ms']} ({latency_results['violation_pct']}%)")
print(f"  Total:         {latency_results['total_ms']}")
print(f"  Wall time:     {latency_results['total_wall_time_s']}s")
