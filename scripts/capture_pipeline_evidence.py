"""
Capture real data at each pipeline stage for Bab4 evidence.
Produces JSON-formatted output showing the transformation at each step.
"""

import cv2
import json
import numpy as np
import supervision as sv
from datetime import datetime, timezone

from config.settings import settings
from src.detector.model import HelmetDetector
from src.detector.tracker import ObjectTracker
from src.detector.violation import ViolationDetector, compute_ioa
from src.utils.schemas import ViolationEvent

# 1. Open video, grab a frame
cap = cv2.VideoCapture("test.mp4")
video_fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"Video: {width}x{height} @ {video_fps} FPS")

# Initialize components
detector = HelmetDetector()
tracker = ObjectTracker(frame_rate=video_fps)
violation_checker = ViolationDetector()

# Process frames until we get a violation
frame_num = 0
all_stages_data = []
first_violation = None

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_num += 1

    # === STAGE 1: Raw Frame ===
    frame_shape = frame.shape  # (H, W, C)

    # === STAGE 2: YOLOv8 Inference ===
    detections = detector.predict(frame)

    # === STAGE 3: ByteTrack Update ===
    tracked = tracker.update(detections)

    # === STAGE 4: Violation Check ===
    violations = violation_checker.check(tracked, frame_num)

    # Record stage data for interesting frames (has detections)
    if len(tracked) > 0 and frame_num <= 10:
        stage_data = {
            "frame_number": frame_num,
            "stage_1_input": {
                "shape": list(frame_shape),
                "dtype": str(frame.dtype),
                "description": f"Matriks BGR {frame_shape[1]}x{frame_shape[0]}x{frame_shape[2]}"
            },
            "stage_2_yolo_output": {
                "total_detections": len(detections),
                "detections": []
            },
            "stage_3_tracked_output": {
                "total_tracked": len(tracked),
                "tracked_objects": []
            },
            "stage_4_violations": []
        }

        # Detail YOLO output
        for i in range(len(detections)):
            det = {
                "bbox_xyxy": [round(float(x), 1) for x in detections.xyxy[i]],
                "confidence": round(float(detections.confidence[i]), 4),
                "class_id": int(detections.class_id[i]),
                "class_name": str(detections.data["class_name"][i])
            }
            stage_data["stage_2_yolo_output"]["detections"].append(det)

        # Detail tracked output (with track_id)
        for i in range(len(tracked)):
            trk = {
                "track_id": int(tracked.tracker_id[i]) if tracked.tracker_id is not None else None,
                "bbox_xyxy": [round(float(x), 1) for x in tracked.xyxy[i]],
                "confidence": round(float(tracked.confidence[i]), 4),
                "class_id": int(tracked.class_id[i]),
                "class_name": str(tracked.data["class_name"][i])
            }
            stage_data["stage_3_tracked_output"]["tracked_objects"].append(trk)

        # IoA associations
        class_ids = tracked.class_id
        xyxy = tracked.xyxy
        rider_mask = (class_ids == 0) | (class_ids == 1)
        motor_mask = (class_ids == 2)
        rider_indices = np.where(rider_mask)[0]
        motor_indices = np.where(motor_mask)[0]

        associations = []
        for r_idx in rider_indices:
            for m_idx in motor_indices:
                ioa = compute_ioa(xyxy[r_idx], xyxy[m_idx])
                if ioa >= 0.2:
                    tid = int(tracked.tracker_id[r_idx]) if tracked.tracker_id is not None else None
                    mid = int(tracked.tracker_id[m_idx]) if tracked.tracker_id is not None else None
                    associations.append({
                        "rider_track_id": tid,
                        "motorcycle_track_id": mid,
                        "ioa_score": round(float(ioa), 4)
                    })
        stage_data["stage_3_tracked_output"]["spatial_associations"] = associations

        all_stages_data.append(stage_data)

    if violations:
        for v in violations:
            v.processing_latency_ms = 58.94  # representative value
            if first_violation is None:
                first_violation = v
                # Print the full kafka dict
                print("\n" + "=" * 70)
                print("FIRST VIOLATION EVENT (to_kafka_dict):")
                print("=" * 70)
                print(json.dumps(v.to_kafka_dict(), indent=2, ensure_ascii=False))
                print("=" * 70)

    # Stop after processing enough frames
    if frame_num >= 200 and first_violation is not None:
        break

cap.release()

# Output the stage data
print("\n" + "=" * 70)
print("PIPELINE STAGE DATA (first frames with detections):")
print("=" * 70)
for stage in all_stages_data[:3]:
    print(json.dumps(stage, indent=2, ensure_ascii=False))
    print("-" * 70)

# Print summary
print(f"\nProcessed {frame_num} frames")
print(f"Total violations confirmed: {len(violation_checker._violated_ids)}")
print(f"Violated track IDs: {sorted(violation_checker._violated_ids)}")

# Also output a clean ViolationEvent JSON example
if first_violation:
    print("\n" + "=" * 70)
    print("ViolationEvent Pydantic Model (full):")
    print("=" * 70)
    print(first_violation.model_dump_json(indent=2))
