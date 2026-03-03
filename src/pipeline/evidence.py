"""
Evidence Capture Module

Saves a screenshot (JPEG) of the frame at the moment of violation
and returns the public URL stored in the data warehouse.

Filename format:  {event_id}__{camera_id}__{YYYYMMDD_HHMMSS_mmm}.jpg
Saved to:         settings.evidence_save_path/
Public URL:       settings.evidence_base_url/<filename>

The module writes only the bounding-box crop if `crop=True` (default False)
so investigators see the full scene context.
"""

import os
import cv2
import numpy as np
from datetime import datetime, timezone
from pathlib import Path
from loguru import logger

from config.settings import settings


class EvidenceCapture:
    """
    Handles saving violation evidence screenshots and building URLs.

    Usage:
        capture = EvidenceCapture()
        url = capture.save(frame, violation_event)
    """

    def __init__(
        self,
        save_path: str | None = None,
        base_url: str | None = None,
        jpeg_quality: int | None = None,
        enabled: bool | None = None,
    ):
        self.save_path = Path(save_path or settings.evidence_save_path)
        self.base_url = (base_url or settings.evidence_base_url).rstrip("/")
        self.jpeg_quality = jpeg_quality if jpeg_quality is not None else settings.evidence_jpeg_quality
        self.enabled = enabled if enabled is not None else settings.evidence_save_enabled

        if self.enabled:
            self.save_path.mkdir(parents=True, exist_ok=True)
            logger.info(
                f"EvidenceCapture: saving to '{self.save_path}', "
                f"URL prefix='{self.base_url}', quality={self.jpeg_quality}"
            )
        else:
            logger.info("EvidenceCapture: disabled (EVIDENCE_SAVE_ENABLED=false)")

    def save(
        self,
        frame: np.ndarray,
        event_id: str,
        camera_id: str,
        track_id: int,
        timestamp: datetime | None = None,
        crop_box: tuple[int, int, int, int] | None = None,
    ) -> str | None:
        """
        Persist a violation evidence frame to disk.

        Args:
            frame:      Full BGR frame at the moment of violation.
            event_id:   UUID of the ViolationEvent (used as filename prefix).
            camera_id:  Camera identifier string.
            track_id:   Track ID of the offending object.
            timestamp:  Violation timestamp; defaults to UTC now.
            crop_box:   Optional (x1, y1, x2, y2) to save a cropped region instead
                        of the full frame.  Coordinates are clamped to frame bounds.

        Returns:
            Public URL string like "http://host/evidence/<filename>.jpg",
            or None if saving is disabled or an error occurs.
        """
        if not self.enabled:
            return None

        try:
            ts = timestamp or datetime.now(timezone.utc)
            ts_str = ts.strftime("%Y%m%d_%H%M%S_") + f"{ts.microsecond // 1000:03d}"
            filename = f"{event_id}__{camera_id}__{ts_str}.jpg"
            filepath = self.save_path / filename

            # Optionally crop to the bounding box region
            if crop_box is not None:
                h, w = frame.shape[:2]
                x1 = max(0, int(crop_box[0]))
                y1 = max(0, int(crop_box[1]))
                x2 = min(w, int(crop_box[2]))
                y2 = min(h, int(crop_box[3]))
                img_to_save = frame[y1:y2, x1:x2]
                if img_to_save.size == 0:
                    img_to_save = frame  # fallback to full frame
            else:
                img_to_save = frame

            encode_params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
            success, encoded = cv2.imencode(".jpg", img_to_save, encode_params)
            if not success:
                logger.error(f"EvidenceCapture: failed to encode frame for event {event_id}")
                return None

            with open(filepath, "wb") as f:
                f.write(encoded.tobytes())

            url = f"{self.base_url}/{filename}"
            logger.debug(
                f"📸 Evidence saved | track={track_id} | camera={camera_id} | "
                f"file={filename}"
            )
            return url

        except Exception as exc:
            logger.error(f"EvidenceCapture: error saving evidence for event {event_id}: {exc}")
            return None
