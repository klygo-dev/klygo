"""Attach an external AABB tracker's output to a Managed frame.

The tracker accepts N x 6 xyxy/conf/class and BGR uint8. Each returned row
must be xyxy, track ID, confidence, class ID and index into the submitted
detections (-1 means unmatched). Keep one tracker per video source.
"""
import numpy as np


def attach_external_tracks(frame, tracker, selected=None):
    """Map tracker indices back to frame order. Commit IDs only after validation."""
    positions = np.arange(len(frame)) if selected is None else np.asarray(selected)
    if positions.ndim != 1 or (positions.size and positions.dtype.kind not in "iu"):
        raise ValueError("selected must contain integer indices")
    if np.any(positions < 0) or np.any(positions >= len(frame)):
        raise IndexError("selected index outside frame")
    if len(np.unique(positions)) != len(positions):
        raise ValueError("duplicate selection")
    positions = positions.astype(np.intp, copy=False)
    image = frame.image
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("tracker expects uint8 BGR")
    tracks = tracker.update(frame.boxes[positions], image.copy(order="C"))
    ids = [None] * len(frame)
    for row in tracks:
        if len(row) != 8:
            raise ValueError("expected eight columns")
        index, track_id = row[7], row[4]
        if not np.isfinite(index) or index != int(index):
            raise ValueError("invalid detection index")
        if index == -1:
            continue
        if not 0 <= index < len(positions):
            raise IndexError("detection index outside selection")
        original = positions[int(index)]
        if ids[original] is not None:
            raise ValueError("duplicate match")
        if not np.isfinite(track_id) or track_id != int(track_id):
            raise ValueError("invalid track ID")
        ids[original] = int(track_id)
    frame.track_ids = ids
    return frame
