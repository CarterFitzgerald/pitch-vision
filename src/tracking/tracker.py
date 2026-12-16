import supervision as sv
from trackers import ByteTrackTracker


class PlayerTracker:
    """Frame-to-frame player tracking. Broken tracks are rejoined later by identity.py."""

    def __init__(self, fps: float = 25.0):
        self._tracker = ByteTrackTracker(
            frame_rate=fps,
            track_activation_threshold=0.5,
            high_conf_det_threshold=0.5,
        )

    def update_players(self, detections: sv.Detections) -> sv.Detections:
        # Empty frames must still be passed on, so that lost tracks can expire.
        return self._tracker.update(detections)
