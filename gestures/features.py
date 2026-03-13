# gestures/features.py
# ─────────────────────────────────────────────────────────────
#  Feature extraction from MediaPipe landmarks
#  Produces a FeatureVector every frame consumed by classifier
# ─────────────────────────────────────────────────────────────

from dataclasses import dataclass, field
from typing import Tuple
import time

from utils.geometry import (
    finger_extended, thumb_extended, all_fingers_extended,
    all_fingers_curled, pinch_distance, palm_center,
    velocity, velocity_magnitude
)


@dataclass
class FeatureVector:
    """
    All gesture-relevant features extracted from one frame.
    Passed from feature extractor → classifier.
    """
    # Finger states
    thumb_up:   bool = False
    index_up:   bool = False
    middle_up:  bool = False
    ring_up:    bool = False
    pinky_up:   bool = False

    # Derived counts
    fingers_extended: int = 0   # 0–5

    # Thumb vertical position (for Thumbs Up/Down)
    thumb_y: float = 0.5

    # Pinch
    pinch_dist: float = 1.0     # normalized 0–1 (smaller = tighter pinch)
    is_pinching: bool = False

    # Palm position (normalized 0–1)
    palm_x: float = 0.5
    palm_y: float = 0.5
    palm_z: float = 0.0         # depth (negative = closer to camera)

    # Index fingertip position (for cursor)
    index_x: float = 0.5
    index_y: float = 0.5

    # Motion
    velocity_x: float = 0.0
    velocity_y: float = 0.0
    speed: float = 0.0          # scalar magnitude

    # Wrist position (for flick detection)
    wrist_x: float = 0.5
    wrist_y: float = 0.5

    # Timestamp
    timestamp: float = field(default_factory=time.time)


class FeatureExtractor:
    """
    Extracts FeatureVector from MediaPipe hand landmarks each frame.
    Maintains last-frame state for velocity calculation.
    """

    def __init__(self, config: dict):
        pinch_cfg = config.get("gesture", {})
        self._pinch_threshold = pinch_cfg.get("pinch_threshold", 0.06)

        self._last_palm: Tuple[float, float] = (0.5, 0.5)
        self._last_wrist: Tuple[float, float] = (0.5, 0.5)
        self._last_time: float = time.time()

    def extract(self, landmarks) -> FeatureVector:
        """
        Extract features from MediaPipe NormalizedLandmarkList.

        Args:
            landmarks: result.multi_hand_landmarks[0]

        Returns:
            FeatureVector for this frame
        """
        now = time.time()
        dt  = now - self._last_time
        self._last_time = now

        # ── Finger states ─────────────────────────────────────
        t_up = thumb_extended(landmarks)
        i_up = finger_extended(landmarks, 8,  6)
        m_up = finger_extended(landmarks, 12, 10)
        r_up = finger_extended(landmarks, 16, 14)
        p_up = finger_extended(landmarks, 20, 18)

        extended_count = sum([t_up, i_up, m_up, r_up, p_up])

        # ── Pinch ─────────────────────────────────────────────
        pd = pinch_distance(landmarks)
        pinching = pd < self._pinch_threshold

        # ── Palm center ───────────────────────────────────────
        px, py, pz = palm_center(landmarks)

        # ── Thumb Tip Y ───────────────────────────────────────
        ty = landmarks.landmark[4].y

        # ── Index tip ─────────────────────────────────────────
        ix = landmarks.landmark[8].x
        iy = landmarks.landmark[8].y

        # ── Wrist ─────────────────────────────────────────────
        wx = landmarks.landmark[0].x
        wy = landmarks.landmark[0].y

        # ── Velocity (palm-based) ─────────────────────────────
        vx, vy = velocity((px, py), self._last_palm, max(dt, 1e-6))
        speed  = velocity_magnitude((vx, vy))

        # Update last positions
        self._last_palm  = (px, py)
        self._last_wrist = (wx, wy)

        return FeatureVector(
            thumb_up          = t_up,
            index_up          = i_up,
            middle_up         = m_up,
            ring_up           = r_up,
            pinky_up          = p_up,
            fingers_extended  = extended_count,
            pinch_dist        = float(pd),
            is_pinching       = pinching,
            palm_x            = float(px),
            palm_y            = float(py),
            palm_z            = float(pz),
            thumb_y           = float(ty),
            index_x           = float(ix),
            index_y           = float(iy),
            velocity_x        = float(vx),
            velocity_y        = float(vy),
            speed             = float(speed),
            wrist_x           = float(wx),
            wrist_y           = float(wy),
            timestamp         = now
        )

    def reset(self):
        """Call when hand disappears — resets velocity baseline."""
        self._last_palm  = (0.5, 0.5)
        self._last_wrist = (0.5, 0.5)
        self._last_time  = time.time()
