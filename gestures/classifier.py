# gestures/classifier.py
# ─────────────────────────────────────────────────────────────
#  Rule-based gesture classifier
#  Takes FeatureVector → returns GestureLabel string
#
#  All decisions are pure geometry — no ML, no training
# ─────────────────────────────────────────────────────────────

from collections import deque
from gestures.features import FeatureVector

# ── Gesture Labels ────────────────────────────────────────────
class Gesture:
    NONE         = "NONE"
    OK_SIGN      = "OK_SIGN"        # master key — thumb + index circle
    INDEX_POINT  = "INDEX_POINT"    # cursor mode
    FIST         = "FIST"           # scroll mode
    PEACE_SIGN   = "PEACE_SIGN"     # volume up / down
    ROCK_SIGN    = "ROCK_SIGN"      # left click
    THREE_FINGERS= "THREE_FINGERS"  # next track
    FOUR_FINGERS = "FOUR_FINGERS"   # previous track
    PINCH        = "PINCH"          # click / volume
    OPEN_PALM    = "OPEN_PALM"      # play / pause
    WRIST_FLICK  = "WRIST_FLICK"    # previous track
    THUMBS_UP    = "THUMBS_UP"      # next song
    THUMBS_DOWN  = "THUMBS_DOWN"    # previous song
    UNKNOWN      = "UNKNOWN"


class GestureClassifier:
    """
    Classifies a FeatureVector into a Gesture label using rule-based logic.
    Also applies a majority-vote buffer to stabilize output.
    """

    def __init__(self, config: dict):
        gcfg = config.get("gesture", {})
        self._pinch_threshold   = gcfg.get("pinch_threshold",    0.06)
        self._fist_threshold    = gcfg.get("fist_threshold",     0.85)
        self._wrist_flick_vel   = gcfg.get("wrist_flick_velocity", 0.04)
        self._buffer_size       = gcfg.get("gesture_buffer_size", 8)
        self._confirm_frames    = gcfg.get("gesture_confirm_frames", 3)

        self._buffer: deque = deque(maxlen=self._buffer_size)
        self._consecutive: int = 0
        self._last_confirmed: str = Gesture.NONE

    # ─────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────

    def classify(self, fv: FeatureVector) -> str:
        """
        Classify a FeatureVector.

        Returns:
            Confirmed gesture label after majority-vote smoothing.
        """
        raw = self._raw_classify(fv)
        return self._smooth(raw)

    def reset(self):
        self._buffer.clear()
        self._consecutive   = 0
        self._last_confirmed = Gesture.NONE

    # ─────────────────────────────────────────────────────────
    # Raw classification (single frame)
    # ─────────────────────────────────────────────────────────

    def _raw_classify(self, fv: FeatureVector) -> str:
        # Priority order matters — check most specific first

        # 1. Thumbs Up (thumb extended upward, all fingers folded)
        if self._is_thumbs_up(fv):
            return Gesture.THUMBS_UP

        # 2. Thumbs Down (thumb extended downward, all fingers folded)
        if self._is_thumbs_down(fv):
            return Gesture.THUMBS_DOWN

        # 3. Fist (all fingers AND thumb curled)
        if self._is_fist(fv):
            return Gesture.FIST

        # 4. OK sign (thumb + index form circle, others curled)
        if self._is_ok(fv):
            return Gesture.OK_SIGN

        # 5. Open palm (all 5 extended)
        if self._is_open_palm(fv):
            return Gesture.OPEN_PALM

        # 6. Index point (only index up)
        if self._is_index_point(fv):
            return Gesture.INDEX_POINT

        # 7. Peace Sign (index + middle up, others down)
        if self._is_peace_sign(fv):
            return Gesture.PEACE_SIGN

        # 8. Rock Sign (index + pinky up, others down)
        if self._is_rock_sign(fv):
            return Gesture.ROCK_SIGN

        # 9. Three Fingers (index, middle, ring up)
        if self._is_three_fingers(fv):
            return Gesture.THREE_FINGERS

        # 10. Four Fingers (index, middle, ring, pinky up)
        if self._is_four_fingers(fv):
            return Gesture.FOUR_FINGERS

        # 11. Pinch (thumb + index close, regardless of other fingers)
        if self._is_pinch(fv):
            return Gesture.PINCH

        # 12. Wrist flick (fast leftward motion)
        if self._is_wrist_flick(fv):
            return Gesture.WRIST_FLICK

        return Gesture.UNKNOWN

    # ─────────────────────────────────────────────────────────
    # Individual gesture rules
    # ─────────────────────────────────────────────────────────

    def _is_thumbs_up(self, fv: FeatureVector) -> bool:
        """Thumb extended upward, all four fingers folded."""
        return (
            fv.thumb_up and
            not fv.index_up and
            not fv.middle_up and
            not fv.ring_up and
            not fv.pinky_up and
            fv.thumb_y < fv.wrist_y  # thumb tip above wrist (Y↓ in image space)
        )

    def _is_thumbs_down(self, fv: FeatureVector) -> bool:
        """Thumb extended downward, all four fingers folded."""
        return (
            fv.thumb_up and
            not fv.index_up and
            not fv.middle_up and
            not fv.ring_up and
            not fv.pinky_up and
            fv.thumb_y > fv.wrist_y  # thumb tip below wrist (Y↓ in image space)
        )

    def _is_fist(self, fv: FeatureVector) -> bool:
        """All four fingers AND thumb curled."""
        return (
            not fv.thumb_up and
            not fv.index_up and
            not fv.middle_up and
            not fv.ring_up and
            not fv.pinky_up
        )

    def _is_ok(self, fv: FeatureVector) -> bool:
        """
        OK sign: thumb and index form a circle (close together),
        middle, ring, pinky are extended upward.
        """
        circle_formed = fv.pinch_dist < self._pinch_threshold * 1.2
        others_up     = fv.middle_up and fv.ring_up and fv.pinky_up
        return circle_formed and others_up

    def _is_open_palm(self, fv: FeatureVector) -> bool:
        """All 5 fingers extended."""
        return (
            fv.index_up and
            fv.middle_up and
            fv.ring_up and
            fv.pinky_up and
            fv.fingers_extended >= 4
        )

    def _is_index_point(self, fv: FeatureVector) -> bool:
        """Only index finger extended, others curled."""
        return (
            fv.index_up and
            not fv.middle_up and
            not fv.ring_up and
            not fv.pinky_up
        )

    def _is_pinch(self, fv: FeatureVector) -> bool:
        """Thumb and index tips are close together."""
        return fv.is_pinching and not self._is_fist(fv)

    def _is_wrist_flick(self, fv: FeatureVector) -> bool:
        """
        Fast leftward wrist/palm motion.
        velocity_x is negative when moving left (x decreases).
        """
        return fv.velocity_x < -self._wrist_flick_vel

    def _is_peace_sign(self, fv: FeatureVector) -> bool:
        """Index and middle up, others curled."""
        return (
            fv.index_up and
            fv.middle_up and
            not fv.ring_up and
            not fv.pinky_up
        )

    def _is_rock_sign(self, fv: FeatureVector) -> bool:
        """Index and pinky up, middle and ring curled."""
        return (
            fv.index_up and
            not fv.middle_up and
            not fv.ring_up and
            fv.pinky_up
        )

    def _is_three_fingers(self, fv: FeatureVector) -> bool:
        """Index, middle, and ring fingers extended. Pinky and thumb curled."""
        return (
            not fv.thumb_up and
            fv.index_up and
            fv.middle_up and
            fv.ring_up and
            not fv.pinky_up
        )

    def _is_four_fingers(self, fv: FeatureVector) -> bool:
        """All fingers except thumb extended."""
        return (
            not fv.thumb_up and
            fv.index_up and
            fv.middle_up and
            fv.ring_up and
            fv.pinky_up
        )

    # ─────────────────────────────────────────────────────────
    # Majority-vote smoothing buffer
    # ─────────────────────────────────────────────────────────

    def _smooth(self, raw: str) -> str:
        """
        Add raw label to rolling buffer, return majority vote
        only if it has persisted for confirm_frames.
        """
        self._buffer.append(raw)

        if len(self._buffer) < self._buffer_size:
            return self._last_confirmed

        # Majority vote
        majority = max(set(self._buffer), key=self._buffer.count)

        if majority == self._last_confirmed:
            self._consecutive += 1
        else:
            self._consecutive = 1
            self._last_confirmed = majority

        if self._consecutive >= self._confirm_frames:
            return self._last_confirmed

        return self._last_confirmed
