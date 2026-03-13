# gestures/state_machine.py
# ─────────────────────────────────────────────────────────────
#  State Machine — LOCKED / TRANSITION / ACTIVE
#  Also handles:
#    - OK sign hold timer (lock/unlock)
#    - Open palm hold timer (play/pause)
#    - Double tap detection (next track)
#    - Auto-lock on hand absence
# ─────────────────────────────────────────────────────────────

import time
from gestures.classifier import Gesture
from utils.logger import get_logger

# ── System States ─────────────────────────────────────────────
class State:
    LOCKED     = "LOCKED"
    TRANSITION = "TRANSITION"
    ACTIVE     = "ACTIVE"


# ── Command output from state machine ────────────────────────
class Command:
    NONE          = "NONE"
    MOVE_CURSOR   = "MOVE_CURSOR"
    LEFT_CLICK    = "LEFT_CLICK"
    SCROLL        = "SCROLL"
    VOLUME        = "VOLUME"
    NEXT_TRACK    = "NEXT_TRACK"
    PREV_TRACK    = "PREV_TRACK"
    PLAY_PAUSE    = "PLAY_PAUSE"
    SYSTEM_UNLOCK = "SYSTEM_UNLOCK"
    SYSTEM_LOCK   = "SYSTEM_LOCK"


class StateMachine:
    """
    Manages system state and translates confirmed gestures
    into executable commands with proper timing guards.
    """

    def __init__(self, config: dict):
        gcfg = config.get("gesture", {})

        self._ok_hold_frames        = gcfg.get("ok_hold_frames",       45)
        self._palm_hold_frames      = gcfg.get("open_palm_hold_frames", 30)
        self._double_tap_window     = gcfg.get("double_tap_window",    0.5)

        # State
        self._state: str        = State.LOCKED
        self._last_gesture: str = Gesture.NONE

        # Hold counters
        self._ok_hold_count:   int = 0
        self._palm_hold_count: int = 0

        # Double tap tracking
        self._last_pinch_time: float = 0.0
        self._pinch_pending:   bool  = False

        # Auto-lock
        self._no_hand_frames:  int   = 0
        self._auto_lock_frames: int  = 90   # ~3s at 30fps

        # Debounce — prevent command spam
        self._last_command_time: float     = 0.0
        self._command_cooldown:  float     = 0.3  # seconds

        # Thumbs gestures — slower, dedicated cooldown
        self._last_thumbs_time: float      = 0.0
        self._thumbs_cooldown:  float      = 1.0  # seconds (slower than global)

        # Volume tracking
        self._volume_ref_y:    float = 0.5   # y position when pinch started

        self._log = get_logger()

    # ─────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────

    @property
    def state(self) -> str:
        return self._state

    @property
    def ok_hold_progress(self) -> float:
        """0.0 → 1.0 progress toward unlock (for HUD arc)."""
        return min(1.0, self._ok_hold_count / self._ok_hold_frames)

    def update(self, gesture: str, feature_vector=None,
               hand_present: bool = True) -> tuple:
        """
        Process current gesture and return (command, payload).

        Args:
            gesture:        Confirmed gesture label from classifier
            feature_vector: FeatureVector for coordinate data
            hand_present:   Whether MediaPipe detected a hand

        Returns:
            (Command string, payload dict)
        """
        fv = feature_vector

        # ── Auto-lock when hand disappears ───────────────────
        if not hand_present:
            self._no_hand_frames += 1
            if self._no_hand_frames >= self._auto_lock_frames:
                if self._state == State.ACTIVE:
                    self._lock()
                    return (Command.SYSTEM_LOCK, {})
            return (Command.NONE, {})
        else:
            self._no_hand_frames = 0

        # ── Master key: OK sign hold (works in any state) ────
        if gesture == Gesture.OK_SIGN:
            self._ok_hold_count += 1
            if self._ok_hold_count >= self._ok_hold_frames:
                self._ok_hold_count = 0
                if self._state == State.LOCKED:
                    self._unlock()
                    return (Command.SYSTEM_UNLOCK, {})
                else:
                    self._lock()
                    return (Command.SYSTEM_LOCK, {})
        else:
            self._ok_hold_count = 0

        # ── LOCKED — nothing else executes ───────────────────
        if self._state == State.LOCKED:
            return (Command.NONE, {})

        # ── ACTIVE — route gestures to commands ──────────────
        return self._route_active(gesture, fv)

    # ─────────────────────────────────────────────────────────
    # Active state routing
    # ─────────────────────────────────────────────────────────

    def _route_active(self, gesture: str, fv) -> tuple:
        now = time.time()

        # ── Index point → cursor movement ────────────────────
        if gesture == Gesture.INDEX_POINT:
            self._reset_volume_ref(fv)
            payload = {
                "x": fv.index_x if fv else 0.5,
                "y": fv.index_y if fv else 0.5,
                "speed": fv.speed if fv else 0.0
            }
            return (Command.MOVE_CURSOR, payload)

        # ── Thumbs Up → Next Track ───────────────────────────
        if gesture == Gesture.THUMBS_UP:
            if self._can_fire_thumbs(now):
                self._last_thumbs_time = now
                return (Command.NEXT_TRACK, {})

        # ── Thumbs Down → Previous Track ─────────────────────
        if gesture == Gesture.THUMBS_DOWN:
            if self._can_fire_thumbs(now):
                self._last_thumbs_time = now
                return (Command.PREV_TRACK, {})

        # ── Fist → scroll ────────────────────────────────────
        if gesture == Gesture.FIST:
            self._reset_volume_ref(fv)
            payload = {
                "velocity_y": fv.velocity_y if fv else 0.0,
                "palm_y":     fv.palm_y     if fv else 0.5
            }
            return (Command.SCROLL, payload)

        # ── Peace Sign → Volume up/down ──────────────────────
        if gesture == Gesture.PEACE_SIGN:
            return self._handle_peace_sign_volume(fv)
            
        # ── Rock Sign → Left Click ───────────────────────────
        if gesture == Gesture.ROCK_SIGN:
            if self._can_fire(now):
                self._last_command_time = now
                return (Command.LEFT_CLICK, {})

        # ── Three Fingers → Next Track ───────────────────────
        if gesture == Gesture.THREE_FINGERS:
            if self._can_fire(now):
                self._last_command_time = now
                return (Command.NEXT_TRACK, {})

        # ── Four Fingers → Previous Track ────────────────────
        if gesture == Gesture.FOUR_FINGERS:
            if self._can_fire(now):
                self._last_command_time = now
                return (Command.PREV_TRACK, {})

        # ── Open palm (held) → play/pause ────────────────────
        if gesture == Gesture.OPEN_PALM:
            self._palm_hold_count += 1
            if self._palm_hold_count >= self._palm_hold_frames:
                self._palm_hold_count = 0
                if self._can_fire(now):
                    self._last_command_time = now
                    return (Command.PLAY_PAUSE, {})
        else:
            self._palm_hold_count = 0

        # ── Wrist flick → previous track ─────────────────────
        if gesture == Gesture.WRIST_FLICK:
            if self._can_fire(now):
                self._last_command_time = now
                return (Command.PREV_TRACK, {})

        return (Command.NONE, {})

    # ─────────────────────────────────────────────────────────
    # Volume Control (Peace Sign)
    # ─────────────────────────────────────────────────────────

    def _handle_peace_sign_volume(self, fv) -> tuple:
        palm_y = fv.palm_y if fv else 0.5

        if fv:
            if self._volume_ref_y is None:
                self._volume_ref_y = palm_y
                
            delta = self._volume_ref_y - palm_y  # up = positive
            
            # Add a small movement threshold to avoid jitter
            if abs(delta) > 0.02:
                payload = {"delta": delta, "palm_y": palm_y}
                self._volume_ref_y = palm_y  # update reference continuously
                return (Command.VOLUME, payload)
            
        return (Command.NONE, {})

    # ─────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────

    def _unlock(self):
        self._state = State.ACTIVE
        self._log.info("State → ACTIVE")

    def _lock(self):
        self._state           = State.LOCKED
        self._ok_hold_count   = 0
        self._palm_hold_count = 0
        self._pinch_pending   = False
        self._log.info("State → LOCKED")

    def _can_fire(self, now: float) -> bool:
        """Cooldown guard — prevents command spam."""
        return (now - self._last_command_time) >= self._command_cooldown

    def _can_fire_thumbs(self, now: float) -> bool:
        """Slower cooldown guard specifically for thumbs up/down."""
        return (now - self._last_thumbs_time) >= self._thumbs_cooldown

    def _reset_volume_ref(self, fv):
        """Reset volume reference when switching to non-pinch gesture."""
        self._volume_ref_y = fv.palm_y if fv else 0.5
