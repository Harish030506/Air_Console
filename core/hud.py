# core/hud.py
# ─────────────────────────────────────────────────────────────
#  Thread D — HUD (Heads-Up Display) renderer
#  Draws visual feedback on camera feed:
#    - Hand landmark skeleton
#    - Color aura (Red=Locked, Yellow=Transition, Green=Active)
#    - Gesture label
#    - System state
#    - Unlock progress arc
#    - Volume bar
#    - FPS counter
# ─────────────────────────────────────────────────────────────

import cv2
import math
import threading
import numpy as np
from queue import Queue, Empty

import mediapipe as mp

from gestures.state_machine import State
from utils.logger import get_logger


class HUDThread(threading.Thread):
    """
    Dedicated rendering thread — locked to 30fps.
    Draws overlays on camera frame and calls cv2.imshow.
    """

    def __init__(self, hud_queue: Queue,
                 stop_event: threading.Event,
                 config: dict):
        super().__init__(name="Thread-HUD", daemon=True)

        self._queue = hud_queue
        self._stop  = stop_event
        self._log   = get_logger()

        hcfg = config.get("hud", {})
        self._show_landmarks  = hcfg.get("show_landmarks",    True)
        self._show_gesture    = hcfg.get("show_gesture_label", True)
        self._show_state      = hcfg.get("show_state",        True)
        self._show_volume     = hcfg.get("show_volume_bar",   True)
        self._aura_radius     = hcfg.get("aura_radius",       40)

        colors = hcfg.get("colors", {})
        self._color_locked     = tuple(colors.get("locked",     [0, 0, 220]))
        self._color_transition = tuple(colors.get("transition", [0, 180, 220]))
        self._color_active     = tuple(colors.get("active",     [0, 220, 60]))

        self._mp_drawing       = mp.solutions.drawing_utils
        self._mp_drawing_styles= mp.solutions.drawing_styles
        self._mp_hands         = mp.solutions.hands

        # Last known HUD data (used if queue is empty)
        self._last_data: dict = None

    def run(self):
        self._log.info("HUD thread started")
        cv2.namedWindow("Air Console", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Air Console", 800, 600)

        while not self._stop.is_set():
            # Get latest HUD data (non-blocking)
            try:
                data = self._queue.get(timeout=0.05)
                self._last_data = data
            except Empty:
                data = self._last_data

            if data is None:
                continue

            rendered = self._render(data)
            cv2.imshow("Air Console", rendered)

            # Check for Q key to quit
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self._stop.set()
                break

        cv2.destroyAllWindows()
        self._log.info("HUD thread stopped")

    # ─────────────────────────────────────────────────────────
    # Rendering
    # ─────────────────────────────────────────────────────────

    def _render(self, data: dict) -> np.ndarray:
        frame       = data.get("frame")
        landmarks   = data.get("landmarks")
        gesture     = data.get("gesture",     "NONE")
        state       = data.get("state",       State.LOCKED)
        ok_progress = data.get("ok_progress", 0.0)
        smooth_palm = data.get("smooth_palm", (0.5, 0.5))
        hand_present= data.get("hand_present", False)
        fps         = data.get("fps",          0.0)

        if frame is None:
            return np.zeros((480, 640, 3), dtype=np.uint8)

        canvas = frame.copy()
        h, w   = canvas.shape[:2]

        # ── Determine state color ────────────────────────────
        color = self._state_color(state)

        # ── Draw landmark skeleton ────────────────────────────
        if self._show_landmarks and landmarks:
            self._mp_drawing.draw_landmarks(
                canvas,
                landmarks,
                self._mp_hands.HAND_CONNECTIONS,
                self._mp_drawing_styles.get_default_hand_landmarks_style(),
                self._mp_drawing_styles.get_default_hand_connections_style()
            )

        # ── Draw aura around palm ─────────────────────────────
        if hand_present:
            palm_px = int(smooth_palm[0] * w)
            palm_py = int(smooth_palm[1] * h)

            # Outer glow (semi-transparent)
            overlay = canvas.copy()
            cv2.circle(overlay, (palm_px, palm_py),
                       self._aura_radius + 15, color, -1)
            cv2.addWeighted(overlay, 0.15, canvas, 0.85, 0, canvas)

            # Solid ring
            cv2.circle(canvas, (palm_px, palm_py),
                       self._aura_radius, color, 3)

            # Unlock progress arc (yellow arc fills as OK held)
            if ok_progress > 0.01:
                self._draw_progress_arc(
                    canvas, palm_px, palm_py,
                    self._aura_radius + 10,
                    ok_progress,
                    self._color_transition
                )

        # ── State badge (top-left) ───────────────────────────
        if self._show_state:
            badge_text = f"  {state}  "
            self._draw_badge(canvas, badge_text, (12, 12), color)

        # ── Gesture label (top-center) ───────────────────────
        if self._show_gesture and hand_present:
            label = gesture.replace("_", " ")
            text_w = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0]
            cx = (w - text_w) // 2
            cv2.putText(canvas, label, (cx, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # ── FPS (bottom-left) ────────────────────────────────
        cv2.putText(canvas, f"FPS: {fps:.1f}",
                    (12, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (180, 180, 180), 1)

        # ── No hand indicator ────────────────────────────────
        if not hand_present:
            cv2.putText(canvas, "No hand detected",
                        (w // 2 - 100, h // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (100, 100, 100), 2)

        # ── Gesture guide (bottom-right, small) ──────────────
        self._draw_guide(canvas, w, h, state)

        return canvas

    def _draw_progress_arc(self, canvas, cx, cy, r, progress, color):
        """Draw an arc showing OK-hold unlock progress."""
        start_angle = -90  # start from top
        end_angle   = start_angle + int(360 * progress)
        cv2.ellipse(canvas, (cx, cy), (r, r),
                    0, start_angle, end_angle, color, 3)

    def _draw_badge(self, canvas, text, pos, color):
        """Draw a filled rectangle badge with text."""
        x, y = pos
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(canvas, (x, y), (x + tw + 8, y + th + 10), color, -1)
        cv2.putText(canvas, text, (x + 4, y + th + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    def _draw_guide(self, canvas, w, h, state):
        """Small gesture reference guide in bottom-right corner."""
        if state == State.LOCKED:
            lines = ["OK (hold) → Unlock"]
        else:
            lines = [
                "☝  Index   → Cursor",
                "✊  Fist    → Scroll",
                "🤏  Pinch   → Click",
                "🤏🤏 x2    → Next",
                "👈  Flick   → Prev",
                "🖐  Palm    → Play/Pause",
                "🤏↕ Pinch  → Volume",
                "OK (hold)  → Lock",
            ]

        font  = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.38
        pad   = 10
        line_h= 16

        total_h = len(lines) * line_h + pad * 2
        max_w   = max(cv2.getTextSize(l, font, scale, 1)[0][0] for l in lines) + pad * 2

        x0 = w - max_w - 8
        y0 = h - total_h - 8

        # Background
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x0, y0), (w - 8, h - 8), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.6, canvas, 0.4, 0, canvas)

        for i, line in enumerate(lines):
            cv2.putText(canvas, line,
                        (x0 + pad, y0 + pad + (i + 1) * line_h),
                        font, scale, (200, 200, 200), 1)

    def _state_color(self, state: str) -> tuple:
        if state == State.ACTIVE:
            return self._color_active
        elif state == State.TRANSITION:
            return self._color_transition
        else:
            return self._color_locked
