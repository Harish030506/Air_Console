# controllers/mouse.py
# ─────────────────────────────────────────────────────────────
#  Virtual mouse controller
#  Maps normalized hand coordinates → screen coordinates
#  Applies adaptive precision (sniper mode for slow movement)
# ─────────────────────────────────────────────────────────────

import pyautogui
import numpy as np
from utils.geometry import lerp, map_range, clamp

# Safety — disable pyautogui fail-safe corner for smoother control
pyautogui.FAILSAFE = True
pyautogui.PAUSE    = 0.0   # remove built-in delay


class MouseController:
    """
    Converts normalized (0–1) hand coordinates to screen pixel coordinates
    and moves the system cursor.
    """

    def __init__(self, config: dict):
        mcfg = config.get("mouse", {})

        self._smoothing          = mcfg.get("smoothing",            0.15)
        self._margin             = mcfg.get("screen_margin",        0.10)
        self._sniper_threshold   = mcfg.get("sniper_speed_threshold", 0.01)
        self._sniper_multiplier  = mcfg.get("sniper_multiplier",    0.3)
        self._normal_multiplier  = mcfg.get("normal_multiplier",    1.0)

        # Get screen resolution
        self._sw, self._sh = pyautogui.size()

        # Current cursor position (used for lerp smoothing)
        self._cur_x: float = self._sw / 2
        self._cur_y: float = self._sh / 2

        # Clicking state
        self._clicking: bool = False

    def move(self, norm_x: float, norm_y: float, speed: float = 0.0):
        """
        Move cursor to position mapped from normalized hand coordinates.

        Args:
            norm_x: Normalized X (0=left, 1=right) — from index finger
            norm_y: Normalized Y (0=top, 1=bottom)
            speed:  Palm velocity magnitude for adaptive precision
        """
        m = self._margin

        # Map from usable frame region (ignoring edges) to screen
        target_x = map_range(norm_x, m, 1.0 - m, 0, self._sw)
        target_y = map_range(norm_y, m, 1.0 - m, 0, self._sh)

        # Clamp to screen bounds
        target_x = clamp(target_x, 0, self._sw - 1)
        target_y = clamp(target_y, 0, self._sh - 1)

        # Adaptive precision — slow hand = reduced sensitivity
        multiplier = (
            self._sniper_multiplier
            if speed < self._sniper_threshold
            else self._normal_multiplier
        )

        # Lerp toward target (smoothing)
        t = self._smoothing * multiplier
        self._cur_x = lerp(self._cur_x, target_x, min(t * 3, 1.0))
        self._cur_y = lerp(self._cur_y, target_y, min(t * 3, 1.0))

        pyautogui.moveTo(int(self._cur_x), int(self._cur_y))

    def click(self):
        """Perform a left click at current position."""
        if not self._clicking:
            pyautogui.click()
            self._clicking = True

    def release_click(self):
        """Reset click state."""
        self._clicking = False

    def reset(self):
        """Reset to center of screen."""
        self._cur_x = self._sw / 2
        self._cur_y = self._sh / 2
