# controllers/scroll.py
# ─────────────────────────────────────────────────────────────
#  Scroll controller — fist + vertical movement
# ─────────────────────────────────────────────────────────────

import pyautogui
from utils.geometry import clamp


class ScrollController:
    """
    Maps vertical fist movement to scroll events.
    Moving hand UP   → scroll up (positive)
    Moving hand DOWN → scroll down (negative)
    """

    def __init__(self, config: dict):
        scfg = config.get("scroll", {})
        self._sensitivity = scfg.get("sensitivity", 8)
        self._dead_zone   = scfg.get("dead_zone",   0.02)

    def scroll(self, velocity_y: float):
        """
        Execute scroll based on vertical velocity.

        Args:
            velocity_y: Vertical velocity (positive = downward in image space)
                        Inverted: moving hand up = negative velocity_y = scroll up
        """
        if abs(velocity_y) < self._dead_zone:
            return   # inside dead zone — no scroll

        # Invert: hand moving up (negative vy) = scroll up (positive)
        scroll_amount = -velocity_y * self._sensitivity
        scroll_amount = clamp(scroll_amount, -10, 10)

        pyautogui.scroll(int(scroll_amount))
