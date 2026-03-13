# controllers/media.py
# ─────────────────────────────────────────────────────────────
#  Media controller — OS-level media keys
#  Works with Spotify, YouTube, any media player
#  Even when the window is in the background
# ─────────────────────────────────────────────────────────────

import pyautogui
from utils.logger import get_logger

_log = get_logger()


class MediaController:
    """
    Fires OS media key events via PyAutoGUI.
    These are hardware-level key presses — they work regardless
    of which application is currently focused.
    """

    def play_pause(self):
        """Toggle play/pause on active media player."""
        _log.info("Media → PLAY/PAUSE")
        pyautogui.press("playpause")

    def next_track(self):
        """Skip to next track."""
        _log.info("Media → NEXT TRACK")
        pyautogui.press("nexttrack")

    def prev_track(self):
        """Go to previous track."""
        _log.info("Media → PREV TRACK")
        pyautogui.press("prevtrack")

    def volume_up(self):
        """Press volume up key (fallback if Pycaw unavailable)."""
        pyautogui.press("volumeup")

    def volume_down(self):
        """Press volume down key (fallback if Pycaw unavailable)."""
        pyautogui.press("volumedown")

    def mute(self):
        """Toggle mute."""
        pyautogui.press("volumemute")
