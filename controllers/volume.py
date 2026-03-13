# controllers/volume.py
# ─────────────────────────────────────────────────────────────
#  Volume controller
#  Windows: Pycaw (direct audio API — precise)
#  Fallback: PyAutoGUI volume keys
# ─────────────────────────────────────────────────────────────

import sys
from utils.geometry import clamp
from utils.logger import get_logger

_log = get_logger()


def _init_pycaw():
    """Try to initialize Pycaw. Returns controller or None."""
    try:
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
        from comtypes import CLSCTX_ALL
        import ctypes

        devices = AudioUtilities.GetSpeakers()
        interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        volume = ctypes.cast(interface, ctypes.POINTER(IAudioEndpointVolume))
        _log.info("Pycaw initialized — direct volume control active")
        return volume
    except Exception as e:
        _log.warn(f"Pycaw unavailable ({e}) — falling back to keyboard volume keys")
        return None


class VolumeController:
    """
    Controls system volume.
    Pinch + move hand up   → volume increases
    Pinch + move hand down → volume decreases
    """

    def __init__(self, config: dict):
        vcfg = config.get("volume", {})
        self._sensitivity = vcfg.get("sensitivity", 1.5)
        self._min_vol     = vcfg.get("min_volume",  0.0)
        self._max_vol     = vcfg.get("max_volume",  1.0)

        self._pycaw_vol   = _init_pycaw()
        self._current_vol: float = self._get_current_volume()

    def adjust(self, delta: float):
        """
        Adjust volume by delta amount.

        Args:
            delta: Positive = increase, Negative = decrease
                   Comes from hand Y movement (up = positive delta)
        """
        change = delta * self._sensitivity
        old_vol = self._current_vol
        self._current_vol = clamp(
            self._current_vol + change,
            self._min_vol,
            self._max_vol
        )
        self._set_volume(self._current_vol, old_vol)

    def set_absolute(self, level: float):
        """Set volume to absolute level (0.0 – 1.0)."""
        old_vol = self._current_vol
        self._current_vol = clamp(level, self._min_vol, self._max_vol)
        self._set_volume(self._current_vol, old_vol)

    @property
    def current_volume(self) -> float:
        return self._current_vol

    # ─────────────────────────────────────────────────────────
    # Internal
    # ─────────────────────────────────────────────────────────

    def _set_volume(self, level: float, old_level: float = None):
        if self._pycaw_vol is not None:
            try:
                self._pycaw_vol.SetMasterVolumeLevelScalar(level, None)
                return
            except Exception as e:
                _log.warn(f"Pycaw set failed: {e}")

        # Fallback: press volume keys proportionally
        if old_level is None:
            old_level = self._get_current_volume()
            
        import pyautogui
        if level > old_level:
            pyautogui.press("volumeup")
        elif level < old_level:
            pyautogui.press("volumedown")

    def _get_current_volume(self) -> float:
        if self._pycaw_vol is not None:
            try:
                return float(self._pycaw_vol.GetMasterVolumeLevelScalar())
            except Exception:
                pass
        return 0.5   # default assumption
