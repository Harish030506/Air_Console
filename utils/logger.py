# utils/logger.py
# ─────────────────────────────────────────────────────────────
#  Simple timestamped logger — toggle via config.yaml
# ─────────────────────────────────────────────────────────────

import time
from datetime import datetime


class Logger:
    def __init__(self, enabled: bool = False, log_gestures: bool = False):
        self.enabled      = enabled
        self.log_gestures = log_gestures
        self._start       = time.time()

    def _ts(self) -> str:
        elapsed = time.time() - self._start
        return f"[{elapsed:7.3f}s]"

    def info(self, msg: str):
        if self.enabled:
            print(f"{self._ts()} INFO  {msg}")

    def gesture(self, gesture: str, state: str):
        if self.enabled and self.log_gestures:
            print(f"{self._ts()} GEST  {gesture:<20} state={state}")

    def warn(self, msg: str):
        print(f"{self._ts()} WARN  {msg}")

    def error(self, msg: str):
        print(f"{self._ts()} ERROR {msg}")

    def fps(self, fps: float):
        if self.enabled:
            print(f"{self._ts()} FPS   {fps:.1f}")


# Global logger instance — imported by other modules
_logger: Logger = None


def init_logger(config: dict):
    global _logger
    dbg = config.get("debug", {})
    _logger = Logger(
        enabled=dbg.get("enabled", False),
        log_gestures=dbg.get("log_gestures", False)
    )
    return _logger


def get_logger() -> Logger:
    global _logger
    if _logger is None:
        _logger = Logger()
    return _logger
