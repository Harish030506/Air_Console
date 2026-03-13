# filters/one_euro.py
# ─────────────────────────────────────────────────────────────
#  One Euro Filter — adaptive smoothing for hand coordinates
#
#  Key property: slow movement = heavy smoothing (precision)
#                fast movement = light smoothing  (responsiveness)
#
#  Paper: Géry Casiez et al. "1€ Filter: A Simple Speed-based
#         Low-pass Filter for Noisy Input in Interactive Systems"
# ─────────────────────────────────────────────────────────────

import time
import math


class _LowPassFilter:
    """Internal single-value low-pass filter."""

    def __init__(self, cutoff: float):
        self._cutoff = cutoff
        self._x      = None   # last filtered value
        self._dx     = 0.0    # last derivative

    def _alpha(self, cutoff: float, dt: float) -> float:
        """Compute smoothing factor alpha from cutoff frequency."""
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, x: float, dt: float, cutoff: float = None) -> float:
        cutoff = cutoff if cutoff is not None else self._cutoff
        if self._x is None:
            self._x = x
            return x
        a = self._alpha(cutoff, dt)
        filtered = a * x + (1.0 - a) * self._x
        self._x = filtered
        return filtered

    def last_value(self) -> float:
        return self._x if self._x is not None else 0.0


class OneEuroFilter:
    """
    One Euro Filter for a single scalar value.

    Args:
        min_cutoff: Minimum cutoff frequency — lower = smoother (try 1.0)
        beta:       Speed coefficient — higher = faster response (try 0.05)
        d_cutoff:   Cutoff for derivative filter (usually 1.0)
    """

    def __init__(self, min_cutoff: float = 1.0,
                 beta: float = 0.05,
                 d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta       = beta
        self.d_cutoff   = d_cutoff
        self._x_filter  = _LowPassFilter(min_cutoff)
        self._dx_filter = _LowPassFilter(d_cutoff)
        self._last_time = None

    def __call__(self, x: float, timestamp: float = None) -> float:
        """
        Filter a new value.

        Args:
            x:         Raw input value
            timestamp: Current time in seconds (uses time.time() if None)

        Returns:
            Smoothed value
        """
        if timestamp is None:
            timestamp = time.time()

        if self._last_time is None:
            self._last_time = timestamp
            return self._x_filter.filter(x, 1.0)

        dt = timestamp - self._last_time
        if dt <= 0:
            dt = 1e-6   # prevent division by zero

        self._last_time = timestamp

        # Estimate derivative
        dx_raw = (x - self._x_filter.last_value()) / dt
        dx = self._dx_filter.filter(dx_raw, dt, self.d_cutoff)

        # Adaptive cutoff based on speed
        cutoff = self.min_cutoff + self.beta * abs(dx)

        return self._x_filter.filter(x, dt, cutoff)

    def reset(self):
        """Reset filter state (call when hand disappears and reappears)."""
        self._x_filter  = _LowPassFilter(self.min_cutoff)
        self._dx_filter = _LowPassFilter(self.d_cutoff)
        self._last_time = None


class OneEuroFilter2D:
    """
    Two-dimensional One Euro Filter for (x, y) coordinates.
    Applies independent filters to each axis.
    """

    def __init__(self, min_cutoff: float = 1.0,
                 beta: float = 0.05,
                 d_cutoff: float = 1.0):
        self._fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._fy = OneEuroFilter(min_cutoff, beta, d_cutoff)

    def __call__(self, x: float, y: float,
                 timestamp: float = None) -> tuple:
        """
        Filter (x, y) coordinates.

        Returns:
            (smooth_x, smooth_y) tuple
        """
        if timestamp is None:
            timestamp = time.time()
        return (self._fx(x, timestamp), self._fy(y, timestamp))

    def reset(self):
        self._fx.reset()
        self._fy.reset()


class OneEuroFilter3D:
    """
    Three-dimensional One Euro Filter for (x, y, z) coordinates.
    """

    def __init__(self, min_cutoff: float = 1.0,
                 beta: float = 0.05,
                 d_cutoff: float = 1.0):
        self._fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._fy = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._fz = OneEuroFilter(min_cutoff, beta, d_cutoff)

    def __call__(self, x: float, y: float, z: float,
                 timestamp: float = None) -> tuple:
        if timestamp is None:
            timestamp = time.time()
        return (
            self._fx(x, timestamp),
            self._fy(y, timestamp),
            self._fz(z, timestamp)
        )

    def reset(self):
        self._fx.reset()
        self._fy.reset()
        self._fz.reset()
