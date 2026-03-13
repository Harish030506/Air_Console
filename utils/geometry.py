# utils/geometry.py
# ─────────────────────────────────────────────────────────────
#  Pure math helpers — distance, angle, velocity, palm center
#  No dependencies except numpy
# ─────────────────────────────────────────────────────────────

import numpy as np


def distance(p1, p2) -> float:
    """
    Euclidean distance between two points.
    Points can be (x, y) or (x, y, z) tuples/lists.
    """
    return float(np.linalg.norm(np.array(p1) - np.array(p2)))


def distance_2d(p1, p2) -> float:
    """
    2D distance ignoring Z coordinate.
    """
    return float(np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2))


def palm_center(landmarks) -> tuple:
    """
    Calculate palm center from MediaPipe landmarks.
    Uses wrist (0) and four knuckle bases (5, 9, 13, 17)
    for a stable reference point.

    Args:
        landmarks: MediaPipe hand landmarks object

    Returns:
        (x, y, z) normalized palm center coordinates
    """
    palm_indices = [0, 5, 9, 13, 17]
    xs = [landmarks.landmark[i].x for i in palm_indices]
    ys = [landmarks.landmark[i].y for i in palm_indices]
    zs = [landmarks.landmark[i].z for i in palm_indices]
    return (float(np.mean(xs)), float(np.mean(ys)), float(np.mean(zs)))


def finger_extended(landmarks, finger_tip: int, finger_pip: int) -> bool:
    """
    Check if a finger is extended.
    A finger is extended if its tip Y is above its PIP joint Y.
    (Y increases downward in image space, so tip.y < pip.y = extended)

    Finger landmark indices:
        Thumb:  tip=4,  ip=3,   mcp=2
        Index:  tip=8,  pip=6,  mcp=5
        Middle: tip=12, pip=10, mcp=9
        Ring:   tip=16, pip=14, mcp=13
        Pinky:  tip=20, pip=18, mcp=17
    """
    tip_y = landmarks.landmark[finger_tip].y
    pip_y = landmarks.landmark[finger_pip].y
    return tip_y < pip_y


def thumb_extended(landmarks) -> bool:
    """
    Thumb extension check uses X-axis instead of Y-axis
    because thumb bends sideways relative to palm.
    Works for right hand facing camera (mirrored feed).
    """
    tip_x = landmarks.landmark[4].x
    ip_x  = landmarks.landmark[3].x
    mcp_x = landmarks.landmark[2].x
    # Thumb extended = tip is further from palm center than IP joint
    palm_x = palm_center(landmarks)[0]
    return abs(tip_x - palm_x) > abs(ip_x - palm_x)


def all_fingers_extended(landmarks) -> bool:
    """Returns True if index, middle, ring, pinky are all extended."""
    return (
        finger_extended(landmarks, 8,  6)  and  # index
        finger_extended(landmarks, 12, 10) and  # middle
        finger_extended(landmarks, 16, 14) and  # ring
        finger_extended(landmarks, 20, 18)       # pinky
    )


def all_fingers_curled(landmarks) -> bool:
    """Returns True if index, middle, ring, pinky are all curled."""
    return (
        not finger_extended(landmarks, 8,  6)  and
        not finger_extended(landmarks, 12, 10) and
        not finger_extended(landmarks, 16, 14) and
        not finger_extended(landmarks, 20, 18)
    )


def pinch_distance(landmarks) -> float:
    """
    Distance between thumb tip (4) and index tip (8).
    Normalized — values below ~0.06 indicate a pinch.
    """
    p1 = (landmarks.landmark[4].x, landmarks.landmark[4].y)
    p2 = (landmarks.landmark[8].x, landmarks.landmark[8].y)
    return distance_2d(p1, p2)


def velocity(current_pos: tuple, last_pos: tuple, dt: float) -> tuple:
    """
    Calculate velocity vector between two positions.

    Args:
        current_pos: (x, y) current position
        last_pos:    (x, y) previous position
        dt:          time delta in seconds

    Returns:
        (vx, vy) velocity tuple
    """
    if dt <= 0:
        return (0.0, 0.0)
    vx = (current_pos[0] - last_pos[0]) / dt
    vy = (current_pos[1] - last_pos[1]) / dt
    return (float(vx), float(vy))


def velocity_magnitude(vel: tuple) -> float:
    """Scalar speed from velocity vector."""
    return float(np.sqrt(vel[0] ** 2 + vel[1] ** 2))


def lerp(a: float, b: float, t: float) -> float:
    """
    Linear interpolation between a and b.
    t=0 returns a, t=1 returns b.
    Used for smooth cursor movement.
    """
    return a + (b - a) * t


def map_range(value: float,
              in_min: float, in_max: float,
              out_min: float, out_max: float) -> float:
    """
    Map a value from one range to another.
    Equivalent to Arduino's map() or np.interp for single values.
    """
    return float(np.interp(value, [in_min, in_max], [out_min, out_max]))


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp value between min and max."""
    return float(max(min_val, min(max_val, value)))
