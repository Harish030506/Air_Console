# core/processor.py
# ─────────────────────────────────────────────────────────────
#  Thread B — Processing pipeline
#  MediaPipe → One Euro Filter → Feature Extraction
#  → Gesture Classification → State Machine → Command Queue
# ─────────────────────────────────────────────────────────────

import cv2
import time
import threading
import numpy as np
from queue import Queue, Empty

import mediapipe as mp

from filters.one_euro import OneEuroFilter2D
from gestures.features import FeatureExtractor
from gestures.classifier import GestureClassifier
from gestures.state_machine import StateMachine
from utils.logger import get_logger


class ProcessorThread(threading.Thread):
    """
    Heart of the system — runs the full perception-to-command pipeline.
    Sleeps while waiting for frames, then processes as fast as possible.
    """

    def __init__(self,
                 frame_queue:   Queue,
                 command_queue: Queue,
                 hud_queue:     Queue,
                 stop_event:    threading.Event,
                 config:        dict):
        super().__init__(name="Thread-Processor", daemon=True)

        self._frame_q   = frame_queue
        self._command_q = command_queue
        self._hud_q     = hud_queue
        self._stop      = stop_event
        self._config    = config
        self._log       = get_logger()

        # MediaPipe setup
        mpcfg = config.get("mediapipe", {})
        mp_hands = mp.solutions.hands
        self._hands = mp_hands.Hands(
            model_complexity         = mpcfg.get("model_complexity",          0),
            max_num_hands            = mpcfg.get("max_hands",                 1),
            min_detection_confidence = mpcfg.get("min_detection_confidence", 0.7),
            min_tracking_confidence  = mpcfg.get("min_tracking_confidence",  0.6)
        )

        # One Euro Filter for palm coordinates
        oecfg = config.get("one_euro_filter", {})
        self._filter = OneEuroFilter2D(
            min_cutoff = oecfg.get("min_cutoff", 1.0),
            beta       = oecfg.get("beta",       0.05),
            d_cutoff   = oecfg.get("d_cutoff",   1.0)
        )

        # Pipeline components
        self._extractor   = FeatureExtractor(config)
        self._classifier  = GestureClassifier(config)
        self._state_machine = StateMachine(config)

        # FPS tracking
        self._fps_counter = 0
        self._fps_timer   = time.time()
        self._current_fps = 0.0

    def run(self):
        self._log.info("Processor thread started")

        while not self._stop.is_set():
            # Wait for a frame (blocks until available)
            try:
                frame = self._frame_q.get(timeout=1.0)
            except Empty:
                continue

            self._process_frame(frame)

        self._hands.close()
        self._log.info("Processor thread stopped")

    # ─────────────────────────────────────────────────────────
    # Core processing pipeline
    # ─────────────────────────────────────────────────────────

    def _process_frame(self, frame: np.ndarray):
        now = time.time()

        # Convert BGR → RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False

        result = self._hands.process(rgb)

        hand_present  = (result.multi_hand_landmarks is not None)
        landmarks     = None
        feature_vec   = None
        gesture       = "NONE"
        smooth_palm   = (0.5, 0.5)

        if hand_present:
            landmarks = result.multi_hand_landmarks[0]

            # Apply One Euro Filter to palm coordinates
            from utils.geometry import palm_center
            raw_px, raw_py, _ = palm_center(landmarks)
            smooth_px, smooth_py = self._filter(raw_px, raw_py, now)
            smooth_palm = (smooth_px, smooth_py)

            # Extract features
            feature_vec = self._extractor.extract(landmarks)

            # Apply smoothed coordinates back to feature vector
            feature_vec.palm_x = smooth_px
            feature_vec.palm_y = smooth_py

            # Classify gesture
            gesture = self._classifier.classify(feature_vec)
        else:
            # Hand lost — reset filters
            self._filter.reset()
            self._extractor.reset()
            self._classifier.reset()

        # Run state machine
        command, payload = self._state_machine.update(
            gesture       = gesture,
            feature_vector= feature_vec,
            hand_present  = hand_present
        )

        # Push command to executor
        if command != "NONE":
            try:
                self._command_q.put_nowait((command, payload))
            except Exception:
                pass  # executor busy — skip this command

        # Push HUD data (always, even if no command)
        hud_data = {
            "frame":        frame,
            "landmarks":    landmarks,
            "gesture":      gesture,
            "state":        self._state_machine.state,
            "ok_progress":  self._state_machine.ok_hold_progress,
            "smooth_palm":  smooth_palm,
            "hand_present": hand_present,
            "fps":          self._current_fps,
            "volume":       payload.get("volume_level", None)
        }
        try:
            # HUD always gets latest — drop old if behind
            try:
                self._hud_q.get_nowait()
            except Exception:
                pass
            self._hud_q.put_nowait(hud_data)
        except Exception:
            pass

        # Update FPS counter
        self._fps_counter += 1
        if now - self._fps_timer >= 1.0:
            self._current_fps = self._fps_counter / (now - self._fps_timer)
            self._fps_counter = 0
            self._fps_timer   = now
