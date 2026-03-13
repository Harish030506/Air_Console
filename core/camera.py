# core/camera.py
# ─────────────────────────────────────────────────────────────
#  Thread A — Camera capture
#  Only job: grab frames from webcam and push to queue
#  Never waits on anything except the camera itself
# ─────────────────────────────────────────────────────────────

import cv2
import sys
import threading
from queue import Queue, Full
from utils.logger import get_logger


class CameraThread(threading.Thread):
    """
    Dedicated camera capture thread.
    Runs at max camera FPS, drops frames if processor is busy.
    Queue size = 1 → processor always gets the LATEST frame.
    """

    def __init__(self, frame_queue: Queue, stop_event: threading.Event,
                 config: dict):
        super().__init__(name="Thread-Camera", daemon=True)

        ccfg = config.get("camera", {})
        self._device_id = ccfg.get("device_id", 0)
        self._width     = ccfg.get("width",     640)
        self._height    = ccfg.get("height",    480)
        self._fps       = ccfg.get("fps",        30)

        self._queue      = frame_queue
        self._stop_event = stop_event
        self._log        = get_logger()

        self._cap: cv2.VideoCapture = None
        self.initialized: bool = False

    def run(self):
        """Main camera loop — runs until stop_event is set."""
        # On Windows, MSMF backend takes ~7 seconds to open camera.
        # CAP_DSHOW is almost instant (<1s).
        if sys.platform == "win32":
            self._cap = cv2.VideoCapture(self._device_id, cv2.CAP_DSHOW)
        else:
            self._cap = cv2.VideoCapture(self._device_id)

        if not self._cap.isOpened():
            self._log.error(f"Cannot open camera device {self._device_id}")
            return

        # Set camera properties
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        self._cap.set(cv2.CAP_PROP_FPS,          self._fps)

        self.initialized = True
        self._log.info(f"Camera opened: {self._width}x{self._height} @ {self._fps}fps")

        while not self._stop_event.is_set():
            success, frame = self._cap.read()

            if not success:
                self._log.warn("Camera read failed — retrying")
                continue

            # Flip horizontally for natural mirror-mode feel
            frame = cv2.flip(frame, 1)

            # Non-blocking put — drop old frame if queue is full
            # This ensures processor always gets the freshest frame
            try:
                self._queue.put_nowait(frame)
            except Full:
                # Queue full means processor is still working on last frame
                # Discard this frame — next one will be ready soon
                pass

        self._release()

    def _release(self):
        if self._cap and self._cap.isOpened():
            self._cap.release()
            self._log.info("Camera released")
