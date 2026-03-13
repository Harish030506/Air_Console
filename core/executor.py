# core/executor.py
# ─────────────────────────────────────────────────────────────
#  Thread C — Command executor
#  Receives (command, payload) from processor
#  Routes to the correct controller
# ─────────────────────────────────────────────────────────────

import threading
from queue import Queue, Empty

from gestures.state_machine import Command
from controllers.mouse import MouseController
from controllers.scroll import ScrollController
from controllers.volume import VolumeController
from controllers.media import MediaController
from utils.logger import get_logger


class ExecutorThread(threading.Thread):
    """
    Dedicated execution thread — decoupled from processing.
    PyAutoGUI calls never block the perception pipeline.
    """

    def __init__(self, command_queue: Queue,
                 stop_event: threading.Event,
                 config: dict):
        super().__init__(name="Thread-Executor", daemon=True)

        self._queue = command_queue
        self._stop  = stop_event
        self._log   = get_logger()

        # Initialize all controllers
        self._mouse  = MouseController(config)
        self._scroll = ScrollController(config)
        self._volume = VolumeController(config)
        self._media  = MediaController()

        # State tracking
        self._last_command: str = Command.NONE

    def run(self):
        self._log.info("Executor thread started")

        while not self._stop.is_set():
            try:
                command, payload = self._queue.get(timeout=0.5)
            except Empty:
                continue

            self._execute(command, payload)

        self._log.info("Executor thread stopped")

    # ─────────────────────────────────────────────────────────
    # Command routing
    # ─────────────────────────────────────────────────────────

    def _execute(self, command: str, payload: dict):
        self._log.gesture(command, "")

        if command == Command.MOVE_CURSOR:
            self._mouse.move(
                norm_x = payload.get("x",     0.5),
                norm_y = payload.get("y",     0.5),
                speed  = payload.get("speed", 0.0)
            )

        elif command == Command.LEFT_CLICK:
            self._mouse.click()

        elif command == Command.SCROLL:
            self._scroll.scroll(
                velocity_y = payload.get("velocity_y", 0.0)
            )

        elif command == Command.VOLUME:
            self._volume.adjust(
                delta = payload.get("delta", 0.0)
            )

        elif command == Command.NEXT_TRACK:
            self._media.next_track()

        elif command == Command.PREV_TRACK:
            self._media.prev_track()

        elif command == Command.PLAY_PAUSE:
            self._media.play_pause()

        elif command == Command.SYSTEM_UNLOCK:
            self._log.info("System UNLOCKED")
            self._play_unlock_sound()

        elif command == Command.SYSTEM_LOCK:
            self._log.info("System LOCKED")
            self._mouse.reset()

        # Reset click state if we moved away from click command
        if command != Command.LEFT_CLICK:
            self._mouse.release_click()

        self._last_command = command

    def _play_unlock_sound(self):
        """Play audio ping on unlock."""
        try:
            import os
            sound_path = "assets/unlock.wav"
            if os.path.exists(sound_path):
                from playsound import playsound
                threading.Thread(
                    target=playsound,
                    args=(sound_path,),
                    daemon=True
                ).start()
        except Exception:
            pass  # Sound is optional — never crash for this

    @property
    def current_volume(self) -> float:
        return self._volume.current_volume
