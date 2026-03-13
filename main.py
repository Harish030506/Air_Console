# main.py
# ─────────────────────────────────────────────────────────────
#  Intelligent Air-Console — Entry Point
#
#  Starts all 4 threads and manages clean shutdown.
#
#  Usage:
#    python main.py
#
#  Controls:
#    Q (in camera window) → quit
#    Ctrl+C (terminal)    → quit
#
#  Gesture to activate:
#    Hold OK sign (👌) for ~1.5 seconds to unlock
# ─────────────────────────────────────────────────────────────

import sys
import time
import threading
import yaml
from queue import Queue

from utils.logger import init_logger, get_logger
from core.camera    import CameraThread
from core.processor import ProcessorThread
from core.executor  import ExecutorThread
from core.hud       import HUDThread


def load_config(path: str = "config.yaml") -> dict:
    try:
        with open(path, "r") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"[WARN] config.yaml not found — using defaults")
        return {}
    except Exception as e:
        print(f"[ERROR] Failed to load config: {e}")
        return {}


def print_banner():
    banner = """
╔══════════════════════════════════════════════════════╗
║          INTELLIGENT AIR-CONSOLE  v1.0               ║
║──────────────────────────────────────────────────────║
║  Stack:  OpenCV · MediaPipe · One Euro Filter        ║
║          Rule-Based · PyAutoGUI · Pycaw              ║
║          4-Thread Architecture                       ║
║──────────────────────────────────────────────────────║
║  GESTURES                                            ║
║  👌 OK hold (1.5s)  →  Lock / Unlock                 ║
║  ☝  Index up        →  Cursor move                   ║
║  🤏 Single pinch    →  Left click                    ║
║  ✊ Fist + move     →  Scroll up/down                ║
║  🤏 Pinch + move    →  Volume ↑↓                     ║
║  🤏🤏 Double pinch  →  Next track                    ║
║  🖐 Open palm       →  Play / Pause                  ║
║  👈 Wrist flick     →  Previous track                ║
║──────────────────────────────────────────────────────║
║  Press Q in camera window or Ctrl+C to quit          ║
╚══════════════════════════════════════════════════════╝
    """
    print(banner)


def main():
    print_banner()

    # ── Load config ──────────────────────────────────────────
    config = load_config()
    log    = init_logger(config)
    log.info("Configuration loaded")

    # ── Shared queues (the conveyor belts between threads) ───
    #    maxsize=1 → always process freshest data
    frame_queue   = Queue(maxsize=1)   # Camera  → Processor
    command_queue = Queue(maxsize=10)  # Processor → Executor
    hud_queue     = Queue(maxsize=1)   # Processor → HUD

    # ── Shared stop event (emergency stop all threads) ───────
    stop_event = threading.Event()

    # ── Create threads ───────────────────────────────────────
    camera_thread    = CameraThread(frame_queue, stop_event, config)
    processor_thread = ProcessorThread(frame_queue, command_queue,
                                       hud_queue, stop_event, config)
    executor_thread  = ExecutorThread(command_queue, stop_event, config)
    hud_thread       = HUDThread(hud_queue, stop_event, config)

    # ── Start threads ────────────────────────────────────────
    log.info("Starting threads...")

    camera_thread.start()

    # Brief pause to let camera initialize before processing starts
    timeout = 10.0
    waited  = 0.0
    while not camera_thread.initialized and waited < timeout:
        time.sleep(0.1)
        waited += 0.1

    if not camera_thread.initialized:
        log.error("Camera failed to initialize. Check device_id in config.yaml")
        stop_event.set()
        sys.exit(1)

    processor_thread.start()
    executor_thread.start()
    hud_thread.start()

    log.info("All threads running.")
    print("\n[Air Console] System started. Hold OK sign to unlock.\n")

    # ── Main thread: just wait and handle Ctrl+C ─────────────
    try:
        while not stop_event.is_set():
            time.sleep(0.2)

            # Check if any critical thread died unexpectedly
            if not camera_thread.is_alive():
                log.error("Camera thread died — shutting down")
                stop_event.set()
            if not processor_thread.is_alive():
                log.error("Processor thread died — shutting down")
                stop_event.set()

    except KeyboardInterrupt:
        print("\n[Air Console] Ctrl+C received — shutting down...")

    # ── Clean shutdown ────────────────────────────────────────
    log.info("Stopping all threads...")
    stop_event.set()

    # Wait for threads to finish (with timeout)
    for t in [camera_thread, processor_thread, executor_thread, hud_thread]:
        t.join(timeout=2.0)

    print("[Air Console] Goodbye.\n")


if __name__ == "__main__":
    main()
