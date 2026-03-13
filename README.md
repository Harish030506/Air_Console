# 🖐 Intelligent Air-Console

Control your media, mouse, and volume with hand gestures — no ML training, no GPU, runs on any laptop.

---

## Tech Stack

| Layer | Tool |
|---|---|
| Camera | OpenCV |
| Hand Tracking | MediaPipe Hands |
| Smoothing | One Euro Filter |
| Gesture Logic | Rule-Based (pure geometry) |
| Mouse / Media | PyAutoGUI |
| Volume | Pycaw (Windows) |
| Architecture | 4-Thread Pipeline |

---

## Gesture Library

| Gesture | Action |
|---|---|
| 👌 OK sign (hold ~1.5 s) | Lock / Unlock system |
| ☝️ Index finger up | Move cursor |
| 🤏 Pinch | Left click |
| ✊ Fist + move up/down | Scroll |
| ✌️ Peace sign + move up/down | Volume control |
| 🤘 Rock sign | Left click |
| 🖐 Open palm (hold ~1 s) | Play / Pause |
| 👍 Thumbs Up | Next track |
| 👎 Thumbs Down | Previous track |
| 👈 Wrist flick left | Previous track |

> **Unlock first:** hold the OK sign for ~1.5 s until the HUD arc fills. All other gestures only work while unlocked.

---

## Setup

### 1. Prerequisites

- Python 3.9+  — [python.org](https://python.org)
- A webcam

### 2. Clone / Download

```
air_console/
├── main.py
├── config.yaml
├── requirements.txt
├── core/
├── gestures/
├── filters/
├── controllers/
├── utils/
└── assets/
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> Tip: use a virtual environment — `python -m venv .venv && .venv\Scripts\activate`

### 4. Run

```bash
python main.py
```

### 5. Quit

Press `Q` in the camera window, or `Ctrl+C` in terminal.

---

## Configuration

Edit `config.yaml` to tune behaviour without touching code:

```yaml
gesture:
  pinch_threshold: 0.06       # lower = harder to trigger pinch
  ok_hold_frames: 45          # frames to hold OK sign (~1.5 s at 30 fps)
  gesture_buffer_size: 8      # smoothing window (frames)
  gesture_confirm_frames: 3   # consecutive majority frames to confirm

mouse:
  smoothing: 0.15             # cursor smoothness (0 = frozen, 1 = raw)

scroll:
  sensitivity: 8

volume:
  sensitivity: 1.5
```

---

## Architecture

```
Thread A  Camera    → grabs frames from webcam
Thread B  Processor → MediaPipe + One Euro Filter + Classifier + State Machine
Thread C  Executor  → PyAutoGUI + Pycaw (executes commands)
Thread D  HUD       → OpenCV overlay (status arcs, labels)
```

Threads communicate via `Queue`. No shared state. No race conditions.

```
State Machine:
  🔴 LOCKED     — system sleeping, no commands execute
  🟡 TRANSITION — OK sign being held (HUD arc filling)
  🟢 ACTIVE     — all gestures live
```

Auto-locks after ~3 s without a detected hand.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Camera not opening | Change `device_id` in `config.yaml` (try 0, 1, 2) |
| Gestures not triggering | Good lighting; hand 30–60 cm from camera; tune `pinch_threshold` |
| Thumbs up/down too sensitive | Increase `thumbs_cooldown` (default 1.0 s) in `state_machine.py` |
| Cursor too shaky | Lower `beta` in `one_euro_filter` config (try 0.01) |
| False triggers | Increase `gesture_confirm_frames` (try 5) |
| Volume control not working | Pycaw is Windows-only; Mac/Linux fall back to keyboard keys |

---

## Platform Support

| Platform | Mouse | Scroll | Volume | Media |
|---|---|---|---|---|
| Windows | ✅ | ✅ | ✅ Pycaw | ✅ |
| macOS | ✅ | ✅ | ⚠️ Keys only | ✅ |
| Linux | ✅ | ✅ | ⚠️ Keys only | ✅ |
