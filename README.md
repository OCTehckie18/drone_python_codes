# 🚁 Face Recognition Using PlutoDrone Primus X

> Autonomous face detection and tracking using Python, OpenCV, and the PlutoDrone Primus X — built as part of **Self Study 1** at Christ University, DRonnavigation Lab.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Hardware Requirements](#hardware-requirements)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Tuning Parameters](#tuning-parameters)
- [Troubleshooting](#troubleshooting)
- [Safety Notes](#safety-notes)
- [License](#license)

---

## Overview

This project implements real-time face detection and recognition using a **PlutoDrone Primus X**. The drone streams live video over Wi-Fi to a ground PC, which runs face recognition and sends back flight correction commands to keep the detected face centred in frame.

**Key features:**

- First-run face enrollment via webcam or drone camera
- 128-dimensional face encoding with cosine distance matching
- PID-based yaw and throttle correction for face tracking
- Auto-logging of recognition events with timestamped screenshots
- Graceful landing on exit or exception

---

## Hardware Requirements

| Item         | Details                                    |
| ------------ | ------------------------------------------ |
| Drone        | PlutoDrone Primus X                        |
| Ground PC    | Windows 10/11, Python 3.11                 |
| Connection   | Wi-Fi (connect PC to `PLUTO-XXXX` network) |
| Drone IP     | `192.168.4.1`                              |
| Video Stream | `udp://192.168.4.1:8888`                   |

---

## Project Structure

```
├── enroll_face.py            # First-run face enrollment script
├── face_tracking_drone.py    # Main drone flight + recognition loop
├── requirements.txt          # Python dependencies
├── README.md
├── .gitignore
│
├── known_faces/              # Auto-created — gitignored
│   └── <YourName>/
│       ├── <YourName>.jpg
│       └── <YourName>.pkl
│
└── logs/                     # Auto-created — gitignored
    └── <Name>_YYYYMMDD_HHMMSS.jpg
```

---

## Setup & Installation

### Prerequisites

- Python 3.11 installed → [python.org](https://www.python.org/downloads/release/python-3119/)
- `git` installed → [git-scm.com](https://git-scm.com/)

---

### Step 1 — Clone the repository

```bash
git clone https://github.com/yourusername/yourrepo.git
cd yourrepo
```

---

### Step 2 — Create a virtual environment

```bash
py -3.11 -m venv drone_env
```

---

### Step 3 — Activate the virtual environment

```powershell
# PowerShell
drone_env\Scripts\Activate.ps1

# CMD
drone_env\Scripts\activate.bat
```

> If PowerShell blocks the script, run this first:
>
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

---

### Step 4 — Install dlib (manual wheel required)

`dlib` must be installed from a pre-built wheel on Windows. Download the `.whl` file from the link below and place it in the project folder:

```
https://github.com/z-mahmud22/Dlib_Windows_Python3.x/blob/main/dlib-19.24.1-cp311-cp311-win_amd64.whl
```

Then install it:

```powershell
pip install dlib-19.24.1-cp311-cp311-win_amd64.whl
```

---

### Step 5 — Install remaining dependencies

```powershell
pip install opencv-python face_recognition numpy imutils
pip install pypluto-christ
```

---

### Step 6 — Verify installation

```powershell
python -c "import dlib; print('dlib OK:', dlib.__version__)"
python -c "import face_recognition; print('face_recognition OK')"
python -c "import cv2; print('OpenCV OK:', cv2.__version__)"
```

---

## Usage

### First Run — Enroll Your Face

Run this **once per person** before flying:

```powershell
python enroll_face.py
```

Follow the prompts:

1. Enter your name (no spaces)
2. Choose drone camera (`y`) or webcam (`n`)
3. Align your face in the green guide box
4. Press `SPACE` to start capture
5. Hold still — 5 frames are captured and the best is saved

Enrolled data is saved to `known_faces/<YourName>/`.

---

### Every Flight — Launch the Drone

1. Connect your PC to the drone's Wi-Fi network (`PLUTO-XXXX`)
2. Place the drone on a flat open surface with at least 2 m clearance
3. Run:

```powershell
python face_tracking_drone.py
```

4. The drone will arm, take off, and begin tracking faces
5. Press `Q` in the OpenCV window to land safely

---

## How It Works

```
Ground PC                               PlutoDrone Primus X
────────────────────────────────────    ──────────────────────────────
1. OpenCV reads UDP video stream   ←──  720p camera streams MJPEG
2. Face locations detected (HOG)
3. 128-d encodings computed
4. Matched against known_faces DB
5. PID controller computes:
     yaw    = face_cx - frame_cx
     throttle = frame_cy - face_cy
6. PlutoPilot sends RC commands    ──→  Flight controller executes
7. Recognition events logged            Failsafe watchdog monitors
```

---

## Tuning Parameters

Edit these constants at the top of `face_tracking_drone.py`:

| Parameter        | Default | Description                             |
| ---------------- | ------- | --------------------------------------- |
| `KP_YAW`         | `0.15`  | Yaw tracking aggressiveness             |
| `KP_THROTTLE`    | `0.20`  | Vertical tracking aggressiveness        |
| `HOVER_THROTTLE` | `1560`  | Base throttle — tune per battery charge |
| `RC_DEADBAND`    | `20` px | Ignore face offsets smaller than this   |
| Face tolerance   | `0.50`  | Match threshold — lower is stricter     |

---

## Troubleshooting

| Problem                       | Fix                                                       |
| ----------------------------- | --------------------------------------------------------- |
| `Cannot open stream`          | Connect PC to `PLUTO-XXXX` Wi-Fi first                    |
| All faces show "Unknown"      | Re-enroll in better lighting; raise tolerance to `0.55`   |
| Drone wobbles during tracking | Reduce `KP_YAW` to `0.08`                                 |
| `dlib` install fails          | Use the pre-built `.whl` from Step 4                      |
| `Activate.ps1` blocked        | Run `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` |
| Stream lag > 500 ms           | Move closer to drone; reduce other Wi-Fi interference     |

---

## Safety Notes

- Always fly in an **open indoor space** with at least 2 m clearance on all sides
- Keep your hand near the keyboard — press `Q` to land immediately
- The drone has a built-in **failsafe** that triggers Return-to-Home on signal loss or low battery
- The Python script always calls `drone.land()` in the `finally` block — even on crashes or `Ctrl+C`
- Never fly over people or animals during testing

---

## Dependencies

| Package            | Purpose                             |
| ------------------ | ----------------------------------- |
| `pypluto-christ`   | Drone connection and flight control |
| `opencv-python`    | Video stream capture and display    |
| `face_recognition` | 128-d face encoding and matching    |
| `dlib`             | Underlying HOG face detector        |
| `numpy`            | Array math and PID calculations     |
| `imutils`          | Frame utilities                     |

---

## License

This project is for **educational purposes** as part of the DRonnavigation curriculum at Christ University.

---

_Built with 🚁 by DRonnavigation Lab — Christ University_
