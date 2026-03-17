"""
enroll_face.py — First-run face enrollment for PlutoDrone Face Recognition
Captures N sample frames, picks the best (sharpest + most centred),
extracts the 128-d encoding, and saves it to known_faces/<your_name>/
"""

import cv2
import face_recognition
import numpy as np
import os
import time
import pickle

# ─── Config ───────────────────────────────────────────────────────────────────
DRONE_STREAM = "udp://192.168.4.1:8888"  # change to 0 for local webcam
KNOWN_FACES_DIR = "known_faces"
SAMPLES_NEEDED = 5          # capture 5 clean frames per person
COUNTDOWN_SECS = 3          # countdown before capture starts

# ─── Sharpness metric (Laplacian variance — higher = sharper) ─────────────────


def sharpness(gray_face: np.ndarray) -> float:
    return cv2.Laplacian(gray_face, cv2.CV_64F).var()

# ─── Centredness metric (how close face centre is to frame centre) ─────────────


def centredness(face_loc, frame_w, frame_h) -> float:
    top, right, bottom, left = face_loc
    face_cx = (left + right) / 2
    face_cy = (top + bottom) / 2
    dist = np.hypot(face_cx - frame_w / 2, face_cy - frame_h / 2)
    return 1.0 / (1.0 + dist)   # higher = more centred

# ─── Main enrollment flow ──────────────────────────────────────────────────────


def enroll():
    name = input("Enter your name (no spaces, e.g. Aditya): ").strip()
    if not name:
        print("[ERROR] Name cannot be empty.")
        return

    save_dir = os.path.join(KNOWN_FACES_DIR, name)
    os.makedirs(save_dir, exist_ok=True)

    # Choose source: drone stream or webcam
    src = input("Use drone camera? [y/N]: ").strip().lower()
    stream_src = DRONE_STREAM if src == "y" else 0

    cap = cv2.VideoCapture(stream_src)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open stream: {stream_src}")
        return

    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"\n[INFO] Stream open at {fw}×{fh}")
    print("[INFO] Position your face in the green box, then press SPACE to start capture.\n")

    # ── Phase 1: Live preview with a guide box ─────────────────────────────────
    guide_x1 = fw // 4
    guide_y1 = fh // 4
    guide_x2 = 3 * fw // 4
    guide_y2 = 3 * fh // 4

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        preview = frame.copy()
        cv2.rectangle(preview, (guide_x1, guide_y1),
                      (guide_x2, guide_y2), (0, 220, 60), 2)
        cv2.putText(preview, "Align face in box — press SPACE to enroll",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 60), 2)
        cv2.imshow("Enrollment — Preview", preview)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):
            break
        if key == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            return

    # ── Phase 2: Countdown ─────────────────────────────────────────────────────
    for i in range(COUNTDOWN_SECS, 0, -1):
        ret, frame = cap.read()
        if not ret:
            continue
        cv2.putText(frame, str(i), (fw // 2 - 30, fh // 2 + 20),
                    cv2.FONT_HERSHEY_DUPLEX, 4, (0, 220, 255), 6)
        cv2.imshow("Enrollment — Preview", frame)
        cv2.waitKey(1000)

    # ── Phase 3: Capture loop — collect best SAMPLES_NEEDED frames ────────────
    print(
        f"[INFO] Capturing {SAMPLES_NEEDED} clean face samples — hold still...")
    candidates = []   # list of (score, frame, encoding, face_loc)
    attempts = 0
    MAX_TRIES = 60

    while len(candidates) < SAMPLES_NEEDED and attempts < MAX_TRIES:
        ret, frame = cap.read()
        if not ret:
            attempts += 1
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        locs = face_recognition.face_locations(rgb, model="hog")
        encs = face_recognition.face_encodings(rgb, locs)

        if not locs:
            attempts += 1
            cv2.putText(frame, "No face detected...",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("Enrollment — Capturing", frame)
            cv2.waitKey(1)
            continue

        # Pick the largest / most central face in the frame
        top, right, bottom, left = locs[0]
        enc = encs[0]

        # Quality score = sharpness × centredness
        gray_face = cv2.cvtColor(
            frame[top:bottom, left:right], cv2.COLOR_BGR2GRAY)
        score = sharpness(gray_face) * centredness(locs[0], fw, fh)

        candidates.append((score, frame.copy(), enc, locs[0]))
        attempts += 1

        # Visual feedback
        progress = int((len(candidates) / SAMPLES_NEEDED)
                       * (guide_x2 - guide_x1))
        cv2.rectangle(frame, (guide_x1, guide_y1),
                      (guide_x2, guide_y2), (0, 220, 60), 2)
        cv2.rectangle(frame, (guide_x1, guide_y2 + 8),
                      (guide_x1 + progress, guide_y2 + 20),
                      (0, 220, 60), -1)
        cv2.putText(frame, f"Captured {len(candidates)}/{SAMPLES_NEEDED}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 60), 2)
        cv2.imshow("Enrollment — Capturing", frame)
        cv2.waitKey(100)    # small delay between captures

    cap.release()
    cv2.destroyAllWindows()

    if len(candidates) < SAMPLES_NEEDED:
        print(f"[ERROR] Only got {len(candidates)}/{SAMPLES_NEEDED} samples. "
              "Improve lighting and try again.")
        return

    # ── Phase 4: Pick the single best frame & save ────────────────────────────
    candidates.sort(key=lambda x: x[0], reverse=True)
    best_score, best_frame, best_enc, best_loc = candidates[0]

    top, right, bottom, left = best_loc
    img_path = os.path.join(save_dir, f"{name}.jpg")
    cv2.imwrite(img_path, best_frame)
    print(
        f"[SAVE] Best frame saved  → {img_path}  (quality score: {best_score:.1f})")

    # ── Phase 5: Save pre-computed encoding as .pkl (speeds up startup) ───────
    enc_path = os.path.join(save_dir, f"{name}.pkl")
    with open(enc_path, "wb") as f:
        pickle.dump({"name": name, "encoding": best_enc}, f)
    print(f"[SAVE] Encoding saved    → {enc_path}")

    print(f"\n✓ Enrollment complete for '{name}'.")
    print("  Run face_tracking_drone.py to start tracking.\n")


if __name__ == "__main__":
    enroll()
