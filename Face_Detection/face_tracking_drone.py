"""
Self Study 1 — Face Recognition Using Drone
Hardware : PlutoDrone Primus X
Author   : DRonnavigation Dev Team
Requires : plutopilot, opencv-python, face_recognition, numpy, imutils
"""

import cv2
import face_recognition
import numpy as np
import time
import datetime
import os
from plutopilot import Pluto

# ─── Configuration ────────────────────────────────────────────────────────────
DRONE_IP = "192.168.4.1"
STREAM_URL = f"udp://{DRONE_IP}:8888"   # Primus X MJPEG stream port
FRAME_W, FRAME_H = 640, 480
CENTER_X = FRAME_W // 2
CENTER_H = FRAME_H // 2

RC_NEUTRAL = 1500
RC_DEADBAND = 20          # pixels — ignore tiny offsets
KP_YAW = 0.15        # PID proportional gain for yaw
KP_THROTTLE = 0.20        # PID proportional gain for altitude
HOVER_THROTTLE = 1560        # tune per battery charge

KNOWN_FACES_DIR = "known_faces"   # folder: <name>/<name>.jpg
LOG_DIR = "logs"

# ─── Load known face encodings ────────────────────────────────────────────────


def load_known_faces(directory: str):
    encodings, names = [], []
    for person in os.listdir(directory):
        img_path = os.path.join(directory, person, f"{person}.jpg")
        if not os.path.exists(img_path):
            continue
        img = face_recognition.load_image_file(img_path)
        enc = face_recognition.face_encodings(img)
        if enc:
            encodings.append(enc[0])
            names.append(person)
            print(f"[DB] Loaded face: {person}")
    return encodings, names

# ─── PID Controller (single axis, proportional-only for this demo) ─────────────


class PIDController:
    def __init__(self, kp, ki=0.0, kd=0.0, output_min=1200, output_max=1800):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.integral = 0.0
        self.prev_err = 0.0
        self.out_min = output_min
        self.out_max = output_max

    def compute(self, error: float, dt: float) -> int:
        self.integral += error * dt
        derivative = (error - self.prev_err) / max(dt, 1e-6)
        output = RC_NEUTRAL + self.kp * error \
            + self.ki * self.integral \
            + self.kd * derivative
        self.prev_err = error
        return int(np.clip(output, self.out_min, self.out_max))

# ─── Event Logger ─────────────────────────────────────────────────────────────


def log_event(frame, name: str):
    os.makedirs(LOG_DIR, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    fn = os.path.join(LOG_DIR, f"{name}_{ts}.jpg")
    cv2.imwrite(fn, frame)
    print(f"[LOG] Recognised '{name}' — saved to {fn}")

# ─── Main Loop ────────────────────────────────────────────────────────────────


def main():
    os.makedirs(LOG_DIR, exist_ok=True)

    # Load face DB
    known_encs, known_names = load_known_faces(KNOWN_FACES_DIR)
    if not known_encs:
        print("[WARN] No known faces loaded — running in detection-only mode")

    # Open video stream
    cap = cv2.VideoCapture(STREAM_URL)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open stream: {STREAM_URL}")

    # Connect drone
    drone = Pluto()
    drone.connect(DRONE_IP)
    print("[DRONE] Connected")

    # PID axes
    pid_yaw = PIDController(kp=KP_YAW,      output_min=1300, output_max=1700)
    pid_throttle = PIDController(
        kp=KP_THROTTLE,  output_min=1400, output_max=1700)

    drone.arm()
    time.sleep(2)
    drone.takeoff()
    time.sleep(3)   # stabilise at hover

    prev_time = time.time()
    last_logged = {}    # name → timestamp, prevents log spam

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Frame drop")
                continue

            now = time.time()
            dt = now - prev_time
            prev_time = now

            # Downscale for faster recognition (process every 2nd frame)
            small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

            face_locs = face_recognition.face_locations(rgb,  model="hog")
            face_encs = face_recognition.face_encodings(rgb, face_locs)

            yaw_cmd = RC_NEUTRAL
            throttle_cmd = HOVER_THROTTLE

            for enc, (top, right, bottom, left) in zip(face_encs, face_locs):
                # Scale back to original frame coords
                top, right, bottom, left = top*2, right*2, bottom*2, left*2
                face_cx = (left + right) // 2
                face_cy = (top + bottom) // 2

                # ── Recognition ──
                label = "Unknown"
                if known_encs:
                    distances = face_recognition.face_distance(known_encs, enc)
                    best_idx = int(np.argmin(distances))
                    if distances[best_idx] < 0.50:   # tolerance threshold
                        label = known_names[best_idx]
                        # Log once per 10 s per person
                        if now - last_logged.get(label, 0) > 10:
                            log_event(frame.copy(), label)
                            last_logged[label] = now

                # ── PID commands ──
                err_x = face_cx - CENTER_X    # +ve → face is right → yaw right
                err_y = CENTER_H - face_cy    # +ve → face is high → descend

                if abs(err_x) > RC_DEADBAND:
                    yaw_cmd = pid_yaw.compute(err_x, dt)
                if abs(err_y) > RC_DEADBAND:
                    throttle_cmd = pid_throttle.compute(err_y, dt)

                # ── Draw overlay ──
                colour = (0, 255, 0) if label != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), colour, 2)
                cv2.putText(frame, label, (left, top - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
                cv2.circle(frame, (face_cx, face_cy), 4, (255, 255, 0), -1)

            # Send RC to drone
            drone.setRC(roll=RC_NEUTRAL, pitch=RC_NEUTRAL,
                        throttle=throttle_cmd, yaw=yaw_cmd)

            # Display
            cv2.putText(frame, f"Yaw:{yaw_cmd} Thr:{throttle_cmd}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow("PlutoDrone — Face Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("[INFO] Interrupted by user")
    finally:
        print("[INFO] Landing...")
        drone.land()
        time.sleep(3)
        drone.disarm()
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Session ended.")


if __name__ == "__main__":
    main()
