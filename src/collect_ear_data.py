
import cv2
import mediapipe as mp
import numpy as np
import csv
import time
from pathlib import Path
from datetime import datetime

# --------------------------------
# Configuration
# --------------------------------

DURATION = 60  # seconds

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

OUTPUT_DIR = Path("data/processed/ear_calibration")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

filename = (
    "ear_session_"
    + datetime.now().strftime("%Y%m%d_%H%M%S")
    + ".csv"
)

OUTPUT_FILE = OUTPUT_DIR / filename

# --------------------------------
# EAR calculation
# --------------------------------

def calculate_ear(landmarks, indices, width, height):

    points = []

    for index in indices:
        landmark = landmarks[index]

        x = landmark.x * width
        y = landmark.y * height

        points.append((x, y))

    points = np.array(points)

    vertical_1 = np.linalg.norm(points[1] - points[5])
    vertical_2 = np.linalg.norm(points[2] - points[4])

    horizontal = np.linalg.norm(points[0] - points[3])

    if horizontal == 0:
        return 0.0

    return (vertical_1 + vertical_2) / (2 * horizontal)


# --------------------------------
# MediaPipe setup
# --------------------------------

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path="models/face_landmarker.task"
    ),
    running_mode=RunningMode.VIDEO,
    num_faces=1
)

# --------------------------------
# Webcam
# --------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Webcam unavailable.")
    raise SystemExit

records = []

start_time = time.perf_counter()
previous_timestamp = 0

print("\nEAR DATA COLLECTION STARTED")
print("Duration: 60 seconds")
print("Look naturally at the camera and blink normally.")
print("Press Q to stop early.\n")

with FaceLandmarker.create_from_options(options) as landmarker:

    while True:

        elapsed = time.perf_counter() - start_time

        if elapsed >= DURATION:
            break

        ret, frame = cap.read()

        if not ret:
            print("Camera frame error.")
            break

        height, width, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = max(
            previous_timestamp + 1,
            time.monotonic_ns() // 1_000_000
        )
        previous_timestamp = timestamp

        result = landmarker.detect_for_video(
            mp_image, timestamp
        )

        left_ear = np.nan
        right_ear = np.nan
        average_ear = np.nan
        face_detected = 0

        if result.face_landmarks:

            landmarks = result.face_landmarks[0]

            left_ear = calculate_ear(
                landmarks, LEFT_EYE, width, height
            )

            right_ear = calculate_ear(
                landmarks, RIGHT_EYE, width, height
            )

            average_ear = (left_ear + right_ear) / 2

            face_detected = 1

            cv2.putText(
                frame,
                f"EAR: {average_ear:.3f}",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

        records.append({
            "elapsed_seconds": round(elapsed, 4),
            "left_ear": left_ear,
            "right_ear": right_ear,
            "average_ear": average_ear,
            "face_detected": face_detected
        })

        remaining = max(0, DURATION - int(elapsed))

        cv2.putText(
            frame,
            f"Time remaining: {remaining}s",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv2.imshow("Personal EAR Calibration", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Collection stopped early.")
            break

cap.release()
cv2.destroyAllWindows()

# --------------------------------
# Save CSV
# --------------------------------

if records:

    with open(OUTPUT_FILE, "w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "elapsed_seconds",
                "left_ear",
                "right_ear",
                "average_ear",
                "face_detected"
            ]
        )

        writer.writeheader()
        writer.writerows(records)

    valid_ears = [
        row["average_ear"]
        for row in records
        if not np.isnan(row["average_ear"])
    ]

    print("\nCOLLECTION COMPLETED")
    print("Total frames:", len(records))
    print("Valid face frames:", len(valid_ears))
    print("Saved file:", OUTPUT_FILE)

    if valid_ears:
        print("Mean EAR:", round(np.mean(valid_ears), 4))
        print("Minimum EAR:", round(np.min(valid_ears), 4))
        print("Maximum EAR:", round(np.max(valid_ears), 4))

else:
    print("No data collected.")
