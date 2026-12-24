
import cv2
import mediapipe as mp
import numpy as np
import time

# Eye landmark indices
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# Initial experimental threshold.
# We will calibrate this later using labelled data.
EAR_THRESHOLD = 0.20

# Eye closure duration for experimental warning
DROWSINESS_SECONDS = 2.0


def calculate_ear(landmarks, indices, width, height):
    points = []

    for index in indices:
        landmark = landmarks[index]
        points.append([
            landmark.x * width,
            landmark.y * height
        ])

    points = np.array(points)

    vertical_1 = np.linalg.norm(points[1] - points[5])
    vertical_2 = np.linalg.norm(points[2] - points[4])
    horizontal = np.linalg.norm(points[0] - points[3])

    if horizontal == 0:
        return 0.0

    return (vertical_1 + vertical_2) / (2 * horizontal)


# MediaPipe configuration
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

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot access webcam.")
    raise SystemExit

# State variables
closed_start = None
blink_count = 0
was_closed = False
previous_timestamp = 0

print("Drowsiness detection started. Press Q to quit.")

with FaceLandmarker.create_from_options(options) as landmarker:

    while True:

        ret, frame = cap.read()

        if not ret:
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

        status = "NO FACE"
        color = (0, 0, 255)

        if result.face_landmarks:

            landmarks = result.face_landmarks[0]

            left_ear = calculate_ear(
                landmarks, LEFT_EYE, width, height
            )

            right_ear = calculate_ear(
                landmarks, RIGHT_EYE, width, height
            )

            ear = (left_ear + right_ear) / 2

            current_time = time.monotonic()

            if ear < EAR_THRESHOLD:

                if closed_start is None:
                    closed_start = current_time

                if not was_closed:
                    was_closed = True

                closed_duration = current_time - closed_start

                if closed_duration >= DROWSINESS_SECONDS:
                    status = "DROWSINESS WARNING!"
                    color = (0, 0, 255)
                else:
                    status = "EYES CLOSED"
                    color = (0, 165, 255)

            else:

                if was_closed and closed_start is not None:
                    duration = current_time - closed_start

                    # Count a blink only if closure was brief
                    if duration < DROWSINESS_SECONDS:
                        blink_count += 1

                closed_start = None
                was_closed = False

                status = "EYES OPEN"
                color = (0, 255, 0)

            cv2.putText(
                frame,
                f"EAR: {ear:.3f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

        else:
            closed_start = None
            was_closed = False

        cv2.putText(
            frame,
            f"Status: {status}",
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        cv2.putText(
            frame,
            f"Blink Count: {blink_count}",
            (20, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv2.imshow("Driver Drowsiness Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()

print("Total blinks detected:", blink_count)
