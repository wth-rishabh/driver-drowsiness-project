
import cv2
import mediapipe as mp
import numpy as np
import time

# MediaPipe setup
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

# Six landmark points for each eye
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]


def calculate_ear(landmarks, eye_indices, width, height):
    points = []

    for index in eye_indices:
        landmark = landmarks[index]
        x = int(landmark.x * width)
        y = int(landmark.y * height)
        points.append((x, y))

    points = np.array(points, dtype=np.float64)

    # Vertical distances
    vertical_1 = np.linalg.norm(points[1] - points[5])
    vertical_2 = np.linalg.norm(points[2] - points[4])

    # Horizontal distance
    horizontal = np.linalg.norm(points[0] - points[3])

    if horizontal == 0:
        return 0.0

    ear = (vertical_1 + vertical_2) / (2.0 * horizontal)

    return ear


# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not access webcam.")
    raise SystemExit

print("EAR detection started. Press Q to quit.")

with FaceLandmarker.create_from_options(options) as landmarker:

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Camera frame not received.")
            break

        height, width, _ = frame.shape

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Monotonically increasing timestamp for VIDEO mode
        timestamp_ms = time.monotonic_ns() // 1_000_000

        result = landmarker.detect_for_video(
            mp_image, timestamp_ms
        )

        if result.face_landmarks:
            landmarks = result.face_landmarks[0]

            left_ear = calculate_ear(
                landmarks, LEFT_EYE, width, height
            )

            right_ear = calculate_ear(
                landmarks, RIGHT_EYE, width, height
            )

            average_ear = (left_ear + right_ear) / 2

            # Draw eye landmark points
            for eye_indices in [LEFT_EYE, RIGHT_EYE]:
                eye_points = []

                for index in eye_indices:
                    x = int(landmarks[index].x * width)
                    y = int(landmarks[index].y * height)

                    eye_points.append([x, y])
                    cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)

                cv2.polylines(
                    frame,
                    [np.array(eye_points, dtype=np.int32)],
                    True,
                    (255, 0, 0),
                    1
                )

            cv2.putText(
                frame,
                f"Left EAR: {left_ear:.3f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Right EAR: {right_ear:.3f}",
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Average EAR: {average_ear:.3f}",
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

        else:
            cv2.putText(
                frame,
                "No Face Detected",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

        cv2.imshow("Driver Drowsiness - EAR Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
