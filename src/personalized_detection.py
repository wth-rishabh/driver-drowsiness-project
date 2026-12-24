
import winsound
import cv2
import mediapipe as mp
import numpy as np
import time

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

CALIBRATION_SECONDS = 10
DROWSINESS_SECONDS = 2.0


def play_alert():
    winsound.Beep(1000, 500)


def calculate_ear(landmarks, indices, width, height):
    points = np.array([
        [landmarks[i].x * width, landmarks[i].y * height]
        for i in indices
    ])

    vertical_1 = np.linalg.norm(points[1] - points[5])
    vertical_2 = np.linalg.norm(points[2] - points[4])
    horizontal = np.linalg.norm(points[0] - points[3])

    if horizontal == 0:
        return 0.0

    return (vertical_1 + vertical_2) / (2 * horizontal)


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

calibration_values = []
calibration_start = time.monotonic()

threshold = None
closed_start = None
blink_count = 0
was_closed = False
alert_triggered = False
previous_timestamp = 0

print("Calibration started.")
print("Look naturally at the camera and blink normally.")

try:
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

            current_time = time.monotonic()
            status = "NO FACE"
            color = (0, 0, 255)
            ear = None

            if result.face_landmarks:
                landmarks = result.face_landmarks[0]

                left_ear = calculate_ear(
                    landmarks, LEFT_EYE, width, height
                )
                right_ear = calculate_ear(
                    landmarks, RIGHT_EYE, width, height
                )

                ear = (left_ear + right_ear) / 2

                if threshold is None:
                    calibration_values.append(ear)

                    elapsed = current_time - calibration_start
                    remaining = max(
                        0, CALIBRATION_SECONDS - elapsed
                    )

                    status = f"CALIBRATING: {remaining:.1f}s"
                    color = (255, 255, 0)

                    if elapsed >= CALIBRATION_SECONDS:
                        values = np.array(calibration_values)

                        open_eye_level = np.percentile(
                            values, 75
                        )

                        threshold = open_eye_level * 0.75

                        print("\nCalibration complete!")
                        print(
                            f"Collected frames: {len(values)}"
                        )
                        print(
                            f"Estimated open-eye EAR: "
                            f"{open_eye_level:.3f}"
                        )
                        print(
                            f"Personalized threshold: "
                            f"{threshold:.3f}"
                        )

                else:
                    if ear < threshold:

                        if closed_start is None:
                            closed_start = current_time

                        was_closed = True

                        duration = current_time - closed_start

                        if duration >= DROWSINESS_SECONDS:
                            status = "DROWSINESS WARNING!"
                            color = (0, 0, 255)

                            if not alert_triggered:
                                play_alert()
                                alert_triggered = True

                        else:
                            status = "EYES CLOSED"
                            color = (0, 165, 255)

                    else:
                        if was_closed and closed_start is not None:
                            duration = current_time - closed_start

                            if duration < DROWSINESS_SECONDS:
                                blink_count += 1

                        closed_start = None
                        was_closed = False
                        alert_triggered = False

                        status = "EYES OPEN"
                        color = (0, 255, 0)

            else:
                closed_start = None
                was_closed = False
                alert_triggered = False

            if ear is not None:
                cv2.putText(
                    frame, f"EAR: {ear:.3f}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, color, 2
                )

            if threshold is not None:
                cv2.putText(
                    frame, f"Threshold: {threshold:.3f}",
                    (20, 75), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 0), 2
                )

            cv2.putText(
                frame, f"Status: {status}",
                (20, 115), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, color, 2
            )

            cv2.putText(
                frame, f"Blink Count: {blink_count}",
                (20, 155), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (255, 255, 0), 2
            )

            cv2.imshow(
                "Personalized Drowsiness Detection", frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("Total blinks:", blink_count)
