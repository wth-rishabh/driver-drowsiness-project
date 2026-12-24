
import time
import cv2
import mediapipe as mp
import numpy as np
import winsound
import threading


# Eye landmark indexes from MediaPipe Face Landmarker
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# Detection settings
CALIBRATION_SECONDS = 10
DROWSINESS_SECONDS = 2.0


class DrowsinessDetector:

    def __init__(self):

        # Calibration
        self.calibration_values = []
        self.calibration_start = time.monotonic()
        self.threshold = None

        # Eye closure tracking
        self.closed_start = None
        self.was_closed = False
        self.alert_triggered = False

        # Statistics
        self.blink_count = 0
        self.warning_count = 0
        self.ear = None
        self.ear_values = []

        # Status
        self.status = "CALIBRATING"

        # Alarm thread controls
        self.alert_event = False
        self.alert_stop_event = threading.Event()
        self.alert_thread = None

        # MediaPipe timestamp
        self.previous_timestamp = 0

        # Load MediaPipe Face Landmarker model
        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path="models/face_landmarker.task"
            ),
            running_mode=VisionRunningMode.VIDEO,
            num_faces=1
        )

        self.landmarker = FaceLandmarker.create_from_options(options)

    # -----------------------------------------
    # Calculate distance between two landmarks
    # -----------------------------------------

    @staticmethod
    def distance(point1, point2):

        return np.linalg.norm(
            np.array(point1) - np.array(point2)
        )

    # -----------------------------------------
    # Calculate Eye Aspect Ratio
    # -----------------------------------------

    def calculate_ear(self, landmarks, eye_indices):

        points = []

        for index in eye_indices:

            point = landmarks[index]

            points.append([
                point.x,
                point.y
            ])

        vertical_1 = self.distance(points[1], points[5])
        vertical_2 = self.distance(points[2], points[4])

        horizontal = self.distance(points[0], points[3])

        if horizontal == 0:
            return 0.0

        ear = (
            vertical_1 + vertical_2
        ) / (2.0 * horizontal)

        return float(ear)

    # -----------------------------------------
    # Repeated alarm for up to 10 seconds
    # -----------------------------------------

    def play_repeated_alarm(self):

        end_time = time.monotonic() + 10

        while (
            time.monotonic() < end_time
            and not self.alert_stop_event.is_set()
        ):

            winsound.Beep(1000, 500)

            # Wait 0.3 seconds between beeps.
            # This also allows the alarm to stop immediately.
            if self.alert_stop_event.wait(0.3):
                break

    # -----------------------------------------
    # Process camera frame
    # -----------------------------------------

    def process_frame(self, frame):

        self.alert_event = False

        # Convert BGR image to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # MediaPipe requires increasing timestamps
        timestamp = time.monotonic_ns() // 1_000_000

        if timestamp <= self.previous_timestamp:
            timestamp = self.previous_timestamp + 1

        self.previous_timestamp = timestamp

        # Detect face landmarks
        result = self.landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        # -------------------------------------
        # Face detected
        # -------------------------------------

        if result.face_landmarks:

            landmarks = result.face_landmarks[0]

            # Calculate EAR for both eyes
            left_ear = self.calculate_ear(
                landmarks,
                LEFT_EYE
            )

            right_ear = self.calculate_ear(
                landmarks,
                RIGHT_EYE
            )

            # Average EAR
            self.ear = (left_ear + right_ear) / 2.0

            self.ear_values.append(self.ear)

            # ---------------------------------
            # Personal calibration
            # ---------------------------------

            if self.threshold is None:

                self.calibration_values.append(self.ear)

                elapsed = (
                    time.monotonic() - self.calibration_start
                )

                if elapsed >= CALIBRATION_SECONDS:

                    if len(self.calibration_values) >= 10:

                        open_eye_level = np.percentile(
                            self.calibration_values,
                            75
                        )

                        self.threshold = (
                            0.75 * open_eye_level
                        )

                        self.status = "EYES OPEN"

                    else:

                        self.status = "CALIBRATION FAILED"

                else:

                    self.status = "CALIBRATING"

            # ---------------------------------
            # Eye closure detection
            # ---------------------------------

            else:

                if self.ear < self.threshold:

                    # Eye closure has started
                    if self.closed_start is None:

                        self.closed_start = time.monotonic()
                        self.was_closed = True

                    closed_duration = (
                        time.monotonic() - self.closed_start
                    )

                    # Drowsiness warning after 2 seconds
                    if closed_duration >= DROWSINESS_SECONDS:

                        self.status = "DROWSINESS WARNING"

                        # Trigger warning only once
                        # during the same eye-closure event
                        if not self.alert_triggered:

                            self.alert_event = True
                            self.alert_triggered = True

                            self.warning_count += 1

                    else:

                        self.status = "EYES CLOSED"

                else:

                    # Eyes have reopened
                    if self.closed_start is not None:

                        closed_duration = (
                            time.monotonic() - self.closed_start
                        )

                        # Count short closures as blinks
                        if closed_duration < DROWSINESS_SECONDS:

                            self.blink_count += 1

                    # Reset eye closure tracking
                    self.closed_start = None
                    self.was_closed = False
                    self.alert_triggered = False

                    # Stop alarm when eyes reopen
                    self.alert_stop_event.set()

                    self.status = "EYES OPEN"

        # -------------------------------------
        # No face detected
        # -------------------------------------

        else:

            self.status = "NO FACE"

            self.ear = None
            self.closed_start = None
            self.was_closed = False
            self.alert_triggered = False

            # Stop alarm when face disappears
            self.alert_stop_event.set()

        # -------------------------------------
        # Start alarm outside face-detection
        # condition so it works correctly
        # -------------------------------------

        if self.alert_event:

            if (
                self.alert_thread is None
                or not self.alert_thread.is_alive()
            ):

                self.alert_stop_event.clear()

                self.alert_thread = threading.Thread(
                    target=self.play_repeated_alarm,
                    daemon=True
                )

                self.alert_thread.start()

        # -------------------------------------
        # Display information on camera frame
        # -------------------------------------

        if self.ear is not None:

            cv2.putText(
                frame,
                f"EAR: {self.ear:.3f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

        cv2.putText(
            frame,
            f"Status: {self.status}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255)
            if self.status == "DROWSINESS WARNING"
            else (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Blinks: {self.blink_count}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        return frame

    # -----------------------------------------
    # Get detection statistics
    # -----------------------------------------

    def get_stats(self):

        average_ear = (
            float(np.mean(self.ear_values))
            if self.ear_values
            else 0.0
        )

        calibration_progress = min(
            100,
            int(
                (
                    time.monotonic() - self.calibration_start
                ) / CALIBRATION_SECONDS * 100
            )
        )

        if self.threshold is not None:
            calibration_progress = 100

        return {
            "ear": self.ear,
            "blink_count": self.blink_count,
            "warning_count": self.warning_count,
            "average_ear": average_ear,
            "status": self.status,
            "threshold": self.threshold,
            "calibration_progress": calibration_progress
        }

    # -----------------------------------------
    # Close detector safely
    # -----------------------------------------

    def close(self):

        # Stop alarm
        self.alert_stop_event.set()

        # Wait briefly for alarm thread to finish
        if (
            self.alert_thread is not None
            and self.alert_thread.is_alive()
        ):

            self.alert_thread.join(timeout=1.0)

        # Close MediaPipe
        self.landmarker.close()
