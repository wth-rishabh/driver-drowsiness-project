
import cv2
from src.detector import DrowsinessDetector

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot access webcam")
    raise SystemExit

detector = DrowsinessDetector()

print("Camera started. Press Q to quit.")

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Cannot read camera frame")
            break

        frame = detector.process_frame(frame)

        stats = detector.get_stats()

        print(
            f"\rStatus: {stats['status']} | "
            f"EAR: {stats['ear']} | "
            f"Blinks: {stats['blink_count']}",
            end=""
        )

        cv2.imshow("Detector Test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("\nDetector test ended.")
