
import cv2

# Open the default webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not access webcam.")
else:
    print("Webcam connected successfully!")
    print("Press Q to close the camera window.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to capture frame.")
            break

        cv2.imshow("Webcam Test", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
