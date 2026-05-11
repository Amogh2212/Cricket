import cv2

# 0 = default webcam. Try 1 or 2 if you have multiple cameras.
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam. Check your camera index.")
    exit()

print("Webcam opened successfully.")
print(f"Resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))} x "
      f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
print(f"FPS: {cap.get(cv2.CAP_PROP_FPS)}")
print("Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("ERROR: Failed to read frame.")
        break

    # Mirror the frame so it feels like a selfie camera
    frame = cv2.flip(frame, 1)

    # Show a basic label
    cv2.putText(frame, "Webcam Test — Press Q to quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2)

    cv2.imshow("Webcam Test", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Camera released.")
