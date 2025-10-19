import cv2
import mediapipe as mp
import pyautogui

# Initialize Mediapipe Hand Module
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Webcam Capture
cap = cv2.VideoCapture(0)

# Screen Dimensions
screen_width, screen_height = pyautogui.size()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the frame horizontally for natural interaction
    frame = cv2.flip(frame, 1)
    h, w, c = frame.shape

    # Convert the frame to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame with Mediapipe Hands
    result = hands.process(rgb_frame)

    # Detect hand landmarks
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Extract Index Finger Tip (Landmark 8) and Thumb Tip (Landmark 4)
            x_index = int(hand_landmarks.landmark[8].x * w)
            y_index = int(hand_landmarks.landmark[8].y * h)

            x_thumb = int(hand_landmarks.landmark[4].x * w)
            y_thumb = int(hand_landmarks.landmark[4].y * h)

            # Map the index finger tip to screen coordinates
            screen_x = int((hand_landmarks.landmark[8].x) * screen_width)
            screen_y = int((hand_landmarks.landmark[8].y) * screen_height)

            # Move the mouse pointer
            pyautogui.moveTo(screen_x, screen_y)

            # Check for "click" gesture (Thumb and Index finger close)
            distance = ((x_index - x_thumb) ** 2 + (y_index - y_thumb) ** 2) ** 0.5
            if distance < 30:  # Threshold for "click"
                pyautogui.click()

    # Display the frame
    cv2.imshow("Virtual Mouse", frame)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
