import cv2
import mediapipe as mp

# Initialize MediaPipe hands and drawing utilities
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Set up the webcam
cap = cv2.VideoCapture(0)
print("Starting the camera... Press 'q' to exit.")

# Use 'with' for proper memory management and resource release
with mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
) as hands:

    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("Cannot access the camera. Ignoring empty camera frame.")
            break

        # Flip the image horizontally for a selfie-view display
        image = cv2.flip(image, 1)
        
        # Convert BGR image (OpenCV default) to RGB (MediaPipe requirement)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Process the image and detect hands
        results = hands.process(image_rgb)

        # Draw hand landmarks and connections if hands are detected
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Customize the color of landmarks and connections
                mp_draw.draw_landmarks(
                    image, 
                    hand_landmarks, 
                    mp_hands.HAND_CONNECTIONS,
                    mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4), # Landmark color (Green)
                    mp_draw.DrawingSpec(color=(255, 0, 0), thickness=2) # Connection color (Blue)
                )

        # Display the final result
        cv2.imshow('Hand Tracking', image)

        # Exit the loop when 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Release the camera and close all windows safely
cap.release()
cv2.destroyAllWindows()