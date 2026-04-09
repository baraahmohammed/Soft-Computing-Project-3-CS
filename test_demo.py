import cv2
import mediapipe as mp
import os

# 1. Initialize MediaPipe Hands and Drawing utilities
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# 2. Set the directory for the TEST images
# Path updated to your new project location
TEST_DIR = r"C:\softcomputing project\project\asl_alphabet_test\asl_alphabet_test"

print("--- Starting Demonstration for Professor ---")
print(f"Loading test images from: {TEST_DIR}")
print("Press 'q' to close the window.")

# 3. Initialize MediaPipe Hands for static image mode
with mp_hands.Hands(
    static_image_mode=True, 
    max_num_hands=1, 
    min_detection_confidence=0.5
) as hands:
    
    # Check if the directory exists
    if not os.path.exists(TEST_DIR):
        print(f"Error: Could not find the directory {TEST_DIR}")
    else:
        # 4. Iterate through all images in the test directory
        for img_name in os.listdir(TEST_DIR):
            img_path = os.path.join(TEST_DIR, img_name)
            
            # Read the image
            img = cv2.imread(img_path)
            if img is None: 
                continue
                
            # Resize image for better visibility during presentation
            img = cv2.resize(img, (400, 400))
            
            # Convert BGR (OpenCV default) to RGB (MediaPipe requirement)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Process the image to detect hand landmarks
            results = hands.process(img_rgb)
            
            # 5. Draw landmarks and connections if a hand is detected
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_draw.draw_landmarks(
                        img, 
                        hand_landmarks, 
                        mp_hands.HAND_CONNECTIONS,
                        mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4), # Landmark color (Green)
                        mp_draw.DrawingSpec(color=(255, 0, 0), thickness=2) # Connection color (Red)
                    )
            
            # 6. Extract the letter from the filename and display it on the screen
            # Example: "A_test.jpg" becomes "A"
            letter = img_name.split('_')[0]
            cv2.putText(img, f"Letter: {letter}", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # 7. Display the result
            cv2.imshow('Project Demo - Landmark Extraction', img)
            
            # Wait for 1.5 seconds before moving to the next image
            # Press 'q' to exit the loop manually
            if cv2.waitKey(1500) & 0xFF == ord('q'):
                break

# Close all display windows safely
cv2.destroyAllWindows()
print("--- Demo Finished ---")