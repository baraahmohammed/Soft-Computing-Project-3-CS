import os
import cv2
import mediapipe as mp
import csv

# 1. Initialize MediaPipe Hands for static images
mp_hands = mp.solutions.hands
# We set static_image_mode=True because we are processing a fixed dataset, not a live stream
hands = mp_hands.Hands(
    static_image_mode=True, 
    max_num_hands=1, 
    min_detection_confidence=0.5
)

# 2. Path Configuration
# Updated path to match your new project folder on C:
DATA_DIR = r'C:\softcomputing project\project\archive\asl_alphabet_train\asl_alphabet_train' 
CSV_FILE = 'hand_landmarks_dataset.csv'

# 3. Prepare the CSV Header
# The first column is the label (A, B, C...), followed by x, y, z for all 21 hand landmarks
header = ['label'] 
for i in range(21): 
    header.extend([f'x{i}', f'y{i}', f'z{i}'])

print("--- Starting Feature Extraction ---")
print(f"Dataset source: {DATA_DIR}")

# 4. Open CSV for writing
with open(CSV_FILE, mode='w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(header)

    # Check if directory exists
    if not os.path.exists(DATA_DIR):
        print(f"Error: Directory not found at {DATA_DIR}")
    else:
        # Iterate through each alphabet folder (A, B, C...)
        for dir_name in os.listdir(DATA_DIR):
            dir_path = os.path.join(DATA_DIR, dir_name)
            
            # Ensure we are only looking at directories
            if not os.path.isdir(dir_path):
                continue
                
            print(f"Currently processing: {dir_name}...")
            
            # Iterate through all images in the letter folder
            for img_name in os.listdir(dir_path):
                img_path = os.path.join(dir_path, img_name)
                
                # Load image using OpenCV
                img = cv2.imread(img_path)
                if img is None: 
                    continue
                
                # Convert BGR (OpenCV default) to RGB (MediaPipe requirement)
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Process the image and extract landmarks
                results = hands.process(img_rgb)
                
                # If a hand is detected, extract the coordinates
                if results.multi_hand_landmarks:
                    for hand_landmarks in results.multi_hand_landmarks:
                        row = [dir_name] # The label for this row
                        
                        # Flatten the 21 landmark points into the row list
                        for landmark in hand_landmarks.landmark:
                            row.extend([landmark.x, landmark.y, landmark.z])
                        
                        # Write the row to our CSV file
                        writer.writerow(row)

print("\n--- Process Finished Successfully! ---")
print(f"Data saved to: {CSV_FILE}")