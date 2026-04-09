import os
import cv2
import mediapipe as mp
import pandas as pd
import numpy as np

# 1. Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True, 
    max_num_hands=1, 
    min_detection_confidence=0.5
)

# 2. Set the Correct Paths
# This is the path to your TRAINING dataset
TRAIN_DIR = r"C:\softcomputing project\project\archive\asl_alphabet_train\asl_alphabet_train"
# The name of the output CSV file
OUTPUT_CSV = "landmarks.csv"

dataset = []
labels = []

print("--- Starting Feature Extraction for Database ---")
print(f"Looking for images in: {TRAIN_DIR}")

# 3. Check if the path exists before starting
if not os.path.exists(TRAIN_DIR):
    print(f"Error: The directory {TRAIN_DIR} was not found. Please check the path.")
else:
    # 4. Iterate through alphabet folders (A, B, C, etc.)
    for label in os.listdir(TRAIN_DIR):
        folder_path = os.path.join(TRAIN_DIR, label)
        
        # Skip if it's not a folder
        if not os.path.isdir(folder_path):
            continue
        
        print(f"Processing Letter: {label}...")
        
        # Process 500 images per class to keep the dataset balanced and fast
        image_count = 0
        for img_name in os.listdir(folder_path):
            if image_count >= 500: 
                break
                
            img_path = os.path.join(folder_path, img_name)
            image = cv2.imread(img_path)
            
            if image is None: 
                continue
                
            # Convert BGR to RGB for MediaPipe processing
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = hands.process(image_rgb)
            
            # If landmarks are found, extract the (x, y, z) coordinates
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    landmarks_flat = []
                    for lm in hand_landmarks.landmark:
                        # Collect all 21 points (x, y, z)
                        landmarks_flat.extend([lm.x, lm.y, lm.z])
                    
                    dataset.append(landmarks_flat)
                    labels.append(label)
                    image_count += 1

    # 5. Save the collected data to a CSV file
    if dataset:
        df = pd.DataFrame(dataset)
        df['label'] = labels
        df.to_csv(OUTPUT_CSV, index=False)
        print("\n--- Success! ---")
        print(f"Total images processed: {len(dataset)}")
        print(f"Extracted features saved to: {OUTPUT_CSV}")
    else:
        print("\n--- Failed ---")
        print("No landmarks were extracted. Check if the images are clear.")