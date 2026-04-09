import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import os

# --- 1. Load the Extracted Landmarks Dataset ---
# Ensure this file was created by your 'create_database.py' script
CSV_PATH = 'landmarks.csv'

if not os.path.exists(CSV_PATH):
    print(f"Error: '{CSV_PATH}' not found! Please run your data extraction script first.")
    exit()

print(f"--- Loading Dataset from {CSV_PATH} ---")
data = pd.read_csv(CSV_PATH)

# X contains the 63 coordinates (21 landmarks * x,y,z)
# y contains the letter labels (A, B, C, etc.)
X = data.iloc[:, :-1].values 
y = data.iloc[:, -1].values  

# Encode text labels into numbers (e.g., A -> 0, B -> 1)
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
num_classes = len(np.unique(y_encoded))

# Split data: 80% for training, 20% for testing/validation
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)

# --- 2. Define Custom Fuzzy Layer (Soft Computing Component) ---
class FuzzyLayer(layers.Layer):
    """
    This layer implements a Gaussian Membership Function to handle 
    uncertainty and noise in hand movement coordinates.
    """
    def __init__(self, output_dim, **kwargs):
        super(FuzzyLayer, self).__init__(**kwargs)
        self.output_dim = output_dim

    def build(self, input_shape):
        # Initialize Mean (mu) and Standard Deviation (sigma) as trainable weights
        self.mu = self.add_weight(
            name='mu', shape=(input_shape[1], self.output_dim), 
            initializer='random_normal', trainable=True
        )
        self.sigma = self.add_weight(
            name='sigma', shape=(input_shape[1], self.output_dim), 
            initializer='ones', trainable=True
        )

    def call(self, x):
        # Apply the Gaussian formula: exp( -0.5 * ((x - mu) / sigma)^2 )
        x = tf.expand_dims(x, axis=-1)
        fuzzy_out = tf.exp(-0.5 * tf.square((x - self.mu) / self.sigma))
        # Reduce dimensions to pass to the next layer
        return tf.reduce_mean(fuzzy_out, axis=1)

# --- 3. Build the Fuzzy-CapsNet Architecture ---
def build_fuzzy_capsnet(input_shape, num_classes):
    inputs = layers.Input(shape=input_shape)
    
    # Step A: Fuzzy Layer to process coordinate uncertainty
    fuzzy = FuzzyLayer(64)(inputs)
    
    # Step B: Primary Capsules 
    # Reshaping features into vectors to preserve spatial relationships
    primary_caps = layers.Reshape((8, 8))(fuzzy)
    primary_caps = layers.Conv1D(32, 3, activation='relu', padding='same')(primary_caps)
    
    # Step C: Fully Connected Output Layer (Decision Layer)
    flat = layers.Flatten()(primary_caps)
    outputs = layers.Dense(num_classes, activation='softmax')(flat)
    
    return models.Model(inputs, outputs)

# --- 4. Model Compilation and Training ---
model = build_fuzzy_capsnet((63,), num_classes)
model.compile(
    optimizer='adam', 
    loss='sparse_categorical_crossentropy', 
    metrics=['accuracy']
)

print(f"\n--- Starting Fuzzy-CapsNet Training ---")
print(f"Number of classes detected: {num_classes}")

# Training for 50 epochs. You can reduce this to 20 for a faster test.
history = model.fit(
    X_train, y_train, 
    epochs=50, 
    batch_size=32, 
    validation_data=(X_test, y_test)
)

# --- 5. Save the Trained Model ---
MODEL_NAME = 'fuzzy_capsnet_model.h5'
model.save(MODEL_NAME)

print(f"\n--- Training Complete! ---")
print(f"Model saved successfully as: {MODEL_NAME}")