import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
import pyttsx3
import mediapipe as mp
import threading  # ضروري للنطق في الخلفية بدون تأخير

# --- 1. تعريف الطبقة المخصصة (Custom Layer) ---
class FuzzyLayer(layers.Layer):
    def __init__(self, output_dim, **kwargs):
        super(FuzzyLayer, self).__init__(**kwargs)
        self.output_dim = output_dim

    def build(self, input_shape):
        self.mu = self.add_weight(
            name='mu', shape=(input_shape[1], self.output_dim), 
            initializer='random_normal', trainable=True
        )
        self.sigma = self.add_weight(
            name='sigma', shape=(input_shape[1], self.output_dim), 
            initializer='ones', trainable=True
        )

    def call(self, x):
        x = tf.expand_dims(x, axis=-1)
        fuzzy_out = tf.exp(-0.5 * tf.square((x - self.mu) / self.sigma))
        return tf.reduce_mean(fuzzy_out, axis=1)

# --- 2. إعدادات التحكم بالاستقرار والنطق ---
STABLE_FRAMES_THRESHOLD = 12  # تم تقليله من 25 ليكون أسرع (نصف ثانية تقريباً)
stable_counter = 0
last_detected_char = None
already_spoken = False

# إعداد محرك الصوت
engine = pyttsx3.init()
engine.setProperty('rate', 160) 

# دالة للنطق في خلفية البرنامج (عشان الكاميرا ما تعلق)
def speak_async(text):
    def run():
        try:
            engine.say(text)
            engine.runAndWait()
        except:
            pass
    threading.Thread(target=run, daemon=True).start()

# --- 3. تحميل النموذج وتجهيز البيانات ---
try:
    model = tf.keras.models.load_model(
        'fuzzy_capsnet_model.h5', 
        custom_objects={'FuzzyLayer': FuzzyLayer}
    )
    print("--- Model Loaded Successfully ---")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

num_classes = model.output_shape[-1]
alphabet = [chr(i) for i in range(ord('A'), ord('Z') + 1)]
if num_classes <= len(alphabet):
    classes = alphabet[:num_classes]
else:
    classes = alphabet + [f"Sign_{i}" for i in range(len(alphabet), num_classes)]

# --- 4. إعداد MediaPipe ---
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)

# --- 5. تشغيل الكاميرا والحلقة الرئيسية ---
cap = cv2.VideoCapture(0)
print("Started Real-time Recognition... Press 'q' to exit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success: break

    frame = cv2.flip(frame, 1) 
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    current_frame_char = None

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # استخراج الـ 63 نقطة
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            
            # التنبؤ
            prediction = model.predict(np.array([landmarks]), verbose=0)
            class_id = np.argmax(prediction)
            confidence = np.max(prediction)

            if confidence > 0.85 and class_id < len(classes):
                current_frame_char = classes[class_id]
                cv2.putText(frame, f"Conf: {confidence*100:.1f}%", (10, 90), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    # --- منطق الاستقرار والنطق المطور ---
    if current_frame_char is not None:
        if current_frame_char == last_detected_char:
            stable_counter += 1
        else:
            # إذا تغير الحرف، صفر العداد واسمح بالنطق مجدداً
            stable_counter = 0
            already_spoken = False
    else:
        # إذا لم يتم رصد يد، صفر كل شيء
        stable_counter = 0
        already_spoken = False

    last_detected_char = current_frame_char

    # النطق عند الوصول لحد الاستقرار
    if stable_counter >= STABLE_FRAMES_THRESHOLD and not already_spoken:
        speak_async(current_frame_char)
        already_spoken = True
        # stable_counter = 0 # فك التعليق عن هذا السطر إذا أردت تكرار الحرف باستمرار

    # --- عرض النتائج على الشاشة ---
    # شريط التقدم (Progress Bar)
    if current_frame_char and not already_spoken:
        bar_width = int((stable_counter / STABLE_FRAMES_THRESHOLD) * 200)
        cv2.rectangle(frame, (10, 60), (10 + bar_width, 75), (0, 255, 0), -1)

    display_text = f"Character: {current_frame_char}" if current_frame_char else "Scanning Hand..."
    color = (0, 255, 0) if already_spoken else (0, 255, 255)
    
    cv2.putText(frame, display_text, (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.imshow('Fuzzy-CapsNet Sign Language Translator', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()