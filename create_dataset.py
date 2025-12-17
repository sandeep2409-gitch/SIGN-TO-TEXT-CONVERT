import os
import cv2
import pickle
import mediapipe as mp

DATA_DIR = './data'

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)

data = []
labels = []

for label in os.listdir(DATA_DIR):
    class_dir = os.path.join(DATA_DIR, label)
    if not os.path.isdir(class_dir):
        continue

    for img_name in os.listdir(class_dir):
        img_path = os.path.join(class_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = hands.process(img_rgb)

        if not results.multi_hand_landmarks:
            continue

        hand = results.multi_hand_landmarks[0]

        x_vals = []
        y_vals = []

        for lm in hand.landmark:
            x_vals.append(lm.x)
            y_vals.append(lm.y)

        feature = []
        for lm in hand.landmark:
            feature.append(lm.x - min(x_vals))
            feature.append(lm.y - min(y_vals))

        if len(feature) == 42:
            data.append(feature)
            labels.append(int(label))

hands.close()

with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)