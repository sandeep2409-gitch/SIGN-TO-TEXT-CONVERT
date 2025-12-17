import cv2
import pickle
import mediapipe as mp
import numpy as np

with open('model.p', 'rb') as f:
    model = pickle.load(f)['model']

labels_dict = {0: 'A', 1: 'B', 2: 'L'}

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    exit()

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        continue

    H, W, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]

        mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_styles.get_default_hand_landmarks_style(),
            mp_styles.get_default_hand_connections_style()
        )

        feature = []
        x_vals = []
        y_vals = []

        for lm in hand_landmarks.landmark:
            x_vals.append(lm.x)
            y_vals.append(lm.y)

        for lm in hand_landmarks.landmark:
            feature.append(lm.x - min(x_vals))
            feature.append(lm.y - min(y_vals))

        if len(feature) == model.n_features_in_:
            pred = model.predict(np.array([feature], dtype=np.float32))[0]
            letter = labels_dict.get(pred, '')

            x1 = int(min(x_vals) * W) - 20
            y1 = int(min(y_vals) * H) - 20

            cv2.putText(
                frame,
                letter,
                (x1, y1),
                cv2.FONT_HERSHEY_SIMPLEX,
                3,
                (0, 255, 0),
                5,
                cv2.LINE_AA
            )

    cv2.imshow('SIGN2LETTER CONVERSION', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()