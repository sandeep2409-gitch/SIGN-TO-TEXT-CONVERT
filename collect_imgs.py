import os
import cv2
import time

DATA_DIR = './data'
CLASSES = 3
SAMPLES_PER_CLASS = 200

os.makedirs(DATA_DIR, exist_ok=True)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    exit()

for label in range(CLASSES):
    class_dir = os.path.join(DATA_DIR, str(label))
    os.makedirs(class_dir, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        cv2.putText(frame, 'FOR STARTING THE COLLECTION OF THE DATA PRESS Q', (50, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        cv2.imshow('collect', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    count = 0
    while count < SAMPLES_PER_CLASS:
        ret, frame = cap.read()
        if not ret:
            continue
        cv2.imwrite(f'{class_dir}/{count}.jpg', frame)
        cv2.imshow('collect', frame)
        cv2.waitKey(1)
        count += 1
        time.sleep(0.05)

cap.release()
cv2.destroyAllWindows()