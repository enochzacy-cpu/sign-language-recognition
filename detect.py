import cv2
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier
import numpy as np
import math

# Use the default webcam (usually index 0)
cap = cv2.VideoCapture(0)

# Initialize hand detector and classifier
detector = HandDetector(maxHands=1)
classifier = Classifier(r"C:\Users\Enoch Paul\OneDrive\Documents\modules\keras_model.h5",r"C:\Users\Enoch Paul\OneDrive\Documents\modules\labels.txt")

offset = 20
imgSize = 300
labels = ["fine", "hello", "how are you", "I don't know", "I love you", "no", "thank you", "where are you", "why", "yeah"]

try:
    while True:
        success, img = cap.read()
        if not success:
            print("Failed to get frame from webcam. Try a different camera index.")
            continue

        imgOutput = img.copy()
        hands, img = detector.findHands(img)

        if hands:
            hand = hands[0]
            x, y, w, h = hand['bbox']

            # Clamp coordinates to avoid out-of-bounds errors
            x1 = max(0, x - offset)
            y1 = max(0, y - offset)
            x2 = min(img.shape[1], x + w + offset)
            y2 = min(img.shape[0], y + h + offset)

            imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
            imgCrop = img[y1:y2, x1:x2]

            if imgCrop.size == 0:
                print("Hand crop failed. Adjust hand position.")
                continue

            aspectRatio = h / w

            if aspectRatio > 1:
                k = imgSize / h
                wCal = math.ceil(k * w)
                imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                wGap = math.ceil((imgSize - wCal) / 2)
                imgWhite[:, wGap:wGap + wCal] = imgResize
            else:
                k = imgSize / w
                hCal = math.ceil(k * h)
                imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                hGap = math.ceil((imgSize - hCal) / 2)
                imgWhite[hGap:hGap + hCal, :] = imgResize

            prediction, index = classifier.getPrediction(imgWhite, draw=False)

            if 0 <= index < len(labels):
                label = labels[index]
                (text_width, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_COMPLEX, 2, 2)
                cv2.rectangle(imgOutput, (x1, y1 - 70), (x1 + text_width + 20, y1 + 10), (0, 255, 0), cv2.FILLED)
                cv2.putText(imgOutput, label, (x1 + 10, y1 - 20), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 0, 0), 2)

            cv2.rectangle(imgOutput, (x1, y1), (x2, y2), (0, 255, 0), 4)

        cv2.imshow('Gesture Recognition', imgOutput)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
