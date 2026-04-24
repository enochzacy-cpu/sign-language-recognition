import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import time
import os

# Use the default webcam (usually built-in) with DirectShow backend
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("❌ Unable to access the webcam. Make sure it’s not being used by another app.")
    exit()

detector = HandDetector(maxHands=1)
offset = 20
imgSize = 300
counter = 0
auto_capture = False
capture_interval = 0.5
last_capture_time = 0

folder = r"C:\sign recognistion\Data\thank"
os.makedirs(folder, exist_ok=True)

# Warm-up time
time.sleep(2)

while True:
    current_time = time.time()
    success, img = cap.read()
    if not success:
        print("⚠️ Failed to capture frame from webcam.")
        continue

    img = cv2.flip(img, 1)
    imgOutput = img.copy()

    hands, img = detector.findHands(img, flipType=False)

    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']
        x1, y1 = max(0, x - offset), max(0, y - offset)
        x2, y2 = min(img.shape[1], x + w + offset), min(img.shape[0], y + h + offset)
        imgCrop = img[y1:y2, x1:x2]

        if imgCrop.size == 0:
            print("⚠️ Hand too close to the edge. Please adjust your position.")
            continue

        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
        aspectRatio = h / w

        try:
            if aspectRatio > 1:
                k = imgSize / h
                wCal = math.ceil(k * w)
                imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                wGap = math.ceil((imgSize - wCal) / 2)
                imgWhite[:, wGap:wCal + wGap] = imgResize
            else:
                k = imgSize / w
                hCal = math.ceil(k * h)
                imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                hGap = math.ceil((imgSize - hCal) / 2)
                imgWhite[hGap:hCal + hGap, :] = imgResize

            cv2.imshow('Hand Crop', imgCrop)
            cv2.imshow('Standardized Image', imgWhite)

            cv2.rectangle(imgOutput, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(imgOutput, f"Images Collected: {counter}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if auto_capture and (current_time - last_capture_time) > capture_interval:
                counter += 1
                filename = os.path.join(folder, f"Image_{time.strftime('%Y%m%d_%H%M%S')}_{counter}.jpg")
                cv2.imwrite(filename, imgWhite)
                print(f"✅ SAVED: {filename}")
                last_capture_time = current_time

        except Exception as e:
            print(f"❗ Processing error: {str(e)}")
            continue

    cv2.imshow("Live Feed", imgOutput)
    key = cv2.waitKey(1)

    if key == ord('s'):
        auto_capture = True
        print("📸 Automatic capture started. Press 'q' to stop.")

    elif key == ord('q'):
        auto_capture = False
        print(f"🛑 Capture stopped. Total images saved: {counter}")
        break

cap.release()
cv2.destroyAllWindows()
