import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import time
import os
import cv2

for i in range(5):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"Camera index {i} is available.")
        cap.release()
    else:
        print(f"Camera index {i} not available.")

