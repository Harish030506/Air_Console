import cv2

for i in range(5):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"Camera found at device_id: {i}")
        cap.release()
    else:
        print(f"No camera at device_id: {i}")