from ultralytics import YOLO
import sys

try:
    model = YOLO('/home/jetson/antidrone_yubin/drone_yolov8s.pt')
    print("Classes:", model.names)
    print("Exporting to TensorRT for speed...")
    model.export(format='engine', dynamic=False, half=True, workspace=2)
except Exception as e:
    print("Error:", e)
