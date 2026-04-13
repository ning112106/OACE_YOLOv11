import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO
import cv2
import numpy as np
import os


# 推理参数官方详解链接：https://docs.ultralytics.com/modes/predict/#inference-sources:~:text=of%20Results%20objects-,Inference%20Arguments,-model.predict()


if __name__ == '__main__':

#跟踪
# Load an official or custom model
    model = YOLO("yolo11x.pt")  # Load an official Detect model

    # Perform tracking with the model

    results = model.track(source=r'/data/qjn/datasets/paper/paper/images',
                          imgsz=1024,
                          project='/data/qjn/datasets/paper/paper/detect',
                          name='exp',
                          save=True,
                          max_det=1000,
                          conf=0.85,
                          iou=1,
                          classes=[0], # 0:person  1:car  2:truck  3:bus  4:motorcycle  5:bicycle
                          show_labels=True,
                          show_conf=True,   #显示置信度  False/True
                          augment = True,
                          line_width=1
                          )

