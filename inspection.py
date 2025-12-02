import cv2
import pandas as pd

VIDEO_PATH = r"D:\Work\Python\Insurance\archive\Datasets\user_data\home_inspection.mp4"
OUTPUT_CSV = r"data/home_inspection_object_data.csv"

cap = cv2.VideoCapture(VIDEO_PATH)

rows = []
frame_idx = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_idx += 1

    h, w = frame.shape[:2]

    # TODO: run your detector here, e.g. yolo_model(frame) -> list of (x1,y1,x2,y2,class_id,score)
    detections = []  # replace with real detections

    for (x1, y1, x2, y2, cls_id, score) in detections:
        # normalise to 0–1 as per your example
        y = y1 / h
        x = x1 / w
        bottom = y2 / h
        right = x2 / w
        class_str = "person"  # or map(cls_id) to label string

        rows.append({
            "frame": frame_idx,
            "y": y,
            "x": x,
            "bottom": bottom,
            "right": right,
            "class": cls_id,
            "class_str": class_str,
            "score": score,
        })

cap.release()

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_CSV, index=False)
