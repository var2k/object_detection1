# object_detection.py
# Author: Shanmukha Vardhan
# Description: Real-time Object Detection using YOLOv8 and OpenCV with confidence filtering

from ultralytics import YOLO
import cv2
import os
from datetime import datetime

# --- 1. Load YOLOv8 model ---
model_path = "models/yolov8n.pt"  # Path to your YOLOv8 model
model = YOLO(model_path)

# --- 2. Create outputs directory ---
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

# --- 3. Initialize webcam ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("✅ Object Detection started... Press 'q' to quit.")

frame_count = 0
detected_objects_cumulative = set()  # Keep all objects detected so far
CONFIDENCE_THRESHOLD = 0.5  # Only consider predictions above 50% confidence

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Failed to capture frame. Exiting...")
        break

    # --- 4. Run YOLO prediction ---
    results = model(frame, verbose=False)

    detected_objects_frame = set()

    for result in results:
        boxes = result.boxes
        scores = boxes.conf
        classes = boxes.cls

        for i, box in enumerate(boxes.xyxy):
            conf = float(scores[i])
            cls_id = int(classes[i])
            obj_name = result.names[cls_id]

            # --- Filter by confidence ---
            if conf < CONFIDENCE_THRESHOLD:
                continue

            # Draw bounding box and label
            x1, y1, x2, y2 = map(int, box)
            label = f"{obj_name} {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            detected_objects_frame.add(obj_name)

    # --- 5. Print only new objects ---
    new_objects = detected_objects_frame - detected_objects_cumulative
    for obj in new_objects:
        print(f"Detected: {obj}")
    detected_objects_cumulative.update(new_objects)

    # --- 6. Show annotated frame ---
    cv2.imshow("Object Detection", frame)

    # --- 7. Save every 30 frames ---
    if frame_count % 30 == 0:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"detected_{timestamp}.jpg")
        cv2.imwrite(output_path, frame)

    frame_count += 1

    # --- 8. Exit on 'q' ---
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- 9. Release resources ---
cap.release()
cv2.destroyAllWindows()
print("🛑 Detection stopped. Results saved in 'outputs/' folder.")
