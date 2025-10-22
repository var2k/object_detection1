import cv2

def draw_boxes(frame, results, class_names):
    """
    Draw bounding boxes and labels on the frame.
    :param frame: Image frame from the video or image.
    :param results: Detection results from YOLO or model.
    :param class_names: List of class labels.
    :return: Frame with boxes drawn.
    """
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        label = f"{class_names[cls]} {conf:.2f}"

        # Draw rectangle and label
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame
