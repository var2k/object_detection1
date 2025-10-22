# 🧠 Object Detection using YOLOv8

This project demonstrates real-time **Object Detection** using **YOLOv8 (You Only Look Once)** — a state-of-the-art deep learning model.
It can detect multiple objects from images or videos and draw bounding boxes around them.

---

## 📁 Project Structure

```
object_detection_project/
│
├── object_detection.py          # Main Python script
├── requirements.txt             # Required dependencies
├── README.md                    # Project documentation
│
├── data/                        # Input data
│   ├── sample1.jpg
│   ├── test_video.mp4
│
├── models/                      # Pre-trained YOLO model and class names
│   ├── yolov8n.pt
│   ├── coco.names
│
├── outputs/                     # Folder for saving detection results
│   ├── result1.jpg
│   ├── detected_video.mp4
│
└── utils/                       # Helper scripts
    ├── draw_boxes.py
    ├── preprocessing.py
```

---

## 🚀 How to Run the Project

### Step 1: Install Requirements

```bash
pip install -r requirements.txt
```

### Step 2: Run Object Detection

For **image detection**:

```bash
python object_detection.py --image data/sample1.jpg
```

For **video detection**:

```bash
python object_detection.py --video data/test_video.mp4
```

---

## 🧩 Features

* Real-time object detection with YOLOv8
* Works for both images and videos
* Automatically saves outputs in the `outputs/` folder
* Easy to extend or fine-tune using your own datasets

---

## 📦 Dependencies

* Python 3.10 or higher
* PyTorch
* Ultralytics YOLOv8
* OpenCV

---

## 🖼️ Example Output

**Input:** `sample1.jpg`
**Output:** `outputs/result1.jpg` — with detected objects and bounding boxes.

---

## 💡 Future Improvements

* Add webcam-based live detection
* Integrate object tracking
* Deploy as a web app using Flask or Streamlit

---

## 🧑‍💻 Author

**Shanmukha Vardhan**
B.Tech Artificial Intelligence & Data Science
Prathyusha Engineering College

GitHub: [var2k](https://github.com/var2k)
