# Real-Time Object Tracking in Football Video using YOLOv11 + DeepSORT

This project performs **real-time object tracking** in a football match video using the **YOLOv11** object detection model and the **DeepSORT** tracking algorithm. The goal is to identify and assign consistent track IDs to detected objects across video frames.

---

## Features

- Real-time object detection using [`ultralytics/YOLOv11`](https://github.com/ultralytics/ultralytics)
- Multi-object tracking using [DeepSORT](https://github.com/levan92/deep_sort_realtime)
- Video display with bounding boxes and persistent track IDs
- Adjustable confidence threshold for detection filtering

---

## Project Structure

```

.
├── football\_video.mp4         # Input video file (football match)
├── yolo11n.pt                 # YOLOv11 model weights
├── main.py                    # Main Python script for detection + tracking
└── README.md                  # Project documentation

````

---

## Installation

### 2. Create a Virtual Environment (Optional but Recommended)

```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install opencv-python ultralytics deep_sort_realtime
```

---

## Requirements

* Python 3.7+
* OpenCV
* ultralytics (YOLOv11)
* deep\_sort\_realtime

---

## How It Works

1. The **YOLOv11 model** detects objects in each frame of the video.
2. Detected objects are filtered using a confidence threshold (`0.6`).
3. **DeepSORT** assigns a unique `track_id` to each object and maintains consistency across frames.
4. Bounding boxes and IDs are drawn onto the video in real-time.

---

## How to Run

1. Download or place the YOLOv11 weights file (`yolo11n.pt`) in the working directory. You can use a small YOLO model like `yolo11n` for faster performance.
2. Ensure the video file (`football_video.mp4`) is present.
3. Run the main script:

```bash
python main.py
```

Press **`q`** to exit the video window early.

---

## Configuration

You can adjust the detection confidence threshold in the code:

```python
if confidence < 0.6:
    continue
```

To change the model, modify this line:

```python
yolo = YOLO('yolo11n.pt')
```

---

## Acknowledgments

* [Ultralytics YOLOv11](https://github.com/ultralytics/ultralytics)
* [Deep SORT Realtime](https://github.com/levan92/deep_sort_realtime)
