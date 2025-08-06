import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLO

# DeepSORT algorithm for tracking (Kalman filter combined with appearance feature vectors)
deepSort = DeepSort()

# it needs an object detection algorithm (YOLO v11)
yolo = YOLO('yolo11n.pt')

cap = cv2.VideoCapture('football_video.mp4')

while cap.isOpened():
    ret, frame = cap.read()

    # if the frame is not valid or it is the end of the video
    if not ret:
        break

    results = yolo(frame)
    detections = []

    # bounding boxes in the actual frame
    boxes = results[0].boxes

    # object detection (YOLO) and pre-processing
    for box in boxes:
        confidence = float(box.conf[0])

        # filter out objects with low confidence
        if confidence < 0.6:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        class_label = int(box.cls[0])
        detections.append([[x1, y1, x2-x1, y2-y1], confidence, class_label])

    # DeepSORT
    tracks = deepSort.update_tracks(detections, frame=frame)

    # draw the tracking boxes and track IDs on the frame
    for track in tracks:
        x, y, w, h = track.to_tlwh()
        # id is the same for consecutive frames in the video for the same object
        track_id = track.track_id

        # draw rectangle and track ID
        cv2.rectangle(frame, (int(x), int(y)), (int(x+w), int(y+h)), (0, 255, 0), 2)
        cv2.putText(frame, f"ID: {track_id}", (int(x), int(y)-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # draw the frame itself
        cv2.imshow("DeepSORT", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


cap.release()
cv2.destroyAllWindows()