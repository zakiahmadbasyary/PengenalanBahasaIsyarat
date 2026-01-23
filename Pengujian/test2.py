from ultralytics import YOLO
import cv2
import time

# Load model
model = YOLO("../modeling/nano/epoch50/weights/best.pt")

cap = cv2.VideoCapture(1)
if not cap.isOpened():
    print("Error: Kamera tidak terdeteksi!")
    exit()

prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    curr_time = time.time()

    # Inferensi
    results = model(frame, verbose=False)
    r = results[0]

    # Jika ada deteksi
    if r.boxes is not None and len(r.boxes) > 0:
        boxes = r.boxes

        # Ambil confidence tertinggi
        best_idx = boxes.conf.argmax()
        box = boxes.xyxy[best_idx].cpu().numpy()
        conf = boxes.conf[best_idx].item()
        cls = int(boxes.cls[best_idx].item())

        x1, y1, x2, y2 = map(int, box)
        label = f"{model.names[cls]} {conf:.2f}"

        # Gambar 1 bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(
            frame,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    # Hitung FPS
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time

    cv2.putText(
        frame,
        f"FPS: {fps:.2f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("YOLOv11 Realtime (1 Bounding Box)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
