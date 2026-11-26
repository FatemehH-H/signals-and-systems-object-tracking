import cv2
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# === Create the KCF Tracker ===
if hasattr(cv2, 'TrackerKCF_create'):
    tracker = cv2.TrackerKCF_create()
else:
    tracker = cv2.legacy.TrackerKCF_create()  # For OpenCV >= 4.5

# === Load video ===
video = cv2.VideoCapture(str(PROJECT_ROOT / "video" / "car1.mp4"))
if not video.isOpened():
    print("Error: Could not open video.")
    exit()

ret, frame = video.read()
if not ret:
    print("Error: Could not read frame.")
    exit()

bbox = cv2.selectROI("Select Object", frame, False)
cv2.destroyWindow("Select Object")

tracker.init(frame, bbox)

# === FPS tracking variables ===
frame_count = 0
total_time = 0

while True:
    start_time = time.time()

    ret, frame = video.read()
    if not ret:
        break

    success, bbox = tracker.update(frame)

    if success:
        x, y, w, h = [int(v) for v in bbox]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    else:
        cv2.putText(frame, "Tracking failure", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

    # === Calculate FPS ===
    end_time = time.time()
    fps = 1 / (end_time - start_time)
    total_time += (end_time - start_time)
    frame_count += 1

    cv2.putText(frame, f"FPS (KCF): {fps:.2f}", (20, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 0, 0), 2)

    cv2.imshow("KCF Tracker", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# === Cleanup ===
video.release()
cv2.destroyAllWindows()

# === Print Average FPS ===
if frame_count > 0:
    avg_fps = frame_count / total_time
    print(f"\nAverage FPS for KCF: {avg_fps:.2f}")
else:
    print("No frames processed.")
