import cv2
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# === Create MOSSE Tracker ===
if hasattr(cv2, 'legacy'):
    tracker = cv2.legacy.TrackerMOSSE_create()
else:
    tracker = cv2.TrackerMOSSE_create()

# === Load video ===
cap = cv2.VideoCapture(str(PROJECT_ROOT / "video" / "car1.mp4"))
ret, frame = cap.read()
if not ret:
    print("Failed to read video")
    exit()

# === Select ROI and initialize tracker ===
bbox = cv2.selectROI("Frame", frame, False)
cv2.destroyWindow("Frame")
tracker.init(frame, bbox)

# === FPS tracking variables ===
frame_count = 0
total_time = 0

while True:
    start_time = time.time()

    ret, frame = cap.read()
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

    cv2.putText(frame, f"FPS (MOSSE): {fps:.2f}", (20, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 0, 0), 2)

    cv2.imshow("MOSSE Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# === Cleanup ===
cap.release()
cv2.destroyAllWindows()

# === Print average FPS ===
if frame_count > 0:
    avg_fps = frame_count / total_time
    print(f"\nAverage FPS for MOSSE: {avg_fps:.2f}")
else:
    print("No frames processed.")
