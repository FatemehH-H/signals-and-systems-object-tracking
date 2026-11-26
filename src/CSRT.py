import cv2
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

tracker_factory = getattr(cv2, "TrackerCSRT_create", None)
if tracker_factory is None and hasattr(cv2, "legacy"):
    tracker_factory = getattr(cv2.legacy, "TrackerCSRT_create", None)
if tracker_factory is None:
    raise RuntimeError("CSRT tracker is unavailable. Install opencv-contrib-python.")
tracker = tracker_factory()
video = cv2.VideoCapture(str(PROJECT_ROOT / "video" / "input3.mp4")) 
success, frame = video.read()

if not success:
    print("Failed to load video")
    exit()

bbox = cv2.selectROI("Select Object", frame, False)
cv2.destroyWindow("Select Object")

tracker.init(frame, bbox)

# === Variables for FPS tracking ===
frame_count = 0
total_time = 0

while True:
    start_time = time.time()

    success, frame = video.read()
    if not success:
        break
    
    success, bbox = tracker.update(frame)
    
    if success:
        x, y, w, h = [int(v) for v in bbox]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
    else:
        cv2.putText(frame, "Tracking failed", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)

    # === Calculate and display FPS ===
    end_time = time.time()
    fps = 1 / (end_time - start_time)
    total_time += end_time - start_time
    frame_count += 1

    cv2.putText(frame, f"FPS (CSRT): {fps:.2f}", (20, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 0, 0), 2)

    cv2.imshow("CSRT Tracker", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video.release()
cv2.destroyAllWindows()

# === Print average FPS ===
if frame_count > 0:
    avg_fps = frame_count / total_time
    print(f"\nAverage FPS for CSRT: {avg_fps:.2f}")
else:
    print("No frames processed.")
