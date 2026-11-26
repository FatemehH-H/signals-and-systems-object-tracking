# === Library Imports ===
import time
from pathlib import Path
from collections import deque
import cv2
import numpy as np
import torch
from torchvision import transforms, models
from torchvision.models import ResNet18_Weights

# === COCO objects ===
objects = {
    0: "background",
    1: "person",
    2: "bicycle",
    3: "automobile",
    4: "motorcycle",
    5: "airplane",
    6: "bus",
    7: "train",
    8: "truck",
    9: "boat",
    10: "traffic light",
    11: "fire hydrant",
    12: "stop sign",
    13: "parking meter",
    14: "bench",
    15: "bird",
    16: "cat",
    17: "dog",
    18: "horse",
    19: "sheep",
    20: "cow",
    21: "elephant",
    22: "bear",
    23: "zebra",
    24: "giraffe",
    25: "backpack",
    26: "umbrella",
    27: "handbag",
    28: "tie",
    29: "suitcase",
    30: "frisbee",
    31: "baseball bat",
    32: "snowboard",
    33: "sports ball",
    34: "kite",
    35: "skis",
    36: "baseball glove",
    37: "skateboard",
    38: "surfboard",
    39: "tennis racket",
    40: "bottle",
    41: "wine glass",
    42: "cup",
    43: "fork",
    44: "knife",
    45: "spoon",
    46: "bowl",
    47: "banana",
    48: "apple",
    49: "sandwich",
    50: "orange",
    51: "broccoli",
    52: "carrot",
    53: "hot dog",
    54: "pizza",
    55: "donut",
    56: "cake",
    57: "chair",
    58: "couch",
    59: "potted plant",
    60: "bed",
    61: "dining table",
    62: "toilet",
    63: "tv",
    64: "laptop",
    65: "mouse",
    66: "remote",
    67: "keyboard",
    68: "cell phone",
    69: "microwave",
    70: "oven",
    71: "toaster",
    72: "sink",
    73: "refrigerator",
    74: "book",
    75: "clock",
    76: "vase",
    77: "scissors",
    78: "teddy bear",
    79: "hair drier",
    80: "toothbrush"
}

def get_device():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

def build_feature_extractor():
    net = models.resnet18(weights=ResNet18_Weights.DEFAULT)
    net.fc = torch.nn.Identity()
    return net.eval()

# === Target Class Filter ===
target_labels = ["person","motorcycle"]  # <-- You can customize this list
target_class_ids = {k for k, v in objects.items() if v in target_labels}


# === Paths & Device Config ===
PROJECT_ROOT = Path(__file__).resolve().parents[1]
input_video = str(PROJECT_ROOT / "video" / "person3.mp4")
output_video = str(PROJECT_ROOT / "outputs" / "output_with_tracking.mp4")
exec_device = get_device()

# === Settings ===
settings = {
    "confidence": 0.40,
    "max_points": 3,
    "keypoint_refresh": 1,
    "skip_every": 500,
    "lifespan": 60,
    "similarity": 0.30,
    "hog_limit": 0.6,
    "deep_thresh": 0.85,
    "grid": (4, 4),
    "feature_limits": {
        "max": [4000, 3000],
        "min": [3, 3],
    }
}

# === Deep Feature Extractor ===

feature_net =  build_feature_extractor().to(exec_device)

to_pil = transforms.ToPILImage()
resize = transforms.Resize((192, 96))
to_tensor = transforms.ToTensor()
normalize = transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225])

def preprocess(img):
    return normalize(to_tensor(resize(to_pil(img))))


def get_deep_embedding(frame, bbox):
    x1, y1, x2, y2 = map(int, bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1] - 1, x2), min(frame.shape[0] - 1, y2)

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 16 or crop.shape[1] < 16:
        return None

    try:
        tensor_input = preprocess(crop).unsqueeze(0).to(exec_device)
        with torch.inference_mode():
            vec = feature_net(tensor_input).cpu().numpy().ravel()
        return vec / (np.linalg.norm(vec) + 1e-8)
    except Exception:
        return None

def cosine_similarity(vec_a, vec_b):
    if vec_a is None or vec_b is None or vec_a.shape != vec_b.shape:
        return 0.0
    return float(
        np.dot(vec_a, vec_b) /
        (np.linalg.norm(vec_a) * np.linalg.norm(vec_b) + 1e-8)
    )



# === HOG Descriptor ===
def extract_hog_descriptor(frame, bbox):
    x1, y1, x2, y2 = map(int, bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1] - 1, x2), min(frame.shape[0] - 1, y2)

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0 or roi.shape[0] < 16 or roi.shape[1] < 16:
        return None

    W, H = 64, 128
    gray_img = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    resized_patch = cv2.resize(gray_img, (W, H))

    hog_extractor = cv2.HOGDescriptor(
        _winSize=(W, H),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9
    )
    desc = hog_extractor.compute(resized_patch)
    return desc.flatten() if desc is not None else None

def hog_similarity(desc1, desc2):
    if desc1 is None or desc2 is None or len(desc1) != len(desc2):
        return 0.0
    d1 = desc1 / (np.linalg.norm(desc1) + 1e-8)
    d2 = desc2 / (np.linalg.norm(desc2) + 1e-8)
    return float(np.dot(d1, d2))


# === Color Histogram ===
def compute_color_hist(frame, bbox):
    x1, y1, x2, y2 = map(int, bbox)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1] - 1, x2), min(frame.shape[0] - 1, y2)

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0 or roi.shape[0] < 5 or roi.shape[1] < 5:
        return None

    hsv_img = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv_img], [0, 1, 2], None,
                        [8, 8, 8],
                        [0, 180, 0, 256, 0, 256])
    cv2.normalize(hist, hist)
    return hist.flatten()

def bhattacharyya_distance(hist_a, hist_b):
    if hist_a is None or hist_b is None:
        return 1.0
    return cv2.compareHist(hist_a.reshape(8, 8, 8),
                           hist_b.reshape(8, 8, 8),
                           cv2.HISTCMP_BHATTACHARYYA)


# === Keypoint Extraction ===
def sample_keypoints(gray_img, grid_shape, max_per_region, min_sep):
    h, w = gray_img.shape
    gh, gw = grid_shape
    keypoints = []

    for gy in range(gh):
        for gx in range(gw):
            x_start = gx * w // gw
            y_start = gy * h // gh
            roi = gray_img[y_start:(y_start + h // gh),
                           x_start:(x_start + w // gw)]
            pts = cv2.goodFeaturesToTrack(
                roi,
                maxCorners=max_per_region // (gh * gw),
                qualityLevel=0.05,
                minDistance=min_sep
            )
            if pts is not None:
                for [[px, py]] in pts:
                    keypoints.append([px + x_start, py + y_start])

    return np.array(keypoints, np.float32).reshape(-1, 1, 2) if keypoints else None


def validate_keypoints(new_pts, old_pts, move_thr=25, dist_thr=2.08, sigma_k=100):
    if len(new_pts) == 0 or len(old_pts) == 0:
        return np.zeros(0, dtype=bool)

    motion_mask = np.linalg.norm(new_pts - old_pts, axis=1) < move_thr

    dists = np.linalg.norm(new_pts - new_pts.mean(0), axis=1)
    spatial_mask = dists <= dist_thr * np.mean(np.delete(dists, 0))

    flow_mags = np.linalg.norm(new_pts - old_pts, axis=1)
    flow_mean, flow_std = flow_mags.mean(), flow_mags.std()
    stat_mask = (flow_mags >= flow_mean - sigma_k * flow_std) & (flow_mags <= flow_mean + sigma_k * flow_std)

    return motion_mask & spatial_mask & stat_mask

# === Kalman Filter Tracker for Bounding Boxes ===
class TrackKalman:
    _global_counter = 0  
    
    def __init__(self, init_box, init_hist, init_hog, init_deep):
        self.track_id = TrackKalman._global_counter
        TrackKalman._global_counter += 1

        self.lost_frames = 0
        self.age = 0
        self.last_frame_idx = 0
        self.prev_box = init_box
        
        self.kf = cv2.KalmanFilter(10, 4)
        meas_matrix = np.zeros((4, 10), dtype=np.float32)
        meas_matrix[[0, 1, 2, 3], [0, 1, 6, 7]] = 1
        self.kf.measurementMatrix = meas_matrix

        dt = 1.0 / 30.0
        half_dt2 = 0.5 * dt * dt
        trans_matrix = np.eye(10, dtype=np.float32)
        trans_matrix[0, 2], trans_matrix[0, 4] = dt, half_dt2
        trans_matrix[1, 3], trans_matrix[1, 5] = dt, half_dt2
        trans_matrix[2, 4], trans_matrix[3, 5] = dt, dt
        trans_matrix[6, 8], trans_matrix[7, 9] = dt, dt
        self.kf.transitionMatrix = trans_matrix

        self.kf.processNoiseCov = np.eye(10, dtype=np.float32) * 0.01
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 0.02

        x1, y1, x2, y2 = init_box
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        w, h = (x2 - x1), (y2 - y1)
        init_state = np.array([cx, cy, 0, 0, 0, 0, w, h, 0, 0], dtype=np.float32)
        self.kf.statePost = init_state.reshape(-1, 1)
        self.last_pred_box = self._state_to_box(init_state)

        self.color_hist = init_hist
        self.hog_feat = init_hog
        self.deep_feat = init_deep

        self.hist_buffer = [init_hist] if init_hist is not None else []
        self.hog_buffer = [init_hog] if init_hog is not None else []
        self.deep_buffer = [init_deep] if init_deep is not None else []

        self.buffer_limit = 5  

    def _state_to_box(self, state_vec):
        cx, cy, w, h = state_vec[0], state_vec[1], state_vec[6], state_vec[7]
        return (
            int(cx - w / 2),
            int(cy - h / 2),
            int(cx + w / 2),
            int(cy + h / 2)
        )

    def predict(self):
        predicted_state = self.kf.predict().flatten()
        self.lost_frames += 1
        self.last_pred_box = self._state_to_box(predicted_state)
        return self.last_pred_box

    def correct(self, new_box, new_hist=None, new_hog=None, new_deep=None):
        x1, y1, x2, y2 = new_box
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        w, h = (x2 - x1), (y2 - y1)
        meas_vec = np.array([cx, cy, w, h], dtype=np.float32).reshape(-1, 1)

        self.kf.correct(meas_vec)
        self.lost_frames = 0
        self.prev_box = new_box
        self.last_pred_box = self._state_to_box(self.kf.statePost.flatten())

        self._update_feature_memory(new_hist, new_hog, new_deep)

    def _update_feature_memory(self, hist, hog_feat, deep_feat):
        if hist is not None:
            self.color_hist = hist
            self.hist_buffer.append(hist)
            if len(self.hist_buffer) > self.buffer_limit:
                self.hist_buffer.pop(0)

        if hog_feat is not None:
            self.hog_feat = hog_feat
            self.hog_buffer.append(hog_feat)
            if len(self.hog_buffer) > self.buffer_limit:
                self.hog_buffer.pop(0)

        if deep_feat is not None:
            self.deep_feat = deep_feat
            self.deep_buffer.append(deep_feat)
            if len(self.deep_buffer) > self.buffer_limit:
                self.deep_buffer.pop(0)

    def get_avg_hist(self):
        if not self.hist_buffer:
            return self.color_hist
        return np.mean(self.hist_buffer, axis=0)

    def get_avg_hog(self):
        if not self.hog_buffer:
            return self.hog_feat
        return np.mean(self.hog_buffer, axis=0)

    def get_avg_deep(self):
        if not self.deep_buffer:
            return self.deep_feat
        return np.mean(self.deep_buffer, axis=0)

# === Video Input & Detector Setup ===
video_in = cv2.VideoCapture(input_video)
if not video_in.isOpened():
    raise RuntimeError(f"Could not open input video: {input_video}")
grab_ok, first_frame_bgr = video_in.read()
if not grab_ok:
    raise RuntimeError("❌ Could not load input video")

first_frame_rgb = cv2.cvtColor(first_frame_bgr, cv2.COLOR_BGR2RGB)

detector = models.detection.fasterrcnn_resnet50_fpn(
    weights=models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
).to(exec_device).eval()

img_transform = transforms.Compose([transforms.ToTensor()])
tensor_input = img_transform(first_frame_rgb).to(exec_device)

with torch.no_grad():
    detection = detector([tensor_input])[0]

raw_boxes = detection["boxes"].cpu().numpy().astype(int)
raw_labels = detection["labels"].cpu().numpy()
raw_scores = detection["scores"].cpu().numpy()

mask_keep = raw_scores >= settings["confidence"]
label_mask = np.array([lbl in target_class_ids for lbl in raw_labels])
mask_keep = mask_keep & label_mask

det_boxes, det_labels, det_scores = raw_boxes[mask_keep], raw_labels[mask_keep], raw_scores[mask_keep]

frame_h, frame_w = first_frame_bgr.shape[:2]
Path(output_video).parent.mkdir(parents=True, exist_ok=True)
video_fps = video_in.get(cv2.CAP_PROP_FPS) or 30.0
writer = cv2.VideoWriter(
    output_video,
    cv2.VideoWriter_fourcc(*'mp4v'),
    video_fps,
    (frame_w, frame_h)
)
if not writer.isOpened():
    raise RuntimeError(f"Could not create output video: {output_video}")

# === Draw initial detections ===
for (bx1, by1, bx2, by2), cls_idx, conf_score in zip(det_boxes, det_labels, det_scores):
    obj_name = objects.get(int(cls_idx), str(int(cls_idx)))
    text = f"{obj_name} {conf_score:.2f}"
    cv2.rectangle(first_frame_bgr, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
    (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(first_frame_bgr, (bx1, by1 - text_h - 8), (bx1 + text_w, by1), (0, 255, 0), -1)
    cv2.putText(first_frame_bgr, text, (bx1, by1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

writer.write(first_frame_bgr)

gray_init = cv2.cvtColor(first_frame_bgr, cv2.COLOR_BGR2GRAY)

# === Initialize Tracker List ===
track_list = []
reid_buffer = []

for idx, (bbox, cid) in enumerate(zip(det_boxes, det_labels)):
    hist_feat = compute_color_hist(first_frame_bgr, bbox)
    hog_feat = extract_hog_descriptor(first_frame_bgr, bbox)
    deep_feat = get_deep_embedding(first_frame_bgr, bbox)
    track_obj = TrackKalman(tuple(bbox), hist_feat, hog_feat, deep_feat)
    limits = settings["feature_limits"]
    bx1, by1, bx2, by2 = bbox
    kp_init = sample_keypoints(
        gray_init[by1:by2, bx1:bx2],
        settings["grid"],
        limits["max"][min(idx, len(limits["max"]) - 1)],
        limits["min"][min(idx, len(limits["min"]) - 1)]

    )
    if kp_init is not None and len(kp_init) >= settings["max_points"]:
        kp_init[:, :, 0] += bx1
        kp_init[:, :, 1] += by1
        history_buf = deque([kp_init.reshape(-1, 2)], maxlen=settings["keypoint_refresh"])
    else:
        kp_init, history_buf = None, deque([], maxlen=settings["keypoint_refresh"])

    track_list.append({
        'kf': track_obj,
        'p0': kp_init,
        'hist_buf': history_buf,
        'cls': int(cid),
        'lost_frames': 0,
        'age': 0,
        'missed_frames': 0
    })

prev_gray = gray_init.copy()
total_processing_time = 0.0  

frame_idx = 1
start_time = time.time()

# === Main Tracking Loop ===
while True:
    ok, cur_frame = video_in.read()
    if not ok:
        break

    frame_start = time.time()


    cur_gray = cv2.cvtColor(cur_frame, cv2.COLOR_BGR2GRAY)
    frame_idx += 1
    active_track_ids = set()

    for obj in track_list[:]:
        kalman = obj['kf']
        bx1, by1, bx2, by2 = kalman.last_pred_box
        obj['age'] += 1

        if obj['p0'] is not None:
            new_pts, st_mask, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, cur_gray, obj['p0'], None,
                winSize=(15, 15), maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
            )
        else:
            new_pts, st_mask = None, 0

        if new_pts is not None and st_mask.sum() >= settings["max_points"]:
            valid_new = new_pts[st_mask == 1].reshape(-1, 2)
            valid_old = obj['p0'][st_mask == 1].reshape(-1, 2)
            good_pts = valid_new[validate_keypoints(valid_new, valid_old)]

            if len(good_pts) >= settings["max_points"]:
                obj['hist_buf'].append(good_pts)
                all_pts = np.vstack(obj['hist_buf'])
                hull = cv2.convexHull(all_pts.astype(np.float32))
                rx, ry, rw, rh = cv2.boundingRect(hull)

                hist_feat = compute_color_hist(cur_frame, (rx, ry, rx + rw, ry + rh))
                hog_feat = extract_hog_descriptor(cur_frame, (rx, ry, rx + rw, ry + rh))
                deep_feat = get_deep_embedding(cur_frame, (rx, ry, rx + rw, ry + rh))
                kalman.correct((rx, ry, rx + rw, ry + rh), hist_feat, hog_feat, deep_feat)

                bx1, by1, bx2, by2 = rx, ry, rx + rw, ry + rh
                obj['p0'] = good_pts.reshape(-1, 1, 2)
                obj['lost_frames'] = 0
                obj['missed_frames'] = 0
                active_track_ids.add(kalman.track_id)
            else:
                bx1, by1, bx2, by2 = kalman.predict()
                obj['p0'] = None
                obj['lost_frames'] += 1
                obj['missed_frames'] += 1
        else:
            bx1, by1, bx2, by2 = kalman.predict()
            obj['p0'] = None
            obj['lost_frames'] += 1
            obj['missed_frames'] += 1

        if obj['lost_frames'] == settings["keypoint_refresh"]:
            padding = 20
            sx1, sy1 = max(0, bx1 - padding), max(0, by1 - padding)
            sx2, sy2 = min(frame_w, bx2 + padding), min(frame_h, by2 + padding)
            kp_reinit = sample_keypoints(cur_gray[sy1:sy2, sx1:sx2], settings["grid"], 2000, 5)
            if kp_reinit is not None and len(kp_reinit) >= settings["max_points"]:
                kp_reinit[:, :, 0] += sx1
                kp_reinit[:, :, 1] += sy1
                obj['hist_buf'].clear()
                obj['hist_buf'].append(kp_reinit.reshape(-1, 2))
                obj['p0'], obj['lost_frames'] = kp_reinit, 0

        if obj['lost_frames'] >= settings["skip_every"]:
            reid_buffer.append({
                'hist': kalman.get_avg_hist(),
                'hog': kalman.get_avg_hog(),
                'deep': kalman.get_avg_deep(),
                'cls': obj['cls'],
                'kf': kalman,
                'last_box': (bx1, by1, bx2, by2),
                'last_seen': frame_idx
            })
            track_list.remove(obj)
            continue

        draw_color = (0, 255, 0)
        if obj['p0'] is not None and len(obj['p0']) >= settings["keypoint_refresh"]:
            pts_vis = obj['p0'].reshape(-1, 2)
            hull = cv2.convexHull(pts_vis.astype(np.float32))
            rx, ry, rw, rh = cv2.boundingRect(hull)
            cv2.rectangle(cur_frame, (rx, ry), (rx + rw, ry + rh), draw_color, 2)
            label_txt = objects.get(obj['cls'], str(obj['cls']))
            cv2.putText(cur_frame, f"{label_txt} #{kalman.track_id}", (rx, ry - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, draw_color, 2)

        else:
            bx1, by1, bx2, by2 = kalman.last_pred_box
            cv2.rectangle(cur_frame, (bx1, by1), (bx2, by2), (255, 0, 0), 2)
            label_txt = objects.get(obj['cls'], str(obj['cls']))
            cv2.putText(cur_frame, f"{label_txt} #{kalman.track_id}", (bx1, by1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    # === Re-Identification of Lost Tracks ===
    if len(reid_buffer) > 0:
        for lost_item in reid_buffer[:]:
            if frame_idx - lost_item['last_seen'] > settings["lifespan"]:
                reid_buffer.remove(lost_item)
                continue

            best_match, best_score = None, 0
            for obj in track_list:
                if obj['kf'].track_id in active_track_ids:
                    continue

                sim_hist = 1.0 - bhattacharyya_distance(lost_item['hist'], obj['kf'].get_avg_hist())
                sim_hog = hog_similarity(lost_item['hog'], obj['kf'].get_avg_hog())
                sim_deep = cosine_similarity(lost_item['deep'], obj['kf'].get_avg_deep())

                total_sim = 0.4 * sim_hist + 0.3 * sim_hog + 0.3 * sim_deep
                if sim_hist > (1 - settings["similarity"]) and sim_hog > settings["hog_limit"] and sim_deep > settings["deep_thresh"] and lost_item['cls'] == obj['cls']:
                    if total_sim > best_score:
                        best_match, best_score = obj, total_sim

            if best_match is not None:
                best_match['lost_frames'] = 0
                best_match['missed_frames'] = 0
                best_match['kf'].color_hist = lost_item['hist']
                best_match['kf'].hog_feat = lost_item['hog']
                best_match['kf'].deep_feat = lost_item['deep']
                best_match['kf'].hist_buffer.append(lost_item['hist'])
                best_match['kf'].hog_buffer.append(lost_item['hog'])
                best_match['kf'].deep_buffer.append(lost_item['deep'])
                reid_buffer.remove(lost_item)
                print(f"🔄 Re-identified track #{best_match['kf'].track_id} at frame {frame_idx}")

    process_end = time.time()
    total_processing_time += (process_end - frame_start)

    # === Draw FPS on the frame ===
    fps_text = f"FPS: {1.0 / (process_end - frame_start + 1e-8):.1f}"
    cv2.putText(
        cur_frame, fps_text, (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2
    )
    writer.write(cur_frame)

    # === Show live window ===
    cv2.imshow("Multi-Object Tracking", cur_frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):  # press 'q' to quit early
        break

    prev_gray = cur_gray.copy()
    full_frame_time = process_end - frame_start


video_in.release()
writer.release()
cv2.destroyAllWindows()

elapsed_time = time.time() - start_time
fps_val_display = frame_idx / elapsed_time
fps_val_processing = frame_idx / total_processing_time
print(f"✅ Running is Done ! – The Output is saved at: {output_video}")
print(f"Average FPS (including display): {fps_val_display:.2f}")
print(f"Average Processing FPS (algorithm only): {fps_val_processing:.2f}")