import os
import time
import cv2
import csv
import tempfile
from collections import defaultdict
import gradio as gr
from ultralytics import YOLO
import math

# -------------------------------
# Configuration
# -------------------------------
MODEL_PATH = 'yolov8n.pt'
LOG_FILE = 'log.csv'
LOITERING_TIME = 10   # seconds
ABANDON_TIME = 10     # seconds
DETECT_CLASSES = ['person', 'backpack', 'handbag', 'suitcase']
MAX_DISTANCE = 50     # pixels for centroid tracking

# -------------------------------
# Initialize model and trackers
# -------------------------------
model = YOLO(MODEL_PATH)
tracked_objects = {}        # {object_id: {'label','centroid','first_seen','alerted'}}
next_object_id = 0

# -------------------------------
# CSV logging
# -------------------------------
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['uploaded_video', 'processed_video', 'alert', 'flag', 'username', 'timestamp'])

def log_event(uploaded_video, processed_video='', alert='', flag='ALERT', username='system'):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(LOG_FILE, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([uploaded_video, processed_video, alert, flag, username, timestamp])
    print(f"Logged: {alert} | {flag} | {timestamp}")

# -------------------------------
# Centroid tracking
# -------------------------------
def euclidean_distance(c1, c2):
    return math.sqrt((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2)

def update_tracked_objects(detections):
    global next_object_id, tracked_objects
    updated_ids = []

    for label, x1, y1, x2, y2 in detections:
        centroid = ((x1+x2)//2, (y1+y2)//2)
        matched_id = None
        # match existing object
        for obj_id, obj in tracked_objects.items():
            if obj['label']==label and euclidean_distance(obj['centroid'], centroid) < MAX_DISTANCE:
                matched_id = obj_id
                tracked_objects[obj_id]['centroid'] = centroid
                break
        if matched_id is None:
            # new object
            matched_id = next_object_id
            tracked_objects[matched_id] = {
                'label': label,
                'centroid': centroid,
                'first_seen': time.time(),
                'alerted': False
            }
            next_object_id += 1
        updated_ids.append(matched_id)

    # Remove objects not detected this frame
    for obj_id in list(tracked_objects.keys()):
        if obj_id not in updated_ids:
            del tracked_objects[obj_id]

# -------------------------------
# Convert centroid to human-friendly zone
# -------------------------------
def get_zone(centroid, width, height):
    x, y = centroid
    h_zone = 'Left' if x < width/3 else 'Center' if x < 2*width/3 else 'Right'
    v_zone = 'Top' if y < height/3 else 'Middle' if y < 2*height/3 else 'Bottom'
    return f"{v_zone}-{h_zone}"

# -------------------------------
# Frame processing
# -------------------------------
def process_frame(frame, uploaded_video, processed_video, alerts_live, frame_time):
    results = model(frame)[0]
    detections = []

    height, width = frame.shape[:2]

    for det in results.boxes.data.tolist():
        x1, y1, x2, y2, conf, cls = det
        cls = int(cls)
        label = model.names[cls]

        if label in DETECT_CLASSES:
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            detections.append((label, x1, y1, x2, y2))
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, f"{label} {conf:.2f}", (x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

    update_tracked_objects(detections)

    now = time.time()
    video_timestamp = f"{int(frame_time//60)}m {int(frame_time%60)}s"

    for obj_id, obj in tracked_objects.items():
        duration = now - obj['first_seen']
        zone = get_zone(obj['centroid'], width, height)
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

        if obj['label'] != 'person' and duration > ABANDON_TIME and not obj['alerted']:
            alert_msg = f"{timestamp} | Abandoned {obj['label']} at {zone} (video time: {video_timestamp})"
            alerts_live.append(alert_msg)
            log_event(uploaded_video, processed_video, alert=alert_msg, flag='ALERT')
            tracked_objects[obj_id]['alerted'] = True

        if obj['label'] == 'person' and duration > LOITERING_TIME and not obj['alerted']:
            alert_msg = f"{timestamp} | Person loitering at {zone} (video time: {video_timestamp})"
            alerts_live.append(alert_msg)
            log_event(uploaded_video, processed_video, alert=alert_msg, flag='ALERT')
            tracked_objects[obj_id]['alerted'] = True

    return frame

# -------------------------------
# Video processing with live alerts
# -------------------------------
def process_video_live(video):
    uploaded_video = video if isinstance(video, str) else video.name
    temp_out = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False).name
    cap = cv2.VideoCapture(uploaded_video)
    if not cap.isOpened():
        return None, "Error: Could not open video file.", []

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_out, fourcc, fps, (width, height))

    alerts_live = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_time = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
        frame = process_frame(frame, uploaded_video, temp_out, alerts_live, frame_time)
        out.write(frame)

    cap.release()
    out.release()
    log_event(uploaded_video, temp_out, alert="Video processed", flag="INFO")
    return temp_out, "Video processed! Check alerts below.", alerts_live

# -------------------------------
# Gradio interface
# -------------------------------
iface = gr.Interface(
    fn=process_video_live,
    inputs=gr.Video(source="upload", type="file"),
    outputs=[
        gr.Video(label="Processed Video"),
        gr.Textbox(label="Status"),
        gr.Textbox(label="Live Alerts", placeholder="Alerts will appear here while processing...")
    ],
    title="CCTV YOLO Surveillance",
    description="Upload a video to detect people, loitering, abandoned objects, with human-friendly alerts."
)

iface.launch()
