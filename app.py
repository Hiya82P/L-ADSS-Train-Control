import os
import io
import csv
import time
import json
import base64
import logging
import threading
import traceback
from collections import deque
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, render_template, send_file, jsonify, request
from flask_socketio import SocketIO, emit
import socketio as socketio_client

# optional AI libs (may not be installed on every machine)
try:
    from ultralytics import YOLO as _YOLO_CLASS
except Exception:
    _YOLO_CLASS = None

try:
    import mediapipe as mp
except Exception:
    mp = None

from scipy.spatial import distance as dist

# ------------------- CONFIG -------------------
TRAIN_ID = os.environ.get("TRAIN_ID", "TRN-12728")
# Connects to the central control panel server
SERVER_URL = os.environ.get("CONTROL_PANEL_URL", "http://172.18.153.172:5000")
LOCAL_PORT = int(os.environ.get("LOCAL_PORT", 5001))

# Changed to the new video file name
VIDEO_SOURCE = os.environ.get("VIDEO_SOURCE", "Recording 2025-12-07 234036.mp4")
MODEL_PATH = os.environ.get("MODEL_PATH", "yolov8n.pt")
TARGET_CLASSES = [0, 2, 5, 7, 16]
CLASS_NAMES = {0: 'PERSON', 2: 'CAR', 5: 'BUS', 7: 'TRUCK', 16: 'ANIMAL'}

# vigilance params
EYE_AR_THRESH = 0.20
EYE_AR_CONSEC_FRAMES = 16

# event buffer & log
event_log = deque(maxlen=1000)
event_file = "logs/client_events.log"
os.makedirs("logs", exist_ok=True)

# local state
current_speed = 0.0
optimal_speed = 110.0
vigilance_alert_active = False
drowsy_counter = 0
system_status = "INIT"
outbound_buffer = deque(maxlen=200)

# ------------------- Flask + SocketIO -------------------
app = Flask(__name__, template_folder="templates", static_folder="static")
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB

socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading', logger=True, engineio_logger=True)

sio_client = None
if SERVER_URL:
    sio_client = socketio_client.Client(reconnection=True, reconnection_attempts=9999, reconnection_delay=2)

# logging
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s %(message)s')
logger = logging.getLogger('train-client')

# ------------------- load models (graceful) -------------------
yolo = None
if _YOLO_CLASS is not None:
    try:
        if os.path.exists(MODEL_PATH):
            yolo = _YOLO_CLASS(MODEL_PATH)
            logger.info('YOLO model loaded from %s', MODEL_PATH)
        else:
            logger.warning('YOLO model path not found: %s (object detection disabled)', MODEL_PATH)
    except Exception:
        logger.exception('Failed to instantiate YOLO model; continuing without object detection')
else:
    logger.warning('ultralytics.YOLO not available; object detection disabled')

# mediapipe face mesh
mp_face = None
if mp is not None:
    try:
        mp_face = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1,
                                                 refine_landmarks=True, min_detection_confidence=0.4,
                                                 min_tracking_confidence=0.4)
        logger.info('Mediapipe FaceMesh ready')
    except Exception:
        logger.exception('Failed to initialize Mediapipe FaceMesh: vigilance disabled')
else:
    logger.warning('mediapipe not available; vigilance detection disabled')

# helper EAR function
def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)

# ------------------- utility: log event -------------------
def log_event(event_type, detail):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rec = {"timestamp": ts, "type": event_type, "detail": detail}
    event_log.appendleft(rec)
    try:
        with open(event_file, "a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        logger.exception('Failed to write event to disk')
    logger.info('[EVENT] %s | %s | %s', ts, event_type, detail)

# ------------------- webcam frame processing (shared) -------------------
def process_webcam_frame_bytes(img_bytes):
    """Decode bytes and run face mesh -> update vigilance counters. Returns True if processed."""
    global drowsy_counter, vigilance_alert_active
    if mp_face is None:
        return False
    try:
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            return False

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = mp_face.process(rgb)
        ear = None
        if res and getattr(res, 'multi_face_landmarks', None):
            for face_landmarks in res.multi_face_landmarks:
                lm = face_landmarks.landmark
                h, w, _ = frame.shape
                left_idx = [362,385,387,263,373,380]
                right_idx = [133,158,160,33,144,153]
                left_eye = np.array([(lm[i].x * w, lm[i].y * h) for i in left_idx])
                right_eye = np.array([(lm[i].x * w, lm[i].y * h) for i in right_idx])
                if left_eye.shape[0] == 6 and right_eye.shape[0] == 6:
                    ear = (eye_aspect_ratio(left_eye) + eye_aspect_ratio(right_eye)) / 2.0
                    break

        if ear is not None and ear < EYE_AR_THRESH:
            drowsy_counter += 1
        else:
            drowsy_counter = 0
        vigilance_alert_active = (drowsy_counter >= EYE_AR_CONSEC_FRAMES)
        if vigilance_alert_active:
            log_event("VIGILANCE", "Pilot drowsiness detected (EAR threshold reached)")
        return True
    except Exception:
        logger.exception('Error processing webcam frame')
        return False

# ------------------- socket handlers (browser clients) -------------------
@socketio.on('connect')
def ws_connect():
    sid = request.sid if hasattr(request, 'sid') else 'unknown'
    logger.info('Browser connected (sid=%s)', sid)
    emit('connected', {'msg': 'welcome', 'train_id': TRAIN_ID})

@socketio.on('disconnect')
def ws_disconnect():
    sid = request.sid if hasattr(request, 'sid') else 'unknown'
    logger.info('Browser disconnected (sid=%s)', sid)

@socketio.on('webcam_frame')
def handle_webcam_frame(data_url):
    try:
        if isinstance(data_url, str) and data_url.startswith('data:'):
            img_b64 = data_url.split(',', 1)[1]
        elif isinstance(data_url, str):
            img_b64 = data_url
        else:
            img_b64 = None

        if img_b64 is not None:
            img_bytes = base64.b64decode(img_b64)
        elif isinstance(data_url, (bytes, bytearray)):
            img_bytes = bytes(data_url)
        else:
            logger.warning('Received webcam_frame with unsupported type: %s', type(data_url))
            return

        ok = process_webcam_frame_bytes(img_bytes)
        emit('webcam_ack', {'ok': ok})
    except Exception:
        logger.exception('webcam_frame handler error')

@app.route('/webcam_frame', methods=['POST'])
def webcam_frame_post():
    payload = request.get_json(silent=True) or {}
    data = payload.get('image') or request.form.get('image')
    if not data:
        return jsonify({'ok': False, 'error': 'missing image'}), 400
    if data.startswith('data:'):
        data = data.split(',', 1)[1]
    try:
        img_bytes = base64.b64decode(data)
    except Exception:
        return jsonify({'ok': False, 'error': 'bad base64'}), 400
    ok = process_webcam_frame_bytes(img_bytes)
    return jsonify({'ok': ok})

@socketio.on('request_log')
def handle_log_request():
    emit('log_data', list(event_log)[:50])

@app.route('/download_logs')
def download_logs():
    si = io.StringIO()
    cw = csv.writer(si)
    cw.writerow(['timestamp', 'type', 'detail'])
    for e in list(event_log):
        cw.writerow([e.get('timestamp'), e.get('type'), e.get('detail')])
    mem = io.BytesIO()
    mem.write(si.getvalue().encode('utf-8'))
    mem.seek(0)
    return send_file(mem, as_attachment=True, download_name='client_edr.csv', mimetype='text/csv')

@app.route('/')
def index():
    return render_template('index.html')

# ------------------- python-socketio client handlers to central control -------------------
if sio_client:
    @sio_client.event
    def connect():
        logger.info('[Client] Connected to Control Panel at %s', SERVER_URL)
        global system_status
        system_status = "ONLINE"
        try:
            # Register with the server using the new event name and payload
            sio_client.emit("register", {"train_id": TRAIN_ID})

            # Flush the outbound buffer using the new event name
            while outbound_buffer:
                data = outbound_buffer.popleft()
                sio_client.emit("telemetry", data)
        except Exception as e:
            logger.exception('error during register/flush: %s', e)

    @sio_client.event
    def disconnect():
        logger.info('[Client] Disconnected from Control Panel')
        global system_status
        system_status = "INIT"

    @sio_client.on('speed_command')
    def handle_speed_command(payload):
        global optimal_speed
        try:
            if payload.get('train_id') == TRAIN_ID:
                optimal_speed = float(payload.get('optimal_speed_kmph', optimal_speed))
                log_event('AI_COMMAND', f'New optimal speed {optimal_speed} km/h from control panel')
        except Exception:
            logger.exception('Error handling speed_command')

# ------------------- helper to attempt client connect in background -------------------
def start_control_panel_client():
    if not sio_client:
        logger.info('SERVER_URL not set; running in standalone mode (no central control)')
        return

    def _run():
        while True:
            try:
                if not sio_client.connected:
                    logger.info('Attempting control panel connect to %s', SERVER_URL)
                    try:
                        sio_client.connect(SERVER_URL, wait=False)
                    except TypeError:
                        sio_client.connect(SERVER_URL)
            except Exception:
                logger.exception('Control panel connect failed')
            time.sleep(3)
    t = threading.Thread(target=_run, daemon=True)
    t.start()

# ------------------- video processing thread (YOLO, overlays, emissions) -------------------
def video_processing_thread():
    global current_speed, optimal_speed
    try:
        cap = cv2.VideoCapture(VIDEO_SOURCE)
        if not cap.isOpened():
            logger.error('cannot open forward video: %s', VIDEO_SOURCE)
            log_event('SYSTEM', f'Forward video open failed: {VIDEO_SOURCE}')
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
        log_event('SYSTEM', 'Forward video thread started')

        TRACK_HEALTH_ZONES = [
            {'start_frame': 0, 'end_frame': 700, 'health': 'GOOD', 'message': 'Track OK', 'optimal_speed': 95},
            {'start_frame': 701, 'end_frame': 1000, 'health': 'WEAK', 'message': 'Weak joint', 'optimal_speed': 70},
            {'start_frame': 1001, 'end_frame': 2000, 'health': 'GOOD', 'message': 'Track OK', 'optimal_speed': 95},
            {'start_frame': 2001, 'end_frame': 999999, 'health': 'CRITICAL', 'message': 'Severe vibration', 'optimal_speed': 40},
        ]

        while True:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.1)
                continue

            frame_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            h, w = frame.shape[:2]

            for zone in TRACK_HEALTH_ZONES:
                if zone['start_frame'] <= frame_pos <= zone['end_frame']:
                    optimal_speed = zone['optimal_speed']
                    zone_health = zone['health']
                    zone_msg = zone['message']
                    break

            if current_speed < optimal_speed:
                current_speed = min(optimal_speed, current_speed + 0.5)
            elif current_speed > optimal_speed:
                current_speed = max(optimal_speed, current_speed - 1.0)

            status_obj = {"status": "SAFE", "message": "TRACK CLEAR", "color": "status-safe", "border": "border-transparent"}
            highest_threat = 0
            try:
                if yolo is not None:
                    results = yolo(frame, classes=TARGET_CLASSES, verbose=False)
                else:
                    results = []
            except Exception:
                logger.exception('YOLO error')
                results = []

            for r in results:
                for box in getattr(r, 'boxes', []):
                    try:
                        conf = float(box.conf[0]); cls = int(box.cls[0])
                    except Exception:
                        try:
                            conf = float(box.conf); cls = int(box.cls)
                        except Exception:
                            continue
                    if conf < 0.45:  
                        continue
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cx, cy = (x1 + x2)//2, (y1 + y2)//2
                    if cy > int(h * 0.55):
                        highest_threat = max(highest_threat, 2)
                        status_obj = {"status": "ALERT", "message": f"{CLASS_NAMES.get(cls,'OBJ')} ON TRACK", "color":"status-alert blink", "border":"border-red-500"}
                        log_event("THREAT", f"{CLASS_NAMES.get(cls,'OBJ')} on track (conf={conf:.2f})")
                    else:
                        highest_threat = max(highest_threat, 1)
                        if highest_threat < 2:
                            status_obj = {"status":"ADVISORY", "message": f"{CLASS_NAMES.get(cls,'OBJ')} NEAR", "color":"status-advisory", "border":"border-yellow-400"}
                            log_event("THREAT", f"{CLASS_NAMES.get(cls,'OBJ')} near track (conf={conf:.2f})")
                    color = (0,0,255) if highest_threat==2 else (0,255,255)
                    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                    cv2.putText(frame, f"{CLASS_NAMES.get(cls,'OBJ')} {conf:.2f}", (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            overlay_text = f"Obstacle ahead: {'N/A' if highest_threat==0 else '200m'} | Risk: {'GREEN' if highest_threat==0 else ('AMBER' if highest_threat==1 else 'RED')}"
            cv2.rectangle(frame, (8,8), (8+420, 38), (18,18,26), -1)
            cv2.putText(frame, overlay_text, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220,220,220), 2)

            _, buf = cv2.imencode('.jpg', frame)
            img_b64 = base64.b64encode(buf).decode('utf-8')
            payload = {
                'image': img_b64,
                'status': status_obj,
                'speed': int(current_speed),
                'optimal_speed': int(optimal_speed),
                'vigilance': vigilance_alert_active,
                'track_health_map': TRACK_HEALTH_ZONES,
                'frame_pos': frame_pos,
                'total_frames': total_frames,
                'system_status': system_status
            }

            try:
                socketio.emit('update', payload, broadcast=True)
            except Exception:
                try:
                    socketio.emit('update', payload)
                except Exception:
                    logger.exception('Failed to emit update')

            if sio_client and sio_client.connected:
                train_data = {
                    'id': TRAIN_ID,
                    'position_km': float((frame_pos / max(1,total_frames)) * 300.0),
                    'current_speed_kmph': float(current_speed),
                    'optimal_speed_kmph': float(optimal_speed),
                    'safety_status': status_obj['status'],
                    'safety_detail': status_obj['message'],
                    'timestamp': datetime.now().isoformat()
                }
                # Send telemetry data using the new event name 
                try:
                    sio_client.emit('telemetry', train_data)
                except Exception:
                    outbound_buffer.append(train_data)
            elif sio_client and not sio_client.connected:
                train_data = {
                    'id': TRAIN_ID,
                    'position_km': float((frame_pos / max(1,total_frames)) * 300.0),
                    'current_speed_kmph': float(current_speed),
                    'optimal_speed_kmph': float(optimal_speed),
                    'safety_status': status_obj['status'],
                    'safety_detail': status_obj['message'],
                    'timestamp': datetime.now().isoformat()
                }
                outbound_buffer.append(train_data)

            socketio.sleep(0.04)  # <-- Change this value to make the video faster or slower
    except Exception:
        logger.exception('video_processing_thread crashed')

# ------------------- start everything -------------------
if __name__ == "__main__":
    logger.info('Starting Train UI Client (fixed)')
    start_control_panel_client()
    socketio.start_background_task(video_processing_thread)
    socketio.run(app, host='0.0.0.0', port=LOCAL_PORT, debug=False)