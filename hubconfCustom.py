import cv2
import cvzone
import torch
import numpy as np
import pandas as pd
import easyocr
import os
import sys
from datetime import datetime
import time
from PIL import Image
import threading
from ultralytics import YOLO
from smtp_gmail import send_email_with_smtp_gmail

from core.lane_engine import LaneEngine
from core.tracker import EnhancedTracker
from core.detector import Detector, YOLOPDetector
from core.automatic_zone_detector import AutomaticZoneDetector

# Global Variables
is_email_allowed = False
send_next_email = True
detections_summary = ''
email_sender = '57224_yogeshtiwari@gbpuat-tech.ac.in'
email_recipient = 'uic.17bca1185@gmail.com'

# Helper Functions
def violation_alert_generator(im0, message, subject='Lane Violation Detected'):
    global send_next_email, email_recipient
    base_loc = 'static/violations/'
    location = 'GRIL Office'
    current_date_time = time.time()
    formatted_date_time = time.strftime("%H-%M-%S_%d-%m-%Y", time.localtime(current_date_time))
    
    if not os.path.exists(base_loc):
        os.makedirs(base_loc)
    
    file_name = base_loc+'violation_'+location + '_' + formatted_date_time + '.jpg'
    cv2.imencode('.jpg', im0)[1].tofile(file_name)

    send_next_email = False
    print(f'Sending email alert to {email_recipient}', flush=True)

    send_email_with_smtp_gmail(
        recipient=email_recipient,
        subject=subject,
        body = message,
        image_path=file_name
    )
    
    print("Email Sent", flush=True)
    time.sleep(600)
    send_next_email = True

def increase_dpi(image, dpi=300):
    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    width, height = pil_image.size
    new_size = (width * dpi // 72, height * dpi // 72)
    pil_image = pil_image.resize(new_size, Image.Resampling.LANCZOS)
    pil_image.save("frames/dpi_cropped_plate.png", dpi=(dpi, dpi))

def log_number_plate(ocr_results, number_plate_log):
    plate_text = " | ".join([text[1] for text in ocr_results]) if ocr_results else "UNKNOWN"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_line = f"[{timestamp}] Number Plate: {plate_text}\n"
    with open(number_plate_log, "a") as f:
        f.write(log_line)
    return plate_text

# Architecture State (Stored outside to persist across generator re-calls)
_state = {
    "engine": LaneEngine(1600, 900),
    "tracker": EnhancedTracker(dist_threshold=50),
    "detector": None,
    "anpr_detector": None,
    "yolop_detector": None,
    "is_calibrated": False,
    "video_id": None,
    "z1_poly": None,
    "z2_poly": None,
    "classes": []
}

def video_detection(conf_, frames_buffer=[]):
    print("Starting Modular Lane Violation System ########################", flush=True)
    global send_next_email, is_email_allowed, email_recipient, detections_summary, _state

    # Lazy Load Models
    if _state["detector"] is None:
        _state["detector"] = Detector('weights/detection.pt')
        _state["anpr_detector"] = Detector('weights/anpr_car.pt')
        _state["yolop_detector"] = YOLOPDetector()
        with open("configs/coco.txt", "r") as f:
            _state["classes"] = f.read().splitlines()

    # Per-Session Reset
    video_proxy = hash(frames_buffer[0].tobytes()) if frames_buffer else None
    if _state["video_id"] != video_proxy:
        print("New Video Detected - Resetting System State", flush=True)
        _state["is_calibrated"] = False
        _state["video_id"] = video_proxy
        _state["tracker"] = EnhancedTracker(dist_threshold=50)

    try:
        while True:
            if not frames_buffer:
                time.sleep(0.01)
                continue
            
            img0 = frames_buffer.pop(0)
            if img0 is None: continue
            
            frame = cv2.resize(img0, (1600, 900))
            
            # --- 1. Lane Geometry & Segmentation ---
            if not _state["is_calibrated"]:
                _state["engine"].compute_perspective_transform(frame=frame)
                _state["z1_poly"], _state["z2_poly"] = _state["engine"].get_virtual_zones()
                _state["is_calibrated"] = True
                print("Fixed Manual Calibration Active!", flush=True)

            # --- 2. YOLOP Segmentation Overlay ---
            ll_mask, da_mask = _state["yolop_detector"].predict_segmentation(frame)
            seg_overlay = frame.copy()
            seg_overlay[ll_mask > 0] = [0, 255, 0] # Green for lanes
            seg_overlay[da_mask > 0] = [255, 0, 0] # Blue for drivable
            frame = cv2.addWeighted(frame, 0.8, seg_overlay, 0.2, 0)
            
            # --- 2. Object Detection & Sequential Flow Analysis ---
            if _state["is_calibrated"]:
                det_results = _state["detector"].predict(frame, conf=conf_)
                detections = []
                for res in det_results:
                    x1, y1, x2, y2, conf, cls_id = res
                    if int(cls_id) < len(_state["classes"]) and 'car' in _state["classes"][int(cls_id)]:
                        detections.append([int(x1), int(y1), int(x2), int(y2)])
                
                tracked_objects = _state["tracker"].update(detections)
                
                for obj in tracked_objects:
                    x1, y1, x2, y2, obj_id = obj
                    # CRITICAL: Use MID-BOTTOM of box for better road-zone alignment
                    # As the car is on the ground, the bottom is most accurate.
                    cx = (x1 + x2) // 2
                    cy = y2 
                    
                    # Violation Logic
                    violation = _state["tracker"].check_zones(obj_id, cx, cy, _state["z1_poly"], _state["z2_poly"])
                    
                    color = (0, 0, 255) if violation else (0, 255, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cvzone.putTextRect(frame, f'CAR:{obj_id}', (x1, y1-10), 1, 1, colorR=color)

                    if violation:
                        print(f"VIOLATION ALERT: ID {obj_id} bypassed checkpoint Z1", flush=True)
                        if is_email_allowed and send_next_email:
                            msg = f"Security Violation: Vehicle ID {obj_id} breached restricted lane sequence."
                            threading.Thread(target=violation_alert_generator, args=(img0, msg)).start()
                
                # --- 3. UI Layer Overlay ---
                cv2.polylines(frame, [_state["z1_poly"]], True, (255, 255, 0), 2)
                cv2.polylines(frame, [_state["z2_poly"]], True, (0, 255, 255), 2)
                cvzone.putTextRect(frame, 'AUTOMATED ENFORCEMENT ACTIVE', (30, 100), 1, 1)

            yield frame, len(_state["tracker"].zone_states)

    except Exception as e:
        print(f"Pipeline Execution Error: {e}", file=sys.stderr, flush=True)