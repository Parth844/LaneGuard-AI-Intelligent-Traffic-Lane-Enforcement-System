import torch
import cv2
import numpy as np
from ultralytics import YOLO

class Detector:
    def __init__(self, model_path, device=None):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        self.model = YOLO(model_path).to(self.device)
        
    def predict(self, frame, conf=0.25):
        results = self.model.predict(frame, conf=conf, verbose=False)
        return results[0].boxes.data.cpu().numpy()
class YOLOPDetector:
    def __init__(self, device=None):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        print(f"Loading YOLOP on {self.device}...")
        self.model = torch.hub.load('hustvl/yolop', 'yolop', pretrained=True)
        self.model = self.model.to(self.device).eval()
        
    def predict_segmentation(self, frame):
        """Returns Lane Line and Drivable Area masks."""
        # Preprocessing: resize to 640x640, BGR to RGB, normalize
        h, w = frame.shape[:2]
        img_rs = cv2.resize(frame, (640, 640))
        img_rs = img_rs[:, :, ::-1].transpose(2, 0, 1) # to RGB and CHW
        img_tensor = torch.from_numpy(np.ascontiguousarray(img_rs)).unsqueeze(0).to(self.device).float() / 255.0
        
        with torch.no_grad():
            _, da_seg_out, ll_seg_out = self.model(img_tensor)
            
        # Argmax to get 1-channel masks
        da_mask = torch.argmax(da_seg_out, dim=1).squeeze().cpu().numpy().astype(np.uint8)
        ll_mask = torch.argmax(ll_seg_out, dim=1).squeeze().cpu().numpy().astype(np.uint8)
        
        # Resize back to original
        da_mask = cv2.resize(da_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        ll_mask = cv2.resize(ll_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        
        return ll_mask, da_mask
