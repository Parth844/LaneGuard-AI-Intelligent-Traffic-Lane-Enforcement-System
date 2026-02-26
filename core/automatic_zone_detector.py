import cv2
import numpy as np
from core.detector import YOLOPDetector

class AutomaticZoneDetector:
    def __init__(self, calibration_file=None):
        self.yolop = YOLOPDetector()
        self.calibration_file = calibration_file
        self.lane_confidence = 0.0
        
    def detect_lanes(self, frame):
        """
        Detects lane boundaries using YOLOP segmentation.
        Returns left and right boundary points.
        """
        ll_mask, _ = self.yolop.predict_segmentation(frame)
        
        # Find points belonging to lanes
        y_coords, x_coords = np.where(ll_mask > 0)
        if len(x_coords) < 100:
            return None, None
            
        mid_x = frame.shape[1] // 2
        left_mask = x_coords < mid_x
        right_mask = x_coords >= mid_x
        
        def fit_line(x, y):
            if len(x) < 20: return None
            # 2nd degree polynomial for curved lanes
            poly = np.polyfit(y, x, 2)
            return poly

        left_poly = fit_line(x_coords[left_mask], y_coords[left_mask])
        right_poly = fit_line(x_coords[right_mask], y_coords[right_mask])
        
        self.lane_confidence = 1.0 if (left_poly is not None and right_poly is not None) else 0.5
        return left_poly, right_poly

    def generate_zones(self, left_poly, right_poly, frame_shape):
        """
        Generates Box1 (~70% depth) and Box2 (~30% depth).
        Points are (x, y).
        """
        h, w = frame_shape[:2]
        
        if left_poly is None or right_poly is None:
            # Fallback to defaults
            box1 = np.array([[w*0.7, h*0.7], [w*0.3, h*0.7], [w*0.35, h*0.6], [w*0.65, h*0.6]], dtype=np.int32)
            box2 = np.array([[w*0.7, h*0.3], [w*0.3, h*0.3], [w*0.35, h*0.2], [w*0.65, h*0.2]], dtype=np.int32)
            return box1, box2

        def get_points_at_y(y_start, y_end):
            y_range = np.linspace(y_start, y_end, 2)
            l_x = np.polyval(left_poly, y_range)
            r_x = np.polyval(right_poly, y_range)
            return [
                (int(r_x[0]), int(y_range[0])), # bottom right
                (int(l_x[0]), int(y_range[0])), # bottom left
                (int(l_x[1]), int(y_range[1])), # top left
                (int(r_x[1]), int(y_range[1]))  # top right
            ]

        # Box 1: Entry Zone (~70% from bottom frame to ~60%)
        # Actually mapping 0.9h to 0.7h for Box 1
        box1_pts = get_points_at_y(h * 0.9, h * 0.7)
        
        # Box 2: Enforcement Zone (~50% to ~40% - adjusted from 30% for better view coverage)
        box2_pts = get_points_at_y(h * 0.6, h * 0.45)
        
        return np.array(box1_pts, dtype=np.int32), np.array(box2_pts, dtype=np.int32)

    def visualize(self, frame, zones, left_poly, right_poly):
        """Draws zones and lanes on frame."""
        h, w = frame.shape[:2]
        vis = frame.copy()
        
        # Draw lanes if available
        if left_poly is not None and right_poly is not None:
            y_eval = np.linspace(h // 2, h, 20)
            l_x = np.polyval(left_poly, y_eval)
            r_x = np.polyval(right_poly, y_eval)
            for i in range(len(y_eval)-1):
                cv2.line(vis, (int(l_x[i]), int(y_eval[i])), (int(l_x[i+1]), int(y_eval[i+1])), (0, 255, 0), 2)
                cv2.line(vis, (int(r_x[i]), int(y_eval[i])), (int(r_x[i+1]), int(y_eval[i+1])), (0, 255, 0), 2)

        # Draw zones
        color1 = (255, 0, 0) # Blue
        color2 = (0, 255, 255) # Yellow/Cyanish
        
        cv2.polylines(vis, [zones[0]], True, color1, 2)
        cv2.polylines(vis, [zones[1]], True, color2, 2)
        
        # Labels
        conf_color = (0, 255, 0) if self.lane_confidence > 0.8 else (0, 0, 255)
        cv2.putText(vis, f"Confidence: {self.lane_confidence:.2f}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, conf_color, 2)
        
        return vis

    def process_frame(self, frame):
        l_poly, r_poly = self.detect_lanes(frame)
        z1, z2 = self.generate_zones(l_poly, r_poly, frame.shape)
        vis_frame = self.visualize(frame, (z1, z2), l_poly, r_poly)
        return (z1, z2), vis_frame
