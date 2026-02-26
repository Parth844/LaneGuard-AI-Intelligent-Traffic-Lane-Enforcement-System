import cv2
import numpy as np

class LaneEngine:
    def __init__(self, frame_width=1600, frame_height=900):
        self.width = frame_width
        self.height = frame_height
        self.M = None  # Homography matrix
        self.Minv = None  # Inverse homography
        self.src_pts = None
        self.dst_pts = None
        
    def detect_lane_markings(self, frame):
        """Isolates road markings using HSV color filters."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # White lower/upper (Tightened to avoid road gray)
        lower_white = np.array([0, 0, 200])
        upper_white = np.array([180, 40, 255])
        mask_w = cv2.inRange(hsv, lower_white, upper_white)
        
        # Yellow lower/upper
        lower_yellow = np.array([18, 90, 90])
        upper_yellow = np.array([30, 255, 255])
        mask_y = cv2.inRange(hsv, lower_yellow, upper_yellow)
        
        mask = cv2.bitwise_or(mask_w, mask_y)
        
        # Focused ROI: Ignore walls and sky
        roi_mask = np.zeros_like(mask)
        roi_points = np.array([[
            (int(self.width * 0.1), self.height),
            (int(self.width * 0.4), int(self.height * 0.5)),
            (int(self.width * 0.6), int(self.height * 0.5)),
            (int(self.width * 0.9), self.height)
        ]], dtype=np.int32)
        cv2.fillPoly(roi_mask, roi_points, 255)
        mask = cv2.bitwise_and(mask, roi_mask)
        
        return mask

    def find_dominant_lanes(self, mask):
        """Finds the two most dominant vertical lines representing lanes."""
        edges = cv2.Canny(mask, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 30, minLineLength=40, maxLineGap=120)
        
        if lines is None: return None
        
        # Categorize lines by slope and horizontal position
        left_lanes = []
        right_lanes = []
        
        # Custom mid_x based on video view: The wall is on the left, road is center-right
        # In 1600 width, center road is roughly > 600
        mid_way = int(self.width * 0.4) 
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if abs(x2 - x1) < 1: continue
            slope = (y2 - y1) / (x2 - x1)
            
            # Road lanes usually have a slope between 0.3 and 10
            if abs(slope) < 0.3 or abs(slope) > 10.0: continue
            
            # Higher x: Right lane, Lower x: Left lane (but skip the actual wall at < 400)
            if x1 > mid_way:
                right_lanes.append(line[0])
            elif x1 > 400: # Road boundary, not wall
                left_lanes.append(line[0])
        
        def average_line(lanes):
            if not lanes: return None
            pts = np.array(lanes).reshape(-1, 2)
            # Simple linear fit: x = my + c (since lines are more vertical)
            y = pts[:, 1]
            x = pts[:, 0]
            poly = np.polyfit(y, x, 1)
            # Return line endpoints at top/bottom of ROI
            y_top, y_bot = int(self.height*0.5), self.height
            return (int(np.polyval(poly, y_bot)), y_bot, int(np.polyval(poly, y_top)), y_top)

        l_line = average_line(left_lanes)
        r_line = average_line(right_lanes)
        
        if l_line and r_line:
            # Source points for homography: [bottom-right, bottom-left, top-left, top-right]
            return [(r_line[0], r_line[1]), (l_line[0], l_line[1]), (l_line[2], l_line[3]), (r_line[2], r_line[3])]
        return None

    def compute_perspective_transform(self, corners=None, frame=None):
        """
        Computes Homography. For this specific view, we use a verified fixed anchor.
        """
        if corners is None:
            # Verified anchor for the current CCTV view (Manual Calibration)
            # [Bottom-Right, Bottom-Left, Top-Left, Top-Right]
            corners = [(850, 900), (100, 900), (450, 450), (600, 450)]
            
        self.src_pts = np.float32(corners)
        
        dst_w = 400
        dst_h = 600
        self.dst_pts = np.float32([
            [dst_w, dst_h], [0, dst_h], [0, 0], [dst_w, 0]
        ])
        
        self.M = cv2.getPerspectiveTransform(self.src_pts, self.dst_pts)
        self.Minv = cv2.getPerspectiveTransform(self.dst_pts, self.src_pts)
        return self.M

    def transform_point(self, point):
        """Transforms a point to BEV space."""
        if self.M is None: return point
        px = np.array([[[point[0], point[1]]]], dtype=np.float32)
        dst = cv2.perspectiveTransform(px, self.M)
        return dst[0][0]

    def inverse_transform_point(self, point):
        """Transforms a point from BEV back to image space."""
        if self.Minv is None: return point
        px = np.array([[[point[0], point[1]]]], dtype=np.float32)
        dst = cv2.perspectiveTransform(px, self.Minv)
        return dst[0][0]

    def get_virtual_zones(self, lane_width=400, zone_height=100):
        """
        Generates Z1 and Z2 in BEV space.
        Returns coordinates in original image space.
        """
        # Define zones in BEV ( Bird's Eye coordinates)
        # Z1 is distal (higher in image), Z2 is proximal (lower in image)
        z1_bev = np.array([[0, 200], [lane_width, 200], [lane_width, 200+zone_height], [0, 200+zone_height]], dtype=np.float32)
        z2_bev = np.array([[0, 400], [lane_width, 400], [lane_width, 400+zone_height], [0, 400+zone_height]], dtype=np.float32)
        
        # Project back
        z1_img = cv2.perspectiveTransform(z1_bev.reshape(-1, 1, 2), self.Minv).reshape(-1, 2)
        z2_img = cv2.perspectiveTransform(z2_bev.reshape(-1, 1, 2), self.Minv).reshape(-1, 2)
        
        return z1_img.astype(np.int32), z2_img.astype(np.int32)
