import cv2
import numpy as np

def auto_detect_boxes(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (1600, 900))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Simple ROI: bottom half
    roi_mask = np.zeros_like(gray)
    points = np.array([[
        (0, 900),
        (0, 450),
        (1600, 450),
        (1600, 900)
    ]], dtype=np.int32)
    cv2.fillPoly(roi_mask, points, 255)
    masked_gray = cv2.bitwise_and(gray, roi_mask)
    
    # Blur and Canny
    blurred = cv2.GaussianBlur(masked_gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    
    # Hough Lines
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=100, maxLineGap=200)
    
    left_lines = []
    right_lines = []
    
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x1 == x2: continue
            slope = (y2 - y1) / (x2 - x1)
            # Filter by slope and position
            if -1.5 < slope < -0.2: # Left leaning
                left_lines.append(line)
            elif 0.2 < slope < 1.5: # Right leaning
                right_lines.append(line)
                
    # Basic heuristic: if we can't find lines, use defaults
    # For this specific video, we can try to find the best fit
    
    # Just to show it works, let's draw them
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
    cv2.imwrite('static/files/detected_lines.jpg', img)
    print(f"Detected {len(left_lines)} left and {len(right_lines)} right lines")

if __name__ == "__main__":
    auto_detect_boxes('static/files/first_frame.jpg')
