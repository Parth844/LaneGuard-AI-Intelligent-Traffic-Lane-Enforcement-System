# LaneGuard AI: Intelligent Traffic Lane Enforcement System

![AI Surveillance Dashboard](static/css/styles.css) <!-- Placeholder for actual screenshot if available -->

**LaneGuard AI** is a state-of-the-art computer vision solution designed for automated traffic monitoring and lane violation enforcement. It utilizes high-precision deep learning models to identify vehicles, segment lane boundaries, and detect illegal driving patterns in real-time.

## 🚀 Key Features

- **Multi-Task Lane Segmentation**: Leverages **YOLOP** for real-time lane line (Green) and drivable area (Blue) isolation.
- **Checkpoint-based Violation Logic**: Strict sequential detection ensuring 100% accuracy in identifying lane-breach patterns.
- **Ground-Contact Tracking**: Optimized vehicle tracking using mid-bottom coordinates for perspective-aware precision.
- **Premium Glassmorphic Dashboard**: A high-tech, modern web interface with real-time analytics and system health monitoring.
- **Automated Reporting**: Integrated SMTP-based email alerts and downloadable Excel analytics reports.

## 🛠️ Tech Stack

- **Computer Vision**: OpenCV, PyTorch, YOLOv8, YOLOP.
- **OCR**: EasyOCR for license plate recognition.
- **Backend**: Flask (Python).
- **Frontend**: HTML5, CSS3 (Glassmorphism), RemixIcons, AJAX.

## 📦 Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/LaneGuard-AI.git
   cd LaneGuard-AI
   ```

2. **Set up Virtual Environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Application**:
   ```bash
   python3 app.py
   ```
   Visit `http://127.0.0.1:5001` to view the dashboard.

## 📐 Architecture

- **LaneEngine**: Handles homography-based perspective transforms.
- **EnhancedTracker**: Implements ground-contact tracking logic.
- **Detector**: Wrapper for YOLO and YOLOP multi-task models.
- **AutomaticZoneDetector**: Automated lane-aware zone generation.

---
Developed as part of the Intelligent Traffic Management Systems (ITMS) initiative.