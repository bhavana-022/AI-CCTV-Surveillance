# AI-Powered Surveillance System

## Project Overview
This project is an AI-powered surveillance system designed to automatically detect behavioral anomalies in video feeds. It leverages YOLOv8 for object and person detection, tracks their movements, and identifies suspicious activities such as:

- **Loitering** – a person staying in one area for an unusual amount of time  
- **Abandoned Objects** – objects left unattended for a long duration  

Alerts are logged with **timestamps** and **locations**, and a **Gradio dashboard** displays processed videos and real-time alerts.

This system is designed to reduce reliance on manual monitoring, improve accuracy, and scale to multiple video feeds or CCTV simulations.

---

## Key Features
- **Automated Detection:** YOLOv8 detects people and objects in uploaded video files.  
- **Behavioral Analysis:** Tracks objects and applies ML-based classification to detect loitering and abandoned objects.  
- **Human-readable Logs:** CSV files include timestamps, behavior type, and object coordinates.  
- **Gradio Dashboard:** Upload videos, view processed results, and see anomaly alerts in one interface.  
- **Extensible ML:** Optional ML models improve detection accuracy and reduce false positives.  
- **Cross-platform:** Implemented in Python using OpenCV, YOLOv8, and scikit-learn.  

---

## Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/AI-Surveillance-System.git
cd AI-Surveillance-System

Create a Python virtual environment (optional but recommended)

python -m venv venv
# Linux/Mac
source venv/bin/activate
# Windows
venv\Scripts\activate


Install dependencies

pip install -r requirements.txt


Required packages include:

torch

ultralytics (YOLOv8)

opencv-python

scikit-learn

gradio

Usage

Run the application

python app.py


Gradio Interface

Upload a video file (.mp4)

Click Submit

Processed video with bounding boxes and alert log will appear

Alerts are saved in log.csv

CSV Log Example

timestamp, behavior, location
2025-10-28 04:04:30, Loitering, (14, 74)
2025-10-28 04:05:03, Abandoned, (424, 36)

Machine Learning Enhancement

A RandomForest classifier is used to analyze object trajectories and improve detection accuracy.

Features used include:

Average speed

Movement variance

Distance from entry

Time in frame

This ML model reduces false positives and adapts to complex scenes.

Project Structure
AI-Surveillance-System/
│
├─ app.py                  # Main application
├─ behavior_classifier.pkl  # Pre-trained ML classifier
├─ requirements.txt        # Python dependencies
├─ README.md
├─ flagged/                # Directory for uploaded & processed videos
│
└─ log.csv                 # Log of detected anomalies

Future Enhancements

Real-time multi-camera streaming

Synthetic video generation for rare scenarios using GANs

Dashboard improvements: show live alerts without refreshing

Extended anomaly classification: unusual movements, intrusion detection

References

YOLOv8: https://github.com/ultralytics/ultralytics

UCSD Anomaly Detection Dataset: http://www.svcl.ucsd.edu/projects/anomaly/dataset.htm

Avenue Dataset: https://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/index.html

License

This project is open-source and free for educational and research purposes.