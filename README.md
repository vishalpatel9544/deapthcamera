## RealSense D435i – Real-Time Object Detection Dashboard
#Overview

This project implements a real-time object detection dashboard using an Intel RealSense D435i camera and YOLOv8, visualized through an interactive Streamlit web interface.

The application provides:

 Live camera feed with bounding boxes

# Detected object details in a dynamic table

 Real-time FPS performance monitoring

 Start /  Stop camera controls

#Features

Real-time object detection using YOLOv8

Smooth Streamlit-based UI

Efficient session state handling

Safe camera start/stop control

Optimized for real-time performance

# Technologies Used
Component	Purpose
Python	Core programming language
OpenCV (cv2)	Drawing bounding boxes and labels
Streamlit	Web-based interactive dashboard
NumPy	Frame and array processing
Pandas	Detection results table
pyrealsense2	Intel RealSense camera streaming
YOLOv8 (Ultralytics)	Object detection model
# Model Initialization
from ultralytics import YOLO

model = YOLO("yolov8n.pt")


Uses YOLOv8 Nano model

Lightweight and fast

Pre-trained on COCO dataset (80 classes)

#Streamlit UI Setup
st.set_page_config(
    page_title="RealSense Object Detection Dashboard",
    layout="wide"
)
st.title("RealSense D435i – Real-Time Object Detection")


Wide layout for better visualization

Clear and descriptive dashboard title

# Layout Structure
col1, col2 = st.columns([2, 1])

Section	Content
Left Column (2x width)	Live annotated video feed
Right Column (1x width)	Detection results table
Bottom Section	FPS counter
# Session State Management
if "run" not in st.session_state:
    st.session_state.run = False

if "pipeline" not in st.session_state:
    st.session_state.pipeline = None

Why Session State?

Maintains camera state across Streamlit reruns

Prevents multiple pipelines from starting

Ensures clean and safe start/stop behavior
Start &  Stop Camera Controls
Start Camera
if st.button(" Start Camera"):
    st.session_state.run = True


Enables frame processing loop

Starts the camera pipeline if not already running

# Stop Camera
if st.button("⏹ Stop Camera"):
    st.session_state.run = False
    if st.session_state.pipeline:
        st.session_state.pipeline.stop()


Safely stops the RealSense pipeline

Releases camera hardware resources

# RealSense Camera Configuration
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(
    rs.stream.color, 640, 480, rs.format.bgr8, 30
)
pipeline.start(config)

Parameter	Value
Resolution	640 × 480
Color Format	BGR
FPS	30
# Main Processing Loop
while st.session_state.run:


Runs continuously while the camera is ON

# Frame Capture
frames = pipeline.wait_for_frames()
color_frame = frames.get_color_frame()


Captures the latest frame from the camera

Ensures valid frame before processing

# YOLO Object Detection
results = model(frame, conf=0.4)


Performs object detection

Confidence threshold set to 40%

Outputs bounding boxes, class IDs, and confidence scores

# Detection Processing

For each detected object:

Extract bounding box coordinates

Retrieve class name and confidence score

Draw bounding box and label on the frame

Store detection details in a list

detections.append({
    "Class": label,
    "Confidence": round(conf, 2),
    "X1": x1,
    "Y1": y1,
    "X2": x2,
    "Y2": y2
})

# Image Display
frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
image_placeholder.image(frame_rgb)


Converts BGR → RGB (Streamlit compatible)

Displays annotated frame in real-time

# Detection Results Table
table_placeholder.dataframe(pd.DataFrame(detections))

Displays:

Object class

Confidence score

Bounding box coordinates

If no objects are detected:

No objects detected

⚡ FPS Calculation
fps = 1 / (time.time() - start_time)


Measures real-time processing speed

Displayed dynamically on the dashboard

# Frame Delay Control
time.sleep(0.03)

Purpose:

Limits CPU usage

Stabilizes FPS

Prevents Streamlit UI overload
