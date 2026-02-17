import cv2
import streamlit as st
import pandas as pd
import time
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO


model = YOLO("yolov8n.pt")


st.set_page_config(page_title="RealSense Object Detection Dashboard", layout="wide")
st.title("📷 RealSense D435i – Real-Time Object Detection")

col1, col2 = st.columns([2, 1])
image_placeholder = col1.empty()
table_placeholder = col2.empty()
fps_placeholder = st.empty()

if "run" not in st.session_state:
    st.session_state.run = False

if "pipeline" not in st.session_state:
    st.session_state.pipeline = None


col_btn1, col_btn2 = st.columns(2)

with col_btn1:
    if st.button("▶ Start Camera"):
        st.session_state.run = True





with col_btn2:
    if st.button("⏹ Stop Camera"):
        st.session_state.run = False
        if st.session_state.pipeline:
            st.session_state.pipeline.stop()
            st.session_state.pipeline = None


if not st.session_state.run:
    st.info("Click ▶ Start Camera")
    st.stop()


if st.session_state.pipeline is None:
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)
    st.session_state.pipeline = pipeline


while st.session_state.run:
    start_time = time.time()

    frames = st.session_state.pipeline.wait_for_frames()
    color_frame = frames.get_color_frame()

    if not color_frame:
        continue

    frame = np.asanyarray(color_frame.get_data())

    results = model(frame, conf=0.4)
    detections = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = model.names[cls]

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{label} {conf:.2f}",
                (x1, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

            detections.append({
                "Class": label,
                "Confidence": round(conf, 2),
                "X1": x1,
                "Y1": y1,
                "X2": x2,
                "Y2": y2
            })

    
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image_placeholder.image(frame_rgb, use_container_width=True)


    if detections:
        table_placeholder.dataframe(pd.DataFrame(detections), use_container_width=True)
    else:
        table_placeholder.info("No objects detected")

    fps = 1 / (time.time() - start_time)
    fps_placeholder.markdown(f"### FPS: `{fps:.2f}`")

    time.sleep(0.03) 
