import gradio as gr
import cv2
from ultralytics import YOLO
import numpy as np

TARGET_CLASSES = {"Book", "Mobile phone"}
model = YOLO("models/yolo/yolo_book_phone_v1/best.pt")
model.to("cuda")

def detect(frame, conf_threshold):
    if frame is None:
        return None, "No input"

    # Gradio webcam gives RGB, YOLO expects either RGB or BGR consistently — we'll keep RGB and convert for cv2 drawing
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    frame_bgr = cv2.resize(frame_bgr, (640, 480))
    results = model(frame_bgr, verbose=False)[0]

    detected_labels = []

    for box in results.boxes:
        cls_id = int(box.cls[0])
        cls_name = model.names[cls_id]
        conf = float(box.conf[0])

        if cls_name in TARGET_CLASSES and conf > conf_threshold:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{cls_name} {conf:.2f}"
            cv2.putText(frame_bgr, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            detected_labels.append(label)

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    detection_text = "\n".join(detected_labels) if detected_labels else "No detections"

    return frame_rgb, detection_text

with gr.Blocks(title="Study Focus Detector - Sanity Check") as demo:
    gr.Markdown("## 📚 Study Focus Detector — YOLO Sanity Check")
    gr.Markdown("Detects `book` and `cell phone` using COCO-pretrained YOLOv8")

    with gr.Row():
        with gr.Column(scale=3):
            webcam_input = gr.Image(sources=["webcam"], streaming=True, label="Webcam Feed")
            output_image = gr.Image(label="Detection Output")
        with gr.Column(scale=1):
            conf_slider = gr.Slider(0.1, 0.9, value=0.4, step=0.05, label="Confidence Threshold")
            detection_output = gr.Textbox(label="Detections", lines=6)

    webcam_input.stream(
        fn=detect,
        inputs=[webcam_input, conf_slider],
        outputs=[output_image, detection_output],
        stream_every=0.1,   # process a new frame every 0.1s
        time_limit=None
    )

demo.launch()