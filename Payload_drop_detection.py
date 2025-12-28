import cv2
import numpy as np
from tensorflow.lite.python.interpreter import Interpreter
import os

# === CONFIG ===
model_path = 'D:/rudra/New folder/final/Payload_drop_detection/best_float32.tflite'
video_path = 'D:/rudra/New folder/final/Payload_drop_detection/test.mov'
output_path = 'annotated_output.mp4'
input_size = 416
class_name = 'target'
conf_threshold = 0.3

# === LOAD TFLITE MODEL ===
interpreter = Interpreter(model_path=model_path)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# === VIDEO CAPTURE SETUP ===
cap = cv2.VideoCapture(video_path)
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30  # fallback if fps is 0
out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_width, frame_height))

print("[INFO] Starting inference...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Preprocess frame
    resized = cv2.resize(frame, (input_size, input_size))
    input_data = np.expand_dims(resized, axis=0).astype(np.float32) / 255.0

    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()

    output = interpreter.get_tensor(output_details[0]['index'])  # shape: (1, N, 6)
    detections = output[0] if len(output.shape) == 3 else output  # handle (1, N, 6) or (N, 6)

    for det in detections:
        if det[4] < conf_threshold:
            continue

        x_center, y_center, width, height, conf, class_conf = det[:6]
        score = conf * class_conf

        # Denormalize bbox coordinates to original frame size
        x_center *= frame_width
        y_center *= frame_height
        width *= frame_width
        height *= frame_height

        x1 = int(x_center - width / 2)
        y1 = int(y_center - height / 2)
        x2 = int(x_center + width / 2)
        y2 = int(y_center + height / 2)

        # Draw bounding box and label
        label = f"{class_name.upper()} ({score:.2f})"
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 255), 2)

    out.write(frame)
    cv2.imshow("Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print(f"[DONE] Output saved to: {os.path.abspath(output_path)}")
