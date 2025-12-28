# Payload Drop Point Detection Model

This repository contains the machine learning model for payload drop point detection, developed as part of the AeroTHON 2025 competition conducted by SAE India. This is a standalone ML model repository separated from the main drone project for easier understanding and testing.

## About AeroTHON

This model was created for the AeroTHON Drone Project 2025, a competition organized by SAE India. The complete drone software system can be found in the main repository:

https://github.com/rangabharathkumar/AeroTHON_Drone_project_2k25

The main repository contains all the drone control software, hardware integration, and mission planning systems. This repository focuses specifically on the payload drop point detection machine learning model for identifying safe and accurate payload delivery zones.

## Project Overview

The payload drop point detection model is designed to identify and validate payload drop zones from aerial drone footage. The model uses YOLOv8 architecture trained on a custom dataset to detect target areas where payloads should be delivered during disaster response missions.

## Model Architecture

This project uses a custom-trained YOLOv8 model optimized for payload drop point detection:

- **Architecture**: YOLOv8n (nano variant)
- **Training Dataset**: Custom payload drop detection dataset from Roboflow
- **Framework**: Ultralytics YOLO
- **Model Formats**: PyTorch (.pt) and TensorFlow Lite (.tflite)
- **Input Size**: 416x416 pixels
- **Training Epochs**: 30
- **Batch Size**: 32
- **Use Case**: Real-time detection of payload drop zones for autonomous delivery

## Repository Contents

- `paylopad_drop_detection.py` - Complete training and inference script (Google Colab compatible)
- `Payload_drop_detection.py` - Standalone inference script for local deployment
- `paylopad_drop_detection.ipynb` - Jupyter notebook with training pipeline
- `payload_drop_detection_model.pt` - Trained YOLOv8 model weights (PyTorch format)
- `payload_ drop_det_ model.tflite` - Optimized TensorFlow Lite model for edge deployment
- `Dataset.zip` - Custom training dataset with annotations
- `test.mov` - Sample test video for model evaluation
- `annotated_output.mp4` - Processed output video with detection annotations

## Model Features

- Real-time payload drop zone detection on video streams
- Bounding box visualization with confidence scores
- Optimized TFLite model for Raspberry Pi deployment
- Low latency inference suitable for drone applications
- Configurable confidence threshold for detection filtering
- Frame-by-frame processing with annotation overlay
- Normalized coordinate system for accurate positioning

## Requirements

```
ultralytics
opencv-python
numpy
tensorflow-lite
roboflow
```

For edge device deployment:
```
tflite-runtime
opencv-python
numpy
```

## Installation

Install the required dependencies:

```bash
pip install ultralytics opencv-python numpy roboflow
```

For TensorFlow Lite inference on edge devices:
```bash
pip install tflite-runtime opencv-python numpy
```

## Usage

### Training the Model

The model was trained using Google Colab with the following configuration:

```python
from ultralytics import YOLO

model = YOLO('yolov8n.yaml')
model.train(
    data='data.yaml',
    epochs=30,
    imgsz=416,
    batch=32,
    device=0
)
```

### Running Inference with TFLite Model

To run payload drop detection on a video file:

```python
python Payload_drop_detection.py
```

Make sure to update the following paths in the script:
- `model_path`: Location of your TFLite model file
- `video_path`: Path to your input video
- `output_path`: Desired location for the output video
- `conf_threshold`: Confidence threshold for detections (default: 0.3)

### Using the Model in Your Code

```python
import cv2
import numpy as np
from tensorflow.lite.python.interpreter import Interpreter

# Load TFLite model
interpreter = Interpreter(model_path='payload_ drop_det_ model.tflite')
interpreter.allocate_tensors()

# Run inference on frame
resized = cv2.resize(frame, (416, 416))
input_data = np.expand_dims(resized, axis=0).astype(np.float32) / 255.0
interpreter.set_tensor(input_details[0]['index'], input_data)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])
```

## Training Details

- **Dataset Source**: Roboflow workspace (custom annotated dataset)
- **Training Platform**: Google Colab with GPU acceleration
- **Input Resolution**: 416x416 pixels
- **Optimizer**: Adam (default YOLOv8 settings)
- **Data Augmentation**: Built-in YOLOv8 augmentation pipeline
- **Export Format**: TensorFlow Lite (float32) for edge deployment

## Testing

A sample test video (`test.mov`) is included in the repository for evaluation purposes. The model processes the video frame by frame and outputs an annotated video showing detected payload drop zones with bounding boxes and confidence scores.

## Integration with Drone System

This model is integrated with the main drone system for:

- **Payload Delivery**: Identifying precise drop zones for medical supplies and emergency equipment
- **Target Validation**: Confirming safe landing areas before payload release
- **Mission Coordination**: Real-time detection during autonomous delivery missions
- **Drop Confirmation**: Validating successful payload deployment

The model outputs are used by the drone's servo control system to trigger payload release at the optimal location.

For complete system integration and deployment instructions, refer to the main drone project repository.

## Performance

The YOLOv8n model provides:
- Fast inference speed suitable for real-time applications
- High accuracy on custom payload drop zone dataset
- Low computational requirements optimized for Raspberry Pi
- Efficient TFLite conversion for edge deployment
- Configurable confidence thresholds for precision control

## Model Export

The model has been exported to TensorFlow Lite format for efficient deployment on edge devices:

```python
model.export(format='tflite')
```

This creates a float32 TFLite model optimized for Raspberry Pi and similar platforms.

## Related Repositories

This is one of three ML models used in the AeroTHON drone project:

1. **Disaster Detection Model**
   - https://github.com/rangabharathkumar/Disaster_detection_model.git

2. **Helipad/Target Detection Model**
   - https://github.com/rangabharathkumar/Object_Detection_model.git

3. **Payload Drop Point Detection Model** (this repository)
   - https://github.com/rangabharathkumar/Payload_Drop_Point_Detection_Model.git

## Notes

- This repository contains the ML model, training code, dataset, and test results
- For complete drone system functionality, hardware integration is required
- The TFLite model is optimized for deployment on Raspberry Pi
- Output video format is MP4 with mp4v codec
- Press 'q' during video playback to stop processing early
- Confidence threshold can be adjusted based on deployment requirements

## Author

Rangabharath Kumar

## Competition

AeroTHON 2025 - SAE India

## License

This project was developed for the AeroTHON competition organized by SAE India.
