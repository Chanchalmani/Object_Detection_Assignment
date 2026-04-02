# Tracking with YOLOv8 and DeepSORT

This project implements real-time player detection and tracking in basketball videos using **YOLOv8** for object detection and **DeepSORT** for multi-object tracking.

## Features
- Detects players (COCO class `person`) with YOLOv8.
- Filters detections based on confidence and size to reduce noise.
- Tracks players across frames using DeepSORT with persistence and re-identification.
- Outputs a video with bounding boxes and unique IDs.

## Requirements
- Python 3.8 or higher
- Packages listed in `requirements.txt`
- The `input.mp4` was taken from the following Dataset:`https://www.kaggle.com/datasets/atomscott/teamtrack`

## Installation
1. Clone this repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt

## Video Output
- It is recommended to use `VLC Media Player` for viewing the annotated video output