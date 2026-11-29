# Emotion Detection Using Deep Learning

A Flask web application for facial emotion recognition using TensorFlow/Keras and the FER-2013 dataset.

## Features

- CNN-based emotion classification
- Flask web interface
- REST API endpoints
- Upload an image or use live webcam detection
- OpenCV face detection and preprocessing
- Data augmentation and fine-tuning support
- Docker support

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python app.py
```

Open `http://localhost:5000`.

## Download and Train

```bash
python scripts/download_data.py
python scripts/train.py
```

Place the resulting model at `models/emotion_model.h5` or set `MODEL_PATH` in `.env`.

## API

- `GET /api/health` — service status
- `POST /api/predict` — image field: `image`

Example:

```bash
curl -F "image=@photo.jpg" http://localhost:5000/api/predict
```

## Docker

```bash
docker build -t emotion-detection-app .
docker run --rm -p 5000:5000 emotion-detection-app
```
