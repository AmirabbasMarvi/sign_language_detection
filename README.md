# 🤟 Sign Language Detection using Computer Vision

This project uses **Computer Vision** and **Machine Learning** techniques to recognize hand gestures representing sign language letters in **real-time** through a webcam.

---

## 🧠 Overview

The project consists of four main stages:

1. **Data Collection** – capture hand gesture images using the webcam  
2. **Feature Extraction** – extract hand keypoints using MediaPipe  
3. **Model Training** – train a Random Forest classifier  
4. **Real-Time Prediction** – detect and display the predicted sign in real-time

---

## 🧰 Technologies & Libraries

Developed with **Python**, using the following libraries:

- `opencv-python`
- `mediapipe`
- `numpy`
- `pickle`
- `scikit-learn`
- `os`

Install dependencies:
```bash
pip install opencv-python mediapipe numpy scikit-learn

