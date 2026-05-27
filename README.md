# 🎭 Real-Time Face Recognition System (InsightFace + SVM)

![Python](https://img.shields.io/badge/Python-3.10-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)
![ONNX Runtime](https://img.shields.io/badge/ONNXRuntime-GPU-orange.svg)
![Machine Learning](https://img.shields.io/badge/Model-ResNet50%20%7C%20SVM-red.svg)

A robust, real-time face recognition system optimized for GPU acceleration. This project leverages **InsightFace (ArcFace/ResNet50)** to extract high-quality 512-dimensional facial embeddings and a **Support Vector Machine (SVM)** classifier for fast and accurate identity recognition.

## ✨ Key Features
* **State-of-the-art Feature Extraction:** Utilizes the `buffalo_l` model (ResNet50 + ArcFace) for highly accurate face detection and alignment.
* **GPU Accelerated:** Fully configured for NVIDIA GPUs (RTX 40-series ready) using `onnxruntime-gpu`, achieving real-time FPS on live camera feeds.
* **End-to-End Pipeline:** Includes built-in modules for automated dataset collection (face registration), model training, and real-time attendance tracking.
* **Anti-Spoofing & Unknown Rejection:** Uses probability thresholding to accurately reject unregistered faces (labeled as `Unknown`).

## 🛠️ Prerequisites

To run this project with GPU acceleration, ensure your system meets the following environment constraints (specifically tested on CUDA 11.8):

* **NVIDIA GPU** with latest drivers.
* **CUDA Toolkit:** Version `11.8`
* **cuDNN:** Version `8.9.x` (for CUDA 11.x)
* **Zlib:** `zlibwapi.dll` placed in the CUDA `bin` directory.

## 📦 Installation

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/](https://github.com/)DungTran206/face_attendance_system.git
   cd DungTran206

2. **Install dependencies:**
(Note: onnxruntime-gpu==1.16.3 is strictly required to maintain compatibility with CUDA 11.x).
pip install -r requirements.txt

## Model Architecture & Pipeline
Detection: InsightFace (det_10g.onnx) detects faces and provides bounding boxes.

Alignment: 2D/3D landmarks are used to align the face crop.

Embedding: The aligned face is passed through ResNet50 (w600k_r50.onnx) to output a normalized 512-D feature vector.

Classification: A Linear SVM calculates the probability of the vector belonging to a registered class. If the max_prob < 0.85, it defaults to Unknown.