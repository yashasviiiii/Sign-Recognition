[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

# Sign Language Recognition Using CNNs and OpenCV

A real-time American Sign Language (ASL) alphabet recogniser built from scratch using Convolutional Neural Networks and OpenCV.

> A practical walkthrough of building a real-time ASL alphabet recogniser — dataset, CNN architecture with the underlying math, and live webcam inference using OpenCV.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Dependencies](#dependencies)
- [CNN Architecture](#cnn-architecture)
- [Region of Interest (ROI)](#region-of-interest-roi)
- [How It Works](#how-it-works)
- [How to Run](#how-to-run)
- [Results](#results)
- [Tools](#tools)

---

## Overview

This project builds a sign language detection model based on Convolutional Neural Networks (CNNs) that can classify 26 distinct ASL hand shapes (A–Z) in real time using a webcam feed via OpenCV.

The system is built on three core pillars:

| Pillar | Description |
|--------|-------------|
| **Dataset** | 28×28 grayscale images of ASL alphabet hand signs |
| **CNN Model** | Custom CNN architecture trained to classify 26 hand shapes |
| **OpenCV** | Real-time video capture, ROI selection, and live inference |

---

## Dataset

The project uses the [Sign Language MNIST](https://www.kaggle.com/datamunge/sign-language-mnist) dataset — a drop-in replacement for the classic MNIST dataset, adapted for hand gesture recognition.

- **Format**: 28×28 grayscale images
- **Classes**: 26 ASL alphabet letters (A–Z)
- **Style**: MNIST-format CSV files with pixel values

---

## Dependencies

```
tensorflow
keras
opencv-python
numpy
```

Install via:

```bash
pip install -r requirements.txt
```

---

## CNN Architecture

The model uses a custom Convolutional Neural Network. Here is the general architecture:

```
Input (28×28×1 grayscale image)
        │
        ▼
Conv2D (32 filters, 3×3, ReLU)   ← Feature extraction
        │
        ▼
MaxPooling2D (2×2)                ← Down-sampling
        │
        ▼
Conv2D (64 filters, 3×3, ReLU)   ← Deeper feature extraction
        │
        ▼
MaxPooling2D (2×2)
        │
        ▼
Flatten
        │
        ▼
Dense (128, ReLU)                 ← Fully connected layer
        │
        ▼
Dropout (0.5)                     ← Regularisation
        │
        ▼
Dense (26, Softmax)               ← Output: 26 ASL classes
```

### Key Concepts

**Convolutional Layer**

A filter (kernel) slides over the input image computing dot products:

```
Output(i,j) = Σ Σ Input(i+m, j+n) × Kernel(m, n) + bias
```

This extracts spatial features like edges, curves, and shapes — exactly what differentiates hand signs.

**ReLU Activation**

```
f(x) = max(0, x)
```

Introduces non-linearity, allowing the network to learn complex patterns.

**MaxPooling**

Reduces spatial dimensions by taking the maximum value in each pool window, making the model invariant to small translations.

**Softmax Output**

Converts raw scores to probabilities across all 26 classes:

```
P(class_i) = exp(z_i) / Σ exp(z_j)
```

**Model Performance: ~94% accuracy** on the test set.

---

## Region of Interest (ROI)

To perform real-time recognition, the system defines a fixed **Region of Interest (ROI)** — a rectangular box drawn on the webcam frame. The user places their hand within this box, and only that portion of the frame is passed to the model for prediction.

**Why ROI?**
- Reduces background noise
- Focuses computation on the hand only
- Improves prediction accuracy and processing speed

```python
# Example ROI extraction in OpenCV
roi = frame[100:300, 100:300]          # Crop the ROI
roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
roi_resized = cv2.resize(roi_gray, (28, 28))
roi_normalized = roi_resized / 255.0
roi_input = roi_normalized.reshape(1, 28, 28, 1)
prediction = model.predict(roi_input)
```

---

## How It Works

1. **Webcam feed** is captured frame-by-frame using OpenCV.
2. A fixed **ROI box** is overlaid on the frame — the user places their hand inside it.
3. The ROI is extracted, converted to **grayscale**, resized to **28×28**, and normalised.
4. The preprocessed image is passed through the trained **CNN model**.
5. The predicted ASL letter is **displayed on screen** in real time.

---

## How to Run

**Run the real-time webcam demo:**

```bash
python ROIinOpenCV.py
```

**Train the CNN model (Keras):**

```bash
python cnn.py
```

**PyTorch implementation:**

See `sign_language_pytorch.ipynb` for a PyTorch-based implementation.

**Notebooks (Google Colab):**

- `ASL.ipynb` — Basic ASL recognition
- `ASL2.ipynb` — Improved version
- `ASLwithCNN.ipynb` — Full CNN pipeline

---

## Results

![Demo Screenshot](https://user-images.githubusercontent.com/29236532/55287090-3f2a2c00-53c2-11e9-92ac-2b04f391b06d.png)

- **Test Accuracy**: ~94%
- **Inference**: Real-time via webcam
- **Platform**: Tested on Google Colab and local machines

---

## Tools

- **Google Colab** — Model training
- **Keras / TensorFlow** — Deep learning framework
- **OpenCV** — Real-time video capture and ROI processing
- **PyTorch** — Alternative implementation
