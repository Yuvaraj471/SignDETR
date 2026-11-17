# 🤟 Sign Language Detection Using DETR Transformers

### Real-Time Sign Language Detection Using Deep Learning and Computer Vision

This project explores the implementation and training of a **DETR (DEtection TRansformer)** model from scratch for basic sign language detection.

It uses Transformer-based object detection to identify sign language gestures from images and real-time webcam input.

The project focuses on dataset preparation, image annotation, model training, evaluation, and real-time detection using computer vision.

---

## 📌 Table of Contents

- Overview
- Key Features
- System Architecture
- Working Flow
- Technology Stack
- Dataset Annotation
- Model Training
- Model Testing
- Real-Time Detection
- Installation & Setup
- Project Structure
- Resources
- Author

---

## 🚀 Key Features

- DETR Transformer-based object detection.
- Custom dataset preparation and annotation.
- Image labeling using Label Studio.
- Training a detection model from scratch.
- Model evaluation using test datasets.
- Real-time sign detection using OpenCV.
- Webcam-based gesture recognition.
- Custom-trained model checkpoint support.

---

## 🏗️ System Architecture

The following diagram represents the overall workflow of the sign language detection system.

```mermaid
flowchart TD
    A["Sign Language Dataset"] --> B["Dataset Preparation"]
    B --> C["Image Annotation"]
    C --> D["Label Studio"]
    D --> E["Annotated Dataset"]
    E --> F["DETR Model"]
    F --> G["Model Training"]
    G --> H["Trained Model Checkpoint"]
    H --> I["Model Evaluation"]
    H --> J["Real-Time Detection"]
    I --> K["Detection Results"]
    J --> L["Webcam Input"]
    L --> M["Detected Sign Gestures"]
```

### Architecture Explanation

1. Dataset images are collected and prepared.
2. Images are annotated using Label Studio.
3. The annotated dataset is used for DETR model training.
4. The trained model is saved as a checkpoint.
5. The checkpoint is used for testing and real-time detection.
6. OpenCV captures webcam input for real-time detection.

---

## 🔄 Project Workflow

The project follows four major stages:

```mermaid
flowchart TD
    A(["Start"]) --> B["Environment Setup"]
    B --> C["Install Dependencies"]
    C --> D["Prepare Dataset"]
    D --> E["Label Images"]
    E --> F["Create Checkpoints Folder"]
    F --> G["Train DETR Model"]
    G --> H["Save Model Checkpoint"]
    H --> I{"Choose Execution Mode"}
    I --> J["Test on Test Dataset"]
    I --> K["Real-Time Webcam Detection"]
    J --> L["Evaluate Results"]
    K --> M["Visualize Detection"]
    L --> N(["End"])
    M --> N
```

---

## 🏷️ Dataset Annotation

Dataset annotation is an important step in training the DETR object detection model.

**Label Studio** is used to annotate images and assign labels to the sign language gestures.

### Annotation Process

1. Install Label Studio.
2. Launch the annotation interface.
3. Create a new project.
4. Import the dataset.
5. Configure the labeling setup.
6. Annotate the images.
7. Submit the annotations.

### Useful Keyboard Shortcuts

| Shortcut | Action |
|---|---|
| `CTRL + ENTER` | Submit annotation |
| Enter | Select the label number |

---

## 🤖 DETR Model Training

The project uses a DETR Transformer architecture for object detection.

### Training Workflow

```mermaid
flowchart TD
    A["Annotated Dataset"] --> B["Data Loading"]
    B --> C["Image Preprocessing"]
    C --> D["DETR Transformer"]
    D --> E["Object Detection Predictions"]
    E --> F["Loss Calculation"]
    F --> G["Model Optimization"]
    G --> H["Trained Model"]
    H --> I["Save Checkpoint"]
```

### Training Steps

**Step 1: Create Checkpoints Folder**

```bash
mkdir checkpoints
```

**Step 2: Start Model Training**

```bash
uv run src/train.py
```

The training pipeline runs and saves model checkpoints for later testing and real-time detection.

---

## 🧪 Model Testing

After training, the model can be evaluated using the test dataset.

### Testing Steps

1. Open `test.py`.
2. Update the checkpoint parameter to point to your trained model.
3. Run the testing script.

```bash
uv run src/test.py
```

This allows you to test the trained DETR model on your test dataset.

---

## 📷 Real-Time Sign Language Detection

The project also supports real-time detection through a webcam using OpenCV.

### Real-Time Detection Workflow

```mermaid
flowchart TD
    A["Webcam"] --> B["Capture Video Frame"]
    B --> C["Image Preprocessing"]
    C --> D["Load Trained DETR Checkpoint"]
    D --> E["Object Detection"]
    E --> F["Draw Detection Results"]
    F --> G["Display Output"]
    G --> B
```

### Running Real-Time Detection

1. Open `realtime.py`.
2. Update the checkpoint parameter.
3. Check the camera index in `cv2.VideoCapture()`.
4. Run the script.

```bash
uv run src/realtime.py
```

**Note:** You may need to change the camera index in `cv2.VideoCapture()` depending on your webcam configuration.

---

## 🛠️ Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python |
| Object Detection | DETR |
| Deep Learning | PyTorch |
| Computer Vision | OpenCV |
| Image Annotation | Label Studio |
| Package Management | UV |
| Model Storage | PyTorch Checkpoints |

---

## ⚙️ Installation & Setup

### Prerequisites

- Python
- Git
- UV package manager
- Webcam (for real-time detection)

### Step 1: Install UV

```bash
pip install uv
```

### Step 2: Clone the Repository

```bash
git clone https://github.com/nicknochnack/SignDETR .
```

### Step 3: Install Dependencies

```bash
uv sync
```

This installs the dependencies defined in the project configuration.

---

## 📂 Project Structure

```text
SignDETR/
│
├── src/
│   ├── train.py
│   ├── test.py
│   └── realtime.py
│
├── checkpoints/
│   └── model_checkpoint.pt
│
├── data/
│   └── dataset/
│
├── pyproject.toml
├── uv.lock
└── README.md
```

*The structure above illustrates the main project components. Actual dataset and utility folder names may vary.*

---

## 📚 Useful Resources

- **DETR Walkthrough:** [Facebook Research DETR Demo](https://colab.research.google.com/github/facebookresearch/detr/blob/colab/notebooks/detr_demo.ipynb)
- **Original Project Repository:** [Nick Renotte – SignDETR](https://github.com/nicknochnack/SignDETR)
- **Label Studio:** [Official Documentation](https://labelstud.io/guide/)

---

## 🎯 Project Objectives

- Explore Transformer-based object detection.
- Understand DETR architecture and its training process.
- Develop a custom sign language detection model.
- Learn image annotation and dataset preparation.
- Implement real-time object detection using computer vision.
- Gain practical experience in deep learning and computer vision.

---

## 👨‍💻 Author

**Yuvaraj D**

AI & Data Science | Artificial Intelligence | Computer Vision | Deep Learning

GitHub: [Yuvaraj471](https://github.com/Yuvaraj471)

---

## 📄 Credits & License

This project is based on the SignDETR implementation by **Nick Renotte**.

Original Repository: https://github.com/nicknochnack/SignDETR

Please refer to the original repository for its licensing terms.
