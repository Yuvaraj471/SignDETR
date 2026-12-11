 <div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Courier+New&weight=900&size=13&duration=1800&pause=500&color=FF6B00&center=true&vCenter=true&width=650&lines=YUVARAJ471+PRESENTS...;INITIALIZING+SIGNDETR;LOADING+TRANSFORMER+VISION+ENGINE;REAL-TIME+GESTURE+DETECTION+ONLINE" />

# `SIGN.DETECT`

### `REAL-TIME SIGN LANGUAGE DETECTION USING DETR TRANSFORMERS`

[![Python](https://img.shields.io/badge/LANGUAGE-PYTHON-FF6B00?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/DEEP_LEARNING-PYTORCH-FF6B00?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/VISION-OPENCV-FF6B00?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![DETR](https://img.shields.io/badge/MODEL-DETR_TRANSFORMER-FF6B00?style=for-the-badge)](https://github.com/facebookresearch/detr)

```text
╔══════════════════════════════════════════════════╗
║                                                  ║
║        [ TRANSFORMER VISION SYSTEM ]             ║
║                                                  ║
║     CAPTURE  //  RECOGNIZE  //  DETECT           ║
║                                                  ║
╚══════════════════════════════════════════════════╝
```

**[ SOURCE CODE ](https://github.com/Yuvaraj471/SignDETR)** · **[ ORIGINAL IMPLEMENTATION ](https://github.com/nicknochnack/SignDETR)** · **[ DEVELOPER ](https://www.linkedin.com/in/yuvaraj-d-96a105398/)**

`SYSTEM ID: SGD-001` `BUILD: 1.0` `MODE: DEEP LEARNING`

</div>

---

<div align="center">

### `01 // SYSTEM OVERVIEW`

**BRINGING HAND GESTURES INTO THE WORLD OF COMPUTER VISION.**

</div>

Sign.Detect is a deep learning and computer vision project focused on detecting basic sign language gestures using a DETR (DEtection TRansformer) object detection model.

Built using Python, PyTorch, and OpenCV, the project explores the complete object detection workflow, including dataset preparation, image annotation, model training, evaluation, and real-time webcam inference.

The system uses a trained DETR model to identify configured gesture classes and visualize detected regions through bounding boxes.

```text
SIGN LANGUAGE IMAGES
        |
        v
DATASET PREPARATION
        |
        v
IMAGE ANNOTATION
        |
        v
DETR TRANSFORMER
        |
        v
MODEL TRAINING
        |
        v
TRAINED CHECKPOINT
        |
        v
REAL-TIME DETECTION
        |
        v
GESTURE VISUALIZATION
```

> From annotated images to real-time gesture detection — exploring the power of Transformer-based computer vision.

---

<div align="center">

### `02 // CORE SYSTEM MODULES`

`THE DEEP LEARNING PIPELINE`

</div>

| MODULE | COMPONENT | FUNCTION |
|:---:|---|---|
| 01 | Dataset Preparation | Organizes images for model training |
| 02 | Image Annotation | Labels gesture regions using Label Studio |
| 03 | Data Preprocessing | Resizes and prepares images |
| 04 | DETR Model | Performs Transformer-based object detection |
| 05 | Training Engine | Trains the model using annotated data |
| 06 | Checkpoint Manager | Saves trained model weights |
| 07 | Model Evaluation | Tests detection performance |
| 08 | Webcam Inference | Processes live camera frames |
| 09 | Detection Visualizer | Displays predicted classes and bounding boxes |

---

<div align="center">

### `03 // SYSTEM ARCHITECTURE`

`FROM DATASET TO LIVE DETECTION`

</div>

```mermaid
flowchart TD
    A["SIGN LANGUAGE DATASET"] --> B["DATASET PREPARATION"]
    B --> C["IMAGE ANNOTATION"]
    C --> D["LABEL STUDIO"]
    D --> E["ANNOTATED DATASET"]
    E --> F["DETR MODEL"]
    F --> G["MODEL TRAINING"]
    G --> H["TRAINED CHECKPOINT"]
    H --> I["MODEL EVALUATION"]
    H --> J["REAL-TIME DETECTION"]
    I --> K["TEST RESULTS"]
    J --> L["WEBCAM INPUT"]
    L --> M["DETECTED GESTURES"]
```

### Architecture explanation

1. Collect and organize the sign language image dataset.
2. Annotate gesture regions using Label Studio.
3. Prepare the annotated data for model training.
4. Train the DETR-based object detection model.
5. Save the trained model checkpoint.
6. Evaluate the model using test images.
7. Load the trained checkpoint for webcam inference.
8. Visualize detected gestures with bounding boxes.

---

<div align="center">

### `04 // DATASET ANNOTATION`

`TEACHING THE MODEL WHAT TO DETECT`

</div>

Dataset annotation is an important stage in object detection. Each training image needs labels and bounding boxes that identify the location of the target gesture.

**Label Studio** is used to create annotations and prepare the dataset for training.

### Annotation workflow

1. Install and launch Label Studio.
2. Create a new annotation project.
3. Import the image dataset.
4. Configure the labeling interface.
5. Draw bounding boxes around the target gestures.
6. Assign the appropriate class labels.
7. Submit and export the annotations.

### Useful keyboard shortcuts

| SHORTCUT | ACTION |
|---|---|
| `CTRL + ENTER` | Submit annotation |
| `ENTER` | Confirm the selected label where supported |

---

<div align="center">

### `05 // DETR TRANSFORMER ENGINE`

`OBJECT DETECTION POWERED BY ATTENTION`

</div>

The project uses DETR, a Transformer-based object detection architecture.

DETR combines a convolutional feature extractor with Transformer-based processing to predict object classes and bounding boxes.

### Training architecture

```mermaid
flowchart TD
    A["ANNOTATED DATASET"] --> B["DATA LOADING"]
    B --> C["IMAGE PREPROCESSING"]
    C --> D["FEATURE EXTRACTION"]
    D --> E["TRANSFORMER ENCODER / DECODER"]
    E --> F["OBJECT QUERIES"]
    F --> G["CLASS & BOX PREDICTIONS"]
    G --> H["LOSS CALCULATION"]
    H --> I["MODEL OPTIMIZATION"]
    I --> J["TRAINED MODEL"]
    J --> K["SAVE CHECKPOINT"]
```

### Training process

**STEP 01 — Prepare checkpoint directory**

```bash
mkdir checkpoints
```

**STEP 02 — Start model training**

```bash
uv run src/train.py
```

The training pipeline processes the annotated dataset, optimizes the model, and saves checkpoints for subsequent testing and inference.

*The training command assumes the repository's training script is available at `src/train.py`.*

---

<div align="center">

### `06 // MODEL EVALUATION`

`TEST THE TRAINED DETECTION MODEL`

</div>

After training, the model can be evaluated using a separate test dataset.

### Testing workflow

1. Open the testing script.
2. Configure the path to the trained checkpoint.
3. Load the test dataset.
4. Run the evaluation process.
5. Review the model's detection results.

**Execute the testing script**

```bash
uv run src/test.py
```

This stage helps assess how the trained model performs on images that were not used during training.

---

<div align="center">

### `07 // REAL-TIME DETECTION`

`LIVE CAMERA // TRANSFORMER INFERENCE`

</div>

The project supports real-time gesture detection using a webcam and OpenCV.

The camera captures video frames, which are preprocessed and passed to the trained DETR model. The model predicts gesture classes and bounding boxes, which are then visualized on the live video feed.

### Real-time inference architecture

```mermaid
flowchart TD
    A["WEBCAM INPUT"] --> B["CAPTURE VIDEO FRAME"]
    B --> C["IMAGE PREPROCESSING"]
    C --> D["LOAD TRAINED CHECKPOINT"]
    D --> E["DETR INFERENCE"]
    E --> F["CLASS & BOX PREDICTIONS"]
    F --> G["RESCALE BOUNDING BOXES"]
    G --> H["DRAW DETECTION RESULTS"]
    H --> I["DISPLAY LIVE OUTPUT"]
    I --> B
```

### Launch real-time detection

**STEP 01 — Open the real-time detection script**

Configure the model checkpoint path.

**STEP 02 — Configure camera input**

Check the camera index in `cv2.VideoCapture()`.

**STEP 03 — Run the detection script**

```bash
uv run src/realtime.py
```

The application opens the camera feed and displays the model's detection results.

**Camera configuration note:** Change the camera index if your webcam uses a different device index. For example, `cv2.VideoCapture(0)` usually selects the default camera.

---

<div align="center">

### `08 // TECHNOLOGY MATRIX`

`TOOLS POWERING THE VISION ENGINE`

</div>

| LAYER | TECHNOLOGY |
|---|---|
| Programming Language | Python |
| Object Detection | DETR |
| Deep Learning Framework | PyTorch |
| Computer Vision | OpenCV |
| Image Augmentation | Albumentations |
| Image Annotation | Label Studio |
| Package Management | UV |
| Model Storage | PyTorch Checkpoints |

---

<div align="center">

### `09 // PROJECT DIRECTORY`

`REPOSITORY STRUCTURE`

</div>

```text
SignDETR/
│
├── src/
│   ├── train.py
│   ├── test.py
│   └── realtime.py
│
├── checkpoints/
│   └── 99_model.pt
│
├── data/
│   └── dataset/
│
├── pyproject.toml
├── uv.lock
└── README.md
```

*This is a simplified project overview. Refer to the repository for the complete source files, utilities, and dataset organization.*

---

<div align="center">

### `10 // DEPLOYMENT PROTOCOL`

`INITIALIZE THE TRANSFORMER VISION ENGINE`

</div>

**STEP 01 — Install UV**

```bash
pip install uv
```

**STEP 02 — Clone the repository**

```bash
git clone https://github.com/Yuvaraj471/SignDETR.git

cd SignDETR
```

**STEP 03 — Install project dependencies**

```bash
uv sync
```

**STEP 04 — Prepare the dataset**

Organize your images and annotations according to the project's dataset configuration.

**STEP 05 — Train the model**

```bash
uv run src/train.py
```

**STEP 06 — Evaluate the model**

```bash
uv run src/test.py
```

**STEP 07 — Launch webcam detection**

```bash
uv run src/realtime.py
```

```text
╔══════════════════════════════════════════════════╗
║                                                  ║
║   [ SIGN.DETECT BOOT SEQUENCE ]                  ║
║                                                  ║
║   > INITIALIZING PYTHON ENVIRONMENT    [READY]   ║
║   > LOADING PYTORCH                    [READY]   ║
║   > PREPARING DATASET                  [CONFIG]  ║
║   > INITIALIZING DETR                  [READY]   ║
║   > LOADING MODEL CHECKPOINT           [READY]   ║
║   > CONNECTING CAMERA                  [READY]   ║
║   > STARTING LIVE INFERENCE            [READY]   ║
║                                                  ║
║   > VISION ENGINE INITIALIZATION COMPLETE       ║
║                                                  ║
╚══════════════════════════════════════════════════╝
```

*The boot sequence is a visual representation of the setup process, not a live system status monitor.*

---

<div align="center">

### `11 // PROJECT OBJECTIVES`

`WHAT THIS PROJECT EXPLORES`

</div>

- Explore Transformer-based object detection.
- Understand DETR architecture and its training workflow.
- Prepare and annotate a custom gesture dataset.
- Train a model for configured sign language gesture classes.
- Evaluate object detection performance.
- Implement real-time inference using OpenCV.
- Gain practical experience in deep learning and computer vision.

---

<div align="center">

### `12 // RESEARCH & RESOURCES`

`LEARN. EXPERIMENT. BUILD.`

</div>

- **DETR Research Demo:** [Facebook Research DETR Notebook](https://colab.research.google.com/github/facebookresearch/detr/blob/colab/notebooks/detr_demo.ipynb)
- **Original Project:** [Nick Renotte — SignDETR](https://github.com/nicknochnack/SignDETR)
- **Annotation Tool:** [Label Studio Documentation](https://labelstud.io/guide/)
- **Deep Learning Framework:** [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- **Computer Vision:** [OpenCV Documentation](https://docs.opencv.org/)

---

<div align="center">

### `13 // DEVELOPER PROFILE`

<img src="https://img.shields.io/badge/DEVELOPER-YUVARAJ_D-FF6B00?style=for-the-badge&logo=github&logoColor=black" />

# `YUVARAJ D`

**AI & DATA SCIENCE** · **DEEP LEARNING** · **COMPUTER VISION**

Exploring intelligent systems, Transformer architectures, and practical AI applications through hands-on development.

[![GitHub](https://img.shields.io/badge/GITHUB-YUVARAJ471-181717?style=for-the-badge&logo=github)](https://github.com/Yuvaraj471)
[![LinkedIn](https://img.shields.io/badge/LINKEDIN-CONNECT-0A66C2?style=for-the-badge&logo=linkedin)](https://www.linkedin.com/in/yuvaraj-d-96a105398/)

```text
╔══════════════════════════════════════════════════╗
║                                                  ║
║   SIGN.DETECT                                    ║
║                                                  ║
║   EVERY GESTURE TELLS A STORY.                   ║
║   EVERY DETECTION BRINGS US CLOSER.              ║
║                                                  ║
║   [ VISION STATUS: ONLINE ]                      ║
║   [ END OF TRANSMISSION ]                        ║
║                                                  ║
╚══════════════════════════════════════════════════╝
```

### `LEARN. DETECT. INNOVATE.`

**YUVARAJ.EXE // QUEST IN PROGRESS**

</div>

---

<div align="center">

### `14 // CREDITS & LICENSE`

This project is based on the SignDETR implementation by **Nick Renotte**.

Original repository: [github.com/nicknochnack/SignDETR](https://github.com/nicknochnack/SignDETR)

Please refer to the original repository for its licensing terms and attribution requirements.

</div>
