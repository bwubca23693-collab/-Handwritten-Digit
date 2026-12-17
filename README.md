# Project 7: Handwritten Digit and Character Recognition System

An end-to-end computer vision and deep learning system that preprocesses scanned handwritten documents and university forms (**noise removal + binarization + illumination correction + deskew**), segments individual lines and characters (**connected components + vertical-valley splitting + 28×28 center-of-mass normalization**), classifies digits and alphanumeric characters using **Convolutional Neural Networks (PyTorch CNN trained on MNIST & EMNIST Balanced)**, and exports structured form fields to **JSON** and **CSV**.

## Project Structure

```text
UNIVERSITY/
├── app.py                   # Flask Web Application (Draw Pad, Scan Inspector, Form Processor, Metrics)
├── train.py                 # Trains MNIST & EMNIST CNNs, saves checkpoints & evaluation plots
├── demo_pipeline.py         # Runs end-to-end CLI demo on synthetic noisy scanned forms & handwriting
├── requirements.txt         # Python dependencies
├── README.md                # Quick-start and usage guide
├── EXAM_GUIDE.md            # Complete Viva & Exam Preparation Guide (theory, math, 25+ Q&As)
├── src/
│   ├── preprocessing.py     # Illumination correction, denoising, Otsu/Adaptive binarization, deskew
│   ├── segmentation.py      # Line clustering, character contour extraction, 28x28 normalization
│   ├── model.py             # HandwritingCNN (PyTorch) + unified MNIST/EMNIST inference engine
│   └── form_processor.py    # Structured form ROI extraction, JSON/CSV export, noisy scan generator
├── templates/index.html     # Offline-ready responsive Web UI
├── static/                  # CSS & JS for interactive canvas and pipeline visualization
├── models/                  # Trained .pth checkpoints & training_summary.json
├── outputs/                 # Training curves, confusion matrices & stage-by-stage figures
└── samples/                 # Generated noisy sample scans & blank form template
```

## Quick Start (Exam Day Commands)

### 1. Activate Virtual Environment
```powershell
.\.venv\Scripts\Activate.ps1
```

### 2. Run the Interactive Web App
```powershell
.\.venv\Scripts\python.exe app.py
```
Then open **http://127.0.0.1:5000** in your browser.

### 3. Re-run Training or CLI Pipeline Demo (Optional)
```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe demo_pipeline.py
```
