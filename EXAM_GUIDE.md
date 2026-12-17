# Complete Exam & Viva Guide — Project 7: Handwritten Digit and Character Recognition System

This guide prepares you to explain, defend, and live-demo every part of your project during tomorrow's exam and viva.

---

## 1. Project Objective & Problem Statement

- **Objective:** Design a system that preprocesses scanned handwritten images through **noise removal** and **binarization**, then **segments** and **classifies** individual digits or characters for **automated form processing**.
- **Why it matters:** Paper forms (university registration sheets, exam answer headers, bank slips, medical intake forms) contain scanner grain, uneven lighting/shadows, slight tilt (skew), and touching/multi-part handwriting. Raw classifiers fail on full-page scans unless the image is cleaned, binarized, and segmented into normalized single-character patches first.

---

## 2. End-to-End System Architecture

```text
Scanned Form / Drawing
        │
        ▼
[Stage 1: Preprocessing]  (src/preprocessing.py)
  ├─ Grayscale Conversion
  ├─ Illumination Normalization (Morphological Closing Background Division)
  ├─ Noise Removal (3x3 Median Filter + 3x3 Gaussian Blur / Bilateral / NLM)
  ├─ Binarization (Otsu Global / Adaptive Gaussian / Hybrid Thresholding)
  ├─ Auto-Inversion (Ensures White Ink = 255 on Black Background = 0)
  ├─ Deskew Correction (minAreaRect angle estimation + Affine rotation)
  └─ Morphological Cleanup (Connected-component speck removal + 2x2 Closing)
        │
        ▼
[Stage 2: Segmentation & Normalization]  (src/segmentation.py)
  ├─ External Contour Extraction (cv2.findContours) & Border-Line Filtering
  ├─ Fragment Merging (merges dots over 'i'/'j' with their stems)
  ├─ Touching-Character Splitting (vertical projection valley heuristic)
  ├─ Line Clustering & Left-to-Right Reading Order + Word Space Detection
  └─ 28x28 Center-of-Mass Normalization (aspect-preserved 20x20 inside 28x28)
        │
        ▼
[Stage 3: Neural Network Classification]  (src/model.py)
  ├─ Hybrid Feature Extraction (1,152 dims):
  │    784 Normalized Pixels + 324 HOG + 16 Zoning (4×4) + 28 Projections
  ├─ Digits Mode  ──► MNIST Neural Net (MLP (384, 192), 10 classes: 0–9)
  └─ Alphanumeric ──► EMNIST Balanced Neural Net (MLP (512, 256), 47 classes)
        │
        ▼
[Stage 4: Automated Form Processing]  (src/form_processor.py)
  ├─ Template ROI Cropping (Student ID, Course Code, Name, Score, Grade)
  ├─ Field-Type Constrained Decoding (e.g. digits-only constraint for ID/Score)
  └─ Structured JSON & CSV Export
```

---

## 3. Detailed Explanation of Each Stage (For Technical Questions)

### Stage 1: Scanned Image Preprocessing (`src/preprocessing.py`)
1. **Grayscale Conversion:** Converts 3-channel RGB/BGR (`H × W × 3`) to single-channel intensity (`H × W`, 0–255) using luminance weights `0.299R + 0.587G + 0.114B` because ink vs. paper contrast is intensity-based, reducing memory and compute by 3×.
2. **Illumination Normalization:** Scanned papers often have shadows near bindings or uneven lamp brightness. We estimate the paper background using **Morphological Closing** with a large elliptical structuring element (larger than any stroke width), then divide `normalized = (gray / background) * 255`. This flattens uneven shading into a uniform bright paper background.
3. **Noise Removal:**
   - **Bilateral Filter (Default):** Smooths flat paper grain while preserving sharp ink stroke edges (`d=5, sigmaColor=50, sigmaSpace=50`).
   - **Median Filter (`3×3`):** Non-linear filter that replaces each pixel with the neighborhood median. Best for **salt-and-pepper noise** (scanner dust specks) while preserving sharp stroke edges.
   - **Gaussian Blur (`3×3`):** Linear low-pass filter that smooths **high-frequency Gaussian sensor noise**.
   - **Median → Gaussian & NLM:** Also selectable in the UI for heavy impulse + sensor noise.
4. **Binarization:**
   - **Otsu's Global Thresholding:** Automatically finds the optimal single threshold `T*` that minimizes intra-class variance (equivalently maximizes inter-class variance `σ_b^2(T) = w_0(T) w_1(T) [μ_0(T) - μ_1(T)]^2`) between background and ink histograms. Fast and ideal when lighting is uniform.
   - **Adaptive Gaussian Thresholding:** Computes a local threshold `T(x, y) = GaussianMean_block(x, y) - C` for each pixel over a `25×25` neighborhood. Ideal when paper has shadows or uneven illumination.
   - **Hybrid Mode:** Combines Adaptive Thresholding with a dilated Otsu mask to capture thin strokes in shaded regions without picking up noisy flat-paper texture.
5. **Foreground Normalization & Cleanup:**
   - Automatically detects dark-ink-on-light-paper scans and inverts them so **foreground ink = 255, background = 0** (matching MNIST/EMNIST).
   - **Connected-Component Speck Removal:** Drops isolated components whose pixel area `< min_speck_area` (e.g., 12 px).
   - **Morphological Closing (`2×2`):** Dilation followed by erosion bridges hairline gaps in faint pen strokes.
   - **Deskewing:** Computes `cv2.minAreaRect` over foreground coordinates and applies an affine rotation when skew is between `0.8°` and `15°`.

### Stage 2: Character Segmentation & Normalization (`src/segmentation.py`)
1. **Contour Extraction:** Uses `cv2.findContours(..., cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)` to obtain bounding boxes `(x, y, w, h)` of outer character shapes while ignoring inner holes (like inside `0, 4, 6, 8, 9, A, B, O, P, Q, R`).
2. **Fragment Merging:** Small upper dots (such as the dot above `i` or `j`) are merged with the stem directly below them if horizontally aligned and within `0.6 × median_height`.
3. **Touching-Character Splitting:** If a bounding box is unusually wide (`w > 1.38 × h`), we compute its **vertical projection profile** (column-wise ink pixel sum). If a deep interior valley (`<= 15%` of adjacent peak heights) exists in the middle `[28%, 72%]`, the box is split at the valley.
4. **Reading-Order Clustering & Space Detection:** Boxes are clustered into lines by vertical center (`y_center`) within `0.65 × median_height`, sorted left-to-right within each line, and gaps exceeding `max(0.65 * median_width, 0.42 * median_height)` insert a space `' '`.
5. **MNIST/EMNIST 28×28 Normalization:**
   - Crop tight character ROI.
   - Resize preserving aspect ratio so the longer side equals `20 px` (`INTER_AREA` when shrinking, `INTER_CUBIC` when enlarging).
   - Embed inside a `28×28` black canvas and shift so the **center of mass** of ink intensities aligns with `(14, 14)` — matching LeCun's exact MNIST preprocessing protocol.

### Stage 3: Hybrid Feature Extraction & Neural Network Classifier (`src/model.py` & `train.py`)
- **Why Hybrid Features (1,152 dimensions per 28×28 character)?**
  1. **Normalized Pixels (`784` dims):** Preserves raw glyph geometry.
  2. **Histogram of Oriented Gradients — HOG (`324` dims):** Divides `28×28` into `4×4` cells (`7×7` px each) with `9` unsigned gradient orientation bins (`0°–180°`) and `2×2` overlapping block L2 normalization (`3 × 3 × 4 × 9 = 324`). Captures local stroke directions and curvature robustly across slight thickness variations.
  3. **4×4 Spatial Zoning (`16` dims):** Average ink density in 16 spatial regions.
  4. **Row & Column Projection Profiles (`14 + 14 = 28` dims):** Captures horizontal and vertical stroke symmetry.
- **Neural Network Architecture (`StandardScaler` + `MLPClassifier`):**
  - **MNIST Model:** `Input (1,152) → Dense(384, ReLU) → Dense(192, ReLU) → Softmax(10)`
  - **EMNIST Balanced Model:** `Input (1,152) → Dense(512, ReLU) → Dense(256, ReLU) → Softmax(47)`
- **Training Details:**
  - **Loss:** Multi-class Cross-Entropy (Log Loss) with L2 Weight Regularization (`alpha = 5e-4`).
  - **Optimizer:** **Adam** (`lr = 1e-3`, mini-batch size `256`) with **Early Stopping** (`10%` validation split, patience `5` epochs).

### Stage 4: Datasets Compared & Observed Evaluation Results
| Dataset | Classes | Samples | Best Use Case | Observed Test Accuracy & Macro F1 |
|---|---|---|---|---|
| **MNIST** | 10 (`0–9`) | 60,000 train / 10,000 test (`28×28`) | Numeric form fields (ID, Roll No, Score, Date) | **98.61%** Accuracy / **98.60%** Macro F1 (`46.5s`) |
| **EMNIST Balanced** | 47 (`0–9`, `A–Z`, 11 distinct lowercase) | 112,800 train / 18,800 test (`28×28`) | Alphanumeric form fields (Course Code, Name, Grade) | **85.98%** Accuracy / **85.82%** Macro F1 (`72.6s`) |
| **IAM Handwriting** | Full English words & lines | ~115,000 isolated words from 657 writers | Cursive word/line-level recognition (CRNN/CTC) | Reference benchmark for word/line cursive extension |

> **Key EMNIST Note:** EMNIST merges visually identical upper/lower pairs (`c/C`, `o/O`, `s/S`, `x/X`, etc.), and its raw IDX images are stored **transposed** (column-major) and must be transposed back upright before training/inference.

---

## 4. Top 25 Expected Viva / Exam Questions & Model Answers

1. **Q: Why do we convert scanned images to grayscale and binarize them before segmentation?**
   **A:** Color adds 3× redundant data and varying lighting hues. Grayscale isolates luminance, noise removal cleans scanner dust, and binarization cleanly separates ink (`255`) from paper (`0`) so contour/connected-component segmentation can isolate individual characters reliably.

2. **Q: What is the difference between Otsu's thresholding and Adaptive thresholding?**
   **A:** Otsu computes one *global* threshold `T*` for the entire image by maximizing between-class variance—fast and great for uniform lighting. Adaptive thresholding computes a *local* threshold per pixel from its surrounding `k×k` neighborhood, making it essential when a scanned page has shadows or uneven illumination.

3. **Q: Why do you use both Median filter and Gaussian blur in noise removal?**
   **A:** Median filtering is non-linear and excels at removing **salt-and-pepper (impulse) noise** without blurring edges, whereas Gaussian blur smooths **high-frequency sensor noise**. Applying median before Gaussian prevents impulse specks from being smeared into gray blobs.

4. **Q: What is Morphological Closing and Opening?**
   **A:** **Opening** (Erosion followed by Dilation) removes tiny white noise specks and thin lines. **Closing** (Dilation followed by Erosion) fills tiny holes and bridges hairline breaks inside character strokes.

5. **Q: How does your system segment individual characters from a line of handwriting?**
   **A:** It extracts outer connected components via `cv2.findContours(RETR_EXTERNAL)`, filters tiny noise specks and long form borders, merges broken vertical fragments (like dots on `i`/`j`), splits wide touching characters using vertical-projection valleys, clusters boxes into lines by vertical center, and sorts each line left-to-right while detecting word spaces from inter-character gaps.

6. **Q: What happens if two digits touch each other in a scanned form?**
   **A:** Our `_split_touching_box` heuristic inspects wide bounding boxes (`w > 1.38 × h`) using a column-wise vertical projection profile. If a deep valley (`<= 15%` of neighboring peaks) appears in the middle region, the box is split cleanly at that valley.

7. **Q: Why do you resize cropped characters to 20×20 inside a 28×28 canvas using center-of-mass?**
   **A:** Both MNIST and EMNIST datasets store characters as `28×28` images where the glyph fits inside a `20×20` box and its center of mass sits at `(14, 14)`. Matching that exact normalization prevents scale/translation mismatch at inference time.

8. **Q: What is the famous EMNIST orientation quirk, and how did you handle it?**
   **A:** EMNIST images in the raw NIST binary are stored column-major (transposed relative to standard row-major upright images). If you train without transposing them back (`np.transpose(..., (0, 2, 1))`), the model learns rotated/mirrored characters and fails on upright handwriting. We explicitly transpose EMNIST images in both training and test-pool extraction.

9. **Q: Why combine HOG + Spatial Zoning + Projections with an MLP Neural Network instead of raw pixels alone?**
   **A:** Raw pixels alone are sensitive to slight stroke thickness and local shifts. **HOG (Histogram of Oriented Gradients)** captures local stroke edge angles and curvature with block L2 normalization, while spatial zoning and projection profiles capture global layout. Combining them with a 2-hidden-layer ReLU MLP neural network yields ~98.6%+ on MNIST and high CPU speed without requiring a GPU.

10. **Q: Why do we apply `StandardScaler` before feeding features into the MLP Neural Network?**
    **A:** Pixel intensities (`[0, 1]`), HOG block norms, and projection profiles live on different numerical scales. `StandardScaler` normalizes every feature to zero mean and unit variance using training statistics so Adam gradient updates are balanced and converge quickly.

11. **Q: How do you prevent overfitting in the Neural Network?**
    **A:** Through **L2 weight regularization (`alpha = 5e-4`)** and **Early Stopping** (holding out `10%` of training data for validation and halting training when validation accuracy stops improving for 5 epochs).

12. **Q: Why is EMNIST Balanced accuracy lower than MNIST digit accuracy?**
    **A:** MNIST has only 10 well-separated digit classes, whereas EMNIST Balanced has 47 classes containing natural human ambiguities even for humans—such as `0` vs `O`, `1` vs `I` vs `l`, `5` vs `S`, `2` vs `Z`, and `9` vs `q`/`g`.

13. **Q: How does your Automated Form Processor improve accuracy on ambiguous characters like `0` vs `O` or `1` vs `I`?**
    **A:** Each form field specifies a domain constraint (`digits`, `uppercase`, `alphanumeric`). Numeric fields like `Student ID` and `Exam Score` route to the 10-digit MNIST model (or mask probabilities to digits), eliminating `0/O` or `1/I` confusion!

14. **Q: How do you remove printed box borders when extracting a form field?**
    **A:** First, the field ROI is inset slightly inside the printed rectangle; second, `remove_long_lines()` uses morphological opening with long horizontal/vertical kernels to detect and erase straight frame lines; third, edge-hugging components spanning >72% of box width/height are filtered out.

15. **Q: What loss function and optimizer did you use, and why?**
    **A:** **Cross-Entropy Loss (Log Loss)** for multi-class probability calibration, paired with **Adam** (adaptive first and second moment estimation) and **Early Stopping**.

16. **Q: How do you ensure `28×28` patches from real scans match MNIST/EMNIST training distributions?**
    **A:** In `normalize_patch_28x28`, each segmented character is cropped tightly, scaled with aspect-ratio preservation into a `20×20` box, and placed into a `28×28` canvas shifted so its **center of mass** aligns with `(14, 14)`.

17. **Q: How do you handle uneven shadows on photographed or scanned paper?**
    **A:** Morphological closing with a large elliptical kernel (`31–81 px`) estimates the smooth paper background without the thin dark strokes, and dividing the image by this background flattens shadows before thresholding.

18. **Q: What does `cv2.RETR_EXTERNAL` vs `cv2.RETR_TREE` mean in contour segmentation?**
    **A:** `RETR_EXTERNAL` returns only outer boundary contours (so the loop inside `8` or `0` is not treated as a separate character), whereas `RETR_TREE` returns nested inner holes too.

19. **Q: How does deskewing work in your pipeline?**
    **A:** `estimate_skew_angle` takes all foreground ink pixel coordinates, fits `cv2.minAreaRect`, extracts the dominant tilt angle (if between `0.8°` and `15°`), and rotates the image back upright with `cv2.warpAffine`.

20. **Q: What evaluation metrics do you report besides overall Accuracy?**
    **A:** **Macro F1-Score**, **Weighted F1-Score**, **Cross-Entropy Loss curves** (Train vs Test to check overfitting), and **Confusion Matrices** (to inspect confused character pairs).

21. **Q: What is the difference between Macro F1 and Weighted F1?**
    **A:** Macro F1 averages F1 equally across all classes regardless of support; Weighted F1 weights each class's F1 by its sample count.

22. **Q: How does your system output results for downstream automated form processing?**
    **A:** It produces structured **JSON** and **CSV** files mapping each field key (`student_id`, `course_code`, `candidate_name`, `exam_score`, `grade`) to its extracted text and per-character confidence scores.

23. **Q: What are the limitations of connected-component segmentation?**
    **A:** Heavy cursive writing where entire words are connected by ligatures cannot be split cleanly by external contours alone; for unconstrained cursive sentences (like IAM), sequence models such as CRNN (CNN + BiLSTM + CTC loss) are preferred.

24. **Q: How could you extend this project in the future?**
    **A:** Add a CRNN + CTC branch for cursive IAM line recognition, automatic perspective warp (4-corner document scanner detection) for angled mobile photos, and spell-check/dictionary post-processing for name fields.

25. **Q: How do you verify your system isn't overfitting during training?**
    **A:** By comparing Train vs. Test accuracy and loss curves per epoch (`outputs/*_training_curves.png`) and evaluating strictly on the unseen official MNIST/EMNIST test splits.

---

## 5. Live Exam Demo Script (2-Minute Presentation Flow)

1. **Open Web App:** Run `.\.venv\Scripts\python.exe app.py` and open `http://127.0.0.1:5000`.
2. **Step 1 — Live Draw Pad (30 sec):**
   - Draw a multi-digit number like `2026` in *Digits Only* mode → Click **Recognize Handwriting** → Show the `28×28` centered patches and confidence scores.
   - Clear and draw alphanumeric text like `CS47` in *Alphanumeric* mode → Show how segmentation separates each character cleanly.
3. **Step 2 — Scan & Pipeline Inspector (45 sec):**
   - Switch to **2. Scan & Pipeline Inspector** → Click **Generate & Test Noisy Sample Scan** (or upload a photo/scan).
   - Point to the **6-Stage Visual Pipeline**: show how scanner dust & shadows in Stage 1 are removed in Stage 3, binarized in Stage 4, cleaned in Stage 5, and boxed/labeled in Stage 6.
   - Toggle between *Otsu* and *Adaptive Gaussian* to show why Adaptive handles uneven lighting better.
4. **Step 3 — Automated Form Processor (45 sec):**
   - Switch to **3. Automated Form Processor** → Click **Generate Noisy Sample Form & Extract**.
   - Show the **Structured Form Fields table** comparing Predicted Value vs. Ground Truth, highlight field-specific digit/letter constraints, and click **Download JSON** / **Download CSV**.
5. **Step 4 — Model Metrics (15 sec):**
   - Switch to **4. Model & Dataset Metrics** → Show MNIST & EMNIST accuracy, Macro F1, training curves, and confusion matrices.
