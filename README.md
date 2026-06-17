# CrutchGuard 🦾

**CrutchGuard** is a real-time crutch fitting and gait analysis web application that uses computer vision and machine learning to help users find their optimal crutch settings and improve their walking technique.

A standard clinical fitting appointment typically takes 10–15 minutes and relies heavily on a therapist's subjective judgment. CrutchGuard replaces that with an objective, data-driven pipeline that runs from any webcam in under 2 minutes.

Created May 2026 for PLTW Engineering Design & Development

---

## Table of Contents

- [How It Works](#how-it-works)
- [5-Step Assessment Flow](#5-step-assessment-flow)
- [Pose Estimation & Biomechanics](#pose-estimation--biomechanics)
- [Accuracy Findings](#accuracy-findings)
- [Signal Filtering](#signal-filtering)
- [Gait Phase Detection](#gait-phase-detection)
- [Recommendation System](#recommendation-system)
- [Evaluation Thresholds](#evaluation-thresholds)
- [Tech Stack](#tech-stack)
- [Setup & Running Locally](#setup--running-locally)
- [Project Structure](#project-structure)

---

## How It Works

CrutchGuard combines three independent systems into a single pipeline:

1. **KNN Recommender** — predicts the optimal grip height and overall crutch length from the user's body measurements before any walking happens
2. **MediaPipe Pose Estimation** — tracks 33 body landmarks at ~30fps from a standard webcam to measure joint angles, trunk lean, step length, and base of support in real time
3. **Live Optimizer** — analyzes the weight-bearing frames from a walking trial and compares them against clinical thresholds to suggest fine-grained adjustments

---

## 5-Step Assessment Flow

```
Step 1: Body Measurements   →   Enter height & weight
Step 2: Crutch Configuration →   Enter crutch range, get AI recommendation
Step 3: Calibration          →   Stand in front of camera, leg length measured in pixels
Step 4: Gait Analysis        →   Walk with crutches, real-time joint feedback
Step 5: Feedback & Results   →   Body map, issue timeline, updated settings
```

The calibration step (Step 3) is what makes the pixel-to-cm conversion body-size independent — by measuring the user's own leg length in the frame, all subsequent distance measurements scale automatically regardless of how far they stand from the camera.

---

## Pose Estimation & Biomechanics

CrutchGuard uses **MediaPipe Pose** (model complexity 1) to extract 33 3D body landmarks per frame. The key joints used for crutch analysis are:

![MediaPipe Landmarks](misc/mediapipe_landmarks.png)

All angle calculations use the **3D world landmarks** (not the 2D image landmarks) for improved accuracy when the user is not perfectly perpendicular to the camera:

```
θ = arccos(a·b / |a||b|)
where a, b are vectors from joint to adjacent joints
```

**Metrics computed per frame:**

| Metric | Joints Used | Clinical Relevance |
|---|---|---|
| Right/Left Elbow Angle | Shoulder → Elbow → Wrist | Grip height fit |
| Trunk Lean | Mid-shoulder → Mid-hip (vertical) | Overall length fit |
| Right/Left Knee Angle | Hip → Knee → Ankle | Gait quality |
| Step Length | Ankle separation (X-axis) | Walking efficiency |
| Base of Support | Foot index separation | Stability |
| Shoulder Asymmetry | Left vs. right shoulder height | Weight distribution |

---

## Accuracy Findings

### KNN Recommender — Setting Prediction Accuracy

The recommender was trained on **1,000 best-trial examples** drawn from a synthetic dataset of 3,000 total trials, generated using the ANSUR II anthropometric dataset (US Army, 6,000+ measurements) as the body measurement distribution.

**Training split:** 80/20 (800 train / 200 test)  
**Model:** K-Nearest Neighbors (k=5, distance-weighted)  
**Height coverage:** 146–198 cm | **Weight coverage:** 36–141 kg

| Metric | Error |
|---|---|
| Grip Height MAE | **1.96 cm** (~¾ inch) |
| Overall Length MAE | **1.78 cm** (~¾ inch) |
| Confidence (in-range users) | **~95%** |
| Confidence (out-of-range users) | Falls back to clinical formula |

Both errors are well under the 3 cm threshold considered clinically acceptable for crutch fitting. For reference, most crutch adjustment increments are 2–3 cm per setting, meaning the model is accurate to within roughly **one setting notch**.

![KNN Visualization](misc/knn_visualization.png)

The left panel shows how the training data maps height to recommended grip height — it closely tracks the clinical formula (dashed line) but adapts to weight. The right panel shows a live prediction: for a 172 cm user, the 5 nearest neighbors (blue circles) vote a predicted grip of **141.7 cm**.

#### Hybrid Fallback Behavior

For users outside the 146–198 cm training range, the model blends KNN predictions with the validated clinical formulas:

- **Grip height:** `Height × 0.485`
- **Overall length:** `Height × 0.77`

The blend is proportional to how far outside the range the user falls — within 10 cm of the boundary it's a weighted average; beyond 10 cm it falls back entirely to the clinical formula.

![Hybrid Recommender Flow](misc/hybrid_recommender_flow.png)

---

### Real-Time Angle Measurement

Angle measurements are evaluated against **phase-aware clinical thresholds** — the acceptable elbow angle during active weight-bearing is stricter than when standing still:

| Phase | Optimal Elbow Range | Warning Range | Critical |
|---|---|---|---|
| Standing | 155–180° | 145–155° | < 120° |
| Weight-Bearing | 145–168° | 135–145° or 168–172° | < 115° or > 180° |
| Swing | 150–175° | 140–150° | < 120° |

**Trunk lean** and **shoulder asymmetry** are similarly phase-gated:

| Metric | Good | Warning | Critical |
|---|---|---|---|
| Trunk lean (weight-bearing) | < 18° | 18–25° | > 35° |
| Shoulder asymmetry | < 4% | 4–7% | > 12% |

---

## Signal Filtering

Raw MediaPipe output contains frame-to-frame jitter that would trigger false positives on every other frame. CrutchGuard uses a **One Euro Filter** — an adaptive low-pass filter that reduces lag at high-velocity movements while still smoothing out noise at low velocities.

![One Euro Filter](misc/one_euro_filter.png)

The top panel shows raw MediaPipe output (red), the true movement (green dashed), and the One Euro filtered signal (blue). The bottom panel compares the One Euro filter against a simple 15-frame moving average — the One Euro filter tracks fast changes without introducing the lag visible in the moving average.

This matters for gait analysis: the system needs to respond quickly when a user corrects their elbow angle mid-stride, but still suppress the high-frequency sensor noise that would otherwise create a flood of false warnings.

---

## Gait Phase Detection

To avoid evaluating posture during irrelevant moments (e.g., the user adjusting their grip, transitioning between steps), CrutchGuard uses a **5-state gait phase detector** based on ankle positions and foot-separation distance:

![Gait Phase Detection](misc/gait_phase_detection.png)

Weight-bearing phases (left or right) are the most clinically important — that's when load is on the crutches and elbow angle directly determines how much force travels through the joint. Issues captured during non-weight-bearing phases are downweighted in the final session summary.

---

## Evaluation Thresholds

These charts show the full threshold bands used to color-code real-time feedback:

![Angle Evaluation Thresholds](misc/angle_evaluation_thresholds.png)

- **Elbow Angle:** optimal range is 150–160° (a 15–30° bend). Below 140° is critical (grip too low); above 170° approaches a locked elbow (grip too high).
- **Trunk Lean:** optimal is within ±8° of vertical. Beyond ±15° is flagged as critical — typically indicating the overall crutch length is too short.
- **Arm Asymmetry:** under 5° difference between left and right is balanced. Above 10° suggests the user is compensating, often due to unequal crutch settings or pain avoidance.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend server | Flask + Flask-SocketIO |
| Pose estimation | MediaPipe Pose (model complexity 1) |
| Video capture | OpenCV |
| Signal filtering | One Euro Filter (custom Python) |
| ML recommender | scikit-learn KNeighborsRegressor |
| Training data source | ANSUR II anthropometric dataset |
| Real-time transport | WebSocket (Socket.IO) |
| Frontend | Vanilla JavaScript + CSS custom properties |

---

## Setup & Running Locally

### Prerequisites

- Python 3.10+ (Anaconda recommended)
- Webcam
- macOS: grant **Camera** permission to your terminal app in **System Settings → Privacy & Security → Camera**

### Install dependencies

```bash
pip install flask flask-socketio opencv-python mediapipe numpy scikit-learn pandas
```

### Train the recommender model (optional — pre-trained model included)

```bash
cd backend
python scripts/train_recommender.py
```

### Run the app

```bash
python app.py
```

Open **http://localhost:5001** in your browser.

---

## Project Structure

```
crutch_gait_analysis/
├── app.py                          # Flask app, WebSocket handlers, frame processing
├── frontend/
│   ├── index.html                  # Landing page
│   ├── assessment.html             # 5-step assessment UI
│   ├── css/styles.css
│   └── js/app.js                   # Socket.IO client, step transitions
├── backend/
│   ├── config/
│   │   └── crutch_models.py        # Crutch device profiles (range, positions)
│   ├── core/
│   │   ├── geometry.py             # Angle & distance math (2D + 3D)
│   │   ├── gait_detector.py        # 5-state gait phase state machine
│   │   ├── evaluators.py           # Phase-aware clinical threshold checks
│   │   ├── temporal_tracker.py     # Rolling window issue persistence tracking
│   │   └── one_euro_filter.py      # Adaptive low-pass filter for landmarks
│   ├── recommender/
│   │   ├── knn_recommender.py      # KNN model training + hybrid prediction
│   │   └── live_optimizer.py       # Weight-bearing frame analysis + adjustment logic
│   ├── dataset/
│   │   ├── synthetic_trials.jsonl  # 3,000 synthetic trials (1,000 best)
│   │   └── ansur_simplified.csv    # ANSUR II body measurement data
│   ├── models/
│   │   └── knn_recommender.pkl     # Pre-trained KNN model
│   └── scripts/
│       └── train_recommender.py    # Re-train script
└── misc/
    ├── angle_evaluation_thresholds.png
    ├── gait_phase_detection.png
    ├── hybrid_recommender_flow.png
    ├── knn_visualization.png
    ├── mediapipe_landmarks.png
    └── one_euro_filter.png
```

---

## Limitations & Future Work

- **Synthetic training data** — the KNN model was trained on synthetically generated trials derived from anthropometric distributions, not real crutch users. Collecting real-world labeled fitting data would improve recommendation accuracy.
- **Single camera, sagittal plane** — the current pipeline works best with the user walking perpendicular to the camera. A second camera (coronal plane) would add lateral lean and frontal asymmetry detection.
- **macOS camera permission** — because video is captured server-side via OpenCV, the terminal app running the server needs explicit camera permission from macOS.
- **No user database** — each session starts fresh. Persisting session data across visits would enable longitudinal tracking of gait improvement.
