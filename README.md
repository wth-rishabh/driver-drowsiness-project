

# Personalized Driver Drowsiness Detection System

A camera-based driver drowsiness detection application developed using **Python, MediaPipe Face Landmarker, and Eye Aspect Ratio (EAR)**. The system monitors eye movements, performs personal calibration, detects prolonged eye closure, and provides alerts to help identify possible signs of driver fatigue.

This project is an academic prototype developed as part of an MSc Mathematics (Artificial Intelligence and Data Science) project.

## Project Overview

Driver fatigue can reduce attention and reaction time, increasing the risk of road accidents. This project explores a computer-vision-based approach to monitoring eye activity and identifying possible drowsiness in real time.

Unlike a system that relies only on a fixed eye-closure threshold, this implementation includes a personal calibration stage to establish an individual's baseline eye measurements.

## Key Features

- **Real-time eye detection:** Uses MediaPipe Face Landmarker to identify facial landmarks around the eyes.
- **Eye Aspect Ratio (EAR):** Calculates eye openness using facial landmark coordinates.
- **Personal calibration:** Establishes a baseline for an individual user's eye measurements.
- **Temporal analysis:** Detects prolonged eye closure instead of treating every normal blink as drowsiness.
- **Drowsiness alerts:** Provides an alert when prolonged eye closure is detected.
- **Camera support:** Supports laptop webcam input and an Android camera stream.
- **Session history:** Stores session information using an SQLite database.
- **Streamlit dashboard:** Provides an interface for running and monitoring detection sessions.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Camera input and image processing |
| MediaPipe | Facial landmark detection |
| NumPy | Numerical calculations |
| Pandas | Data handling |
| Streamlit | Application interface |
| SQLite | Session history storage |

## Detection Methodology

The application follows these main steps:

1. **Camera input:** Captures frames from the laptop webcam or supported Android camera stream.
2. **Facial landmark detection:** MediaPipe identifies facial landmarks, including points around the eyes.
3. **EAR calculation:** Calculates the Eye Aspect Ratio to estimate eye openness.
4. **Personal calibration:** Establishes a baseline using the user's eye measurements.
5. **Temporal analysis:** Monitors eye closure over consecutive frames.
6. **Drowsiness detection:** Identifies prolonged eye closure while accounting for normal blinking.
7. **Alert generation:** Triggers an alert when the configured drowsiness condition is met.
8. **Session storage:** Saves session information for later review.

### Eye Aspect Ratio (EAR)

The Eye Aspect Ratio is calculated using distances between selected eye landmarks.

\[
EAR = \frac{\|P_2-P_6\|+\|P_3-P_5\|}{2\|P_1-P_4\|}
\]

Where:
- \(P_1\) and \(P_4\) represent horizontal eye landmarks.
- \(P_2, P_3, P_5, P_6\) represent vertical eye landmarks.

A decrease in EAR generally indicates that the eye is closing.

## Dataset and Preprocessing

The project includes work with publicly available datasets for eye-state and driver-drowsiness research:

- **MRL Eye Dataset**
- **UTA-RLDD Dataset**
- **NTHU-DDD Dataset**

MRL dataset preprocessing and metadata generation were completed.

The preprocessing inspection recorded:

- Total images: 84,898
- Open-eye images: 21,725
- Closed-eye images: 63,173

The original datasets and large processed data collections are not included in this GitHub repository. They need to be obtained separately.

**Note:** The current real-time application uses MediaPipe facial landmarks and EAR-based analysis. The dataset preprocessing work is part of the broader project, not evidence of a trained CNN or YOLO model in the current application.

## Project Structure

```text
driver-drowsiness-project/
│
├── app/
│   └── app.py
│
├── src/
│   ├── detector.py
│   └── database.py
│
├── models/
│   ├── face_landmarker.task
│   └── README.md
│
├── data/
│   └── processed/
│
├── reports/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/wth-rishabh/driver-drowsiness-project.git
```

### 2. Open the project directory

```bash
cd driver-drowsiness-project
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app/app.py
```

The application should open in your browser.

## Testing and Current Status

The application has been tested on a laptop environment.

Functional checks include:

- Camera initialization and eye detection.
- Changes in EAR when the eyes open and close.
- Personal calibration.
- Normal blink handling.
- Detection of prolonged eye closure.
- Drowsiness alert generation.
- Alert stopping after the eyes reopen.
- Session stopping and history storage.
- Detection consistency across repeated eye-closure cycles.

These checks demonstrate application functionality; they should not be interpreted as a formal model-accuracy evaluation.

## Limitations

- Camera quality and lighting conditions can affect landmark detection.
- Head movement and camera positioning may affect detection consistency.
- Individual eye characteristics can influence EAR measurements.
- The current implementation is an academic prototype and is not a certified vehicle safety system.
- The application should not replace proper rest or safe driving practices.

## Future Improvements

- Improve detection stability under different lighting conditions.
- Improve robustness against head movement and camera-angle changes.
- Evaluate performance using larger and more diverse datasets.
- Explore additional facial features and detection methods.
- Improve mobile usability and deployment.
- Conduct more extensive real-world testing.

## Author

**Rishabh Tiwari**

MSc Mathematics – Artificial Intelligence and Data Science

GitHub: [wth-rishabh](https://github.com/wth-rishabh)

---

*This project is developed for academic and educational purposes.*

