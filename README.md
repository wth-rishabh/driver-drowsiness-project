# Driver Drowsiness Detection System

A computer vision-based project that aims to detect signs of driver drowsiness through facial landmarks, eye behaviour, and personalised analysis.

The system is being developed to support real-time camera-based monitoring, with the goal of working on both laptop webcams and Android mobile cameras.

## Project Overview

Driver drowsiness can reduce attention, slow reaction time, and increase road safety risks.

This project explores how computer vision and machine learning techniques can be used to analyse facial features and eye movements to identify possible signs of drowsiness.

The current development focuses on dataset analysis, facial landmark detection, Eye Aspect Ratio (EAR), and the development of a camera-based detection application.

## Objectives

- Detect facial landmarks and monitor eye regions.
- Calculate and analyse Eye Aspect Ratio (EAR).
- Identify eye closure patterns and possible drowsiness indicators.
- Explore personalised detection techniques.
- Develop a real-time camera-based monitoring application.
- Extend the system towards Android mobile camera support.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| OpenCV | Image and video processing |
| MediaPipe | Facial landmark detection |
| NumPy | Numerical computation |
| Pandas | Dataset and metadata analysis |
| Matplotlib | Data visualisation |
| Streamlit | Application interface |
| Git and GitHub | Version control |

## Project Structure

```text
Driver_Drowsiness_Final/
│
├── app/
│   └── app.py
│
├── models/
│   ├── README.md
│   └── face_landmarker.task
│
├── notebooks/
│   └── environment_test.ipynb
│
├── reports/
│   ├── Dataset inspection reports
│   ├── Label audit reports
│   └── EDA visualisations
│
├── src/
│   ├── Dataset preprocessing
│   ├── Facial landmark detection
│   ├── EAR analysis
│   └── Detection experiments
│
├── requirements.txt
├── progress.md
├── .gitignore
└── README.md
```

## Dataset and Data Analysis

Three datasets are being investigated:

1. **MRL Eye Dataset** – Eye images containing open-eye and closed-eye samples.
2. **UTA-RLDD Dataset** – Driver images and videos associated with different alertness conditions.
3. **NTHU-DDD Dataset** – Driver drowsiness detection dataset.

### Completed Dataset Inspection

- Inspected dataset structure and image readability.
- Generated metadata for the MRL Eye Dataset.
- Performed duplicate-image analysis.
- Conducted label-quality audits.
- Generated exploratory data analysis reports and visualisations.

The MRL metadata inspection identified 84,898 image entries, including 21,725 open-eye and 63,173 closed-eye entries.

Original datasets and processed image collections are excluded from this repository.

## Detection Approach

The planned detection workflow includes:

1. Capture frames using a camera.
2. Detect facial landmarks using MediaPipe.
3. Extract eye-related landmarks.
4. Calculate Eye Aspect Ratio (EAR).
5. Analyse eye behaviour over consecutive frames.
6. Identify possible drowsiness indicators.
7. Generate an alert when configured detection conditions are met.

Personalised calibration and machine-learning-based improvements are areas of ongoing development.

## Current Development Status

**Project is under active development.**

| Component | Status |
|---|---|
| Dataset inspection | Completed |
| Dataset quality audits | Completed |
| MRL metadata generation | Completed |
| Exploratory data analysis | Completed |
| Facial landmark experiments | In progress |
| Detection algorithm development | In progress |
| Model training and evaluation | Pending |
| Application improvements | In progress |
| Android camera integration | Planned |

## Future Improvements

- Personalised drowsiness detection.
- Improved detection accuracy and robustness.
- Android mobile camera integration.
- Real-time audio and visual alerts.
- Better performance under different lighting conditions.
- Further model training and evaluation.

## Limitations

This project is an academic prototype under development. It is not a certified driver safety system and should not be relied upon as a replacement for driver attention or established vehicle safety features.

## Author

**Rishabh Tiwari**

- GitHub: https://github.com/wth-rishabh

---

*Developed for academic and learning purposes as part of MSc Mathematics in Artificial Intelligence and Data Science.*