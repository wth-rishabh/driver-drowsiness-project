

# Project Progress

## Personalized Driver Drowsiness Detection System

### 1. Completed Work

- Established the project directory structure.
- Downloaded and inspected the MRL Eye Dataset.
- Inspected 84,898 MRL image entries.
- Generated MRL metadata and preprocessing reports.
- Completed duplicate-image analysis and image readability checks.
- Inspected the NTHU-DDD and UTA-RLDD datasets.
- Completed dataset label-list and image readability audits.
- Preserved original datasets and existing preprocessing outputs.
- Implemented real-time facial landmark detection using MediaPipe Face Landmarker.
- Implemented Eye Aspect Ratio (EAR) calculation.
- Developed personalized eye calibration.
- Implemented temporal eye-closure detection.
- Integrated an audible drowsiness warning.
- Developed a Streamlit dashboard.
- Integrated SQLite database storage for session history.
- Added laptop webcam and Android mobile camera input support.
- Completed initial functional testing of the application.
- Uploaded the project source code and model file to GitHub.

### 2. Dataset Inspection Summary

| Dataset | Images inspected | Unreadable |
|---|---:|---:|
| MRL Eye | 84,898 | 0 |
| NTHU-DDD | 18,000 | 0 |
| UTA-RLDD | 11,787 | 0 |

### 3. Current Detection Approach

The current application uses:

- MediaPipe Face Landmarker for facial landmark detection.
- Eye Aspect Ratio (EAR) for estimating eye openness.
- Personal calibration to establish an individual EAR threshold.
- Temporal analysis to identify prolonged eye closure.
- Audible alerts when a drowsiness warning condition is detected.

The current live implementation is based on facial landmarks and EAR. It does not depend on a separately trained CNN or YOLO model.

### 4. Functional Testing Completed

- Verified laptop webcam initialization.
- Verified eye detection and EAR changes.
- Verified personalized calibration.
- Tested normal blink handling.
- Tested prolonged eye-closure detection.
- Verified warning generation and alarm stopping after eyes reopen.
- Tested repeated eye-closure cycles.
- Tested detection under low-light conditions and slight head movement.
- Verified session stopping and SQLite history storage.

These are functional tests, not formal model-accuracy measurements.

### 5. Remaining Work

- Improve detection consistency under challenging lighting and head movement.
- Perform more extensive testing with different users and camera conditions.
- Evaluate the system using suitable datasets and documented metrics.
- Improve mobile usability and deployment.
- Complete project documentation and final academic report.

### 6. Current Status

The core real-time detection application has been implemented and successfully tested in the development environment.

Dataset inspection and preprocessing audits have also been completed. Further robustness testing, evaluation, documentation, and improvements remain ongoing.

### 7. Important Notes

- Original datasets are kept separate from the GitHub source repository.
- Dataset inspection does not imply that a separate deep-learning model has been trained.
- The application is an academic prototype and is not a certified vehicle safety system.

**Project maintained by:** Rishabh Tiwari

