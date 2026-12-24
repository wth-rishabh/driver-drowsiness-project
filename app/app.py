
import time
import threading

import cv2
import pandas as pd
import streamlit as st

from src.detector import DrowsinessDetector
from src.database import (
    initialize_database,
    start_session,
    save_reading,
    finish_session,
    get_connection,
)

class LatestFrameCamera:
    """Continuously reads the camera and keeps only the newest frame."""

    def __init__(self, source):
        self.capture = cv2.VideoCapture(source)

        # Ask OpenCV to keep a small buffer where supported.
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.lock = threading.Lock()
        self.frame = None
        self.stopped = False

        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError("Could not open camera stream.")

        self.thread = threading.Thread(
            target=self._update,
            daemon=True
        )
        self.thread.start()

    def _update(self):
        while not self.stopped:
            success, frame = self.capture.read()

            if success:
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.01)

    def isOpened(self):
        return self.capture.isOpened()
    def set(self, property_id, value):
        return self.capture.set(property_id, value)

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None

            return True, self.frame.copy()

    def release(self):
        self.stopped = True

        if self.thread.is_alive():
            self.thread.join(timeout=2)

        self.capture.release()


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Driver Drowsiness Detection",
    page_icon="🚗",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM DASHBOARD DESIGN
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #101827;
    color: #F1F5F9;
}

[data-testid="stSidebar"] {
    background-color: #0B1422;
    border-right: 1px solid #26364A;
}

h1, h2, h3 {
    color: #F1F5F9;
}

p, label {
    color: #CBD5E1;
}

[data-testid="stMetric"] {
    background-color: #1B2A40;
    border: 1px solid #30445F;
    padding: 18px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    color: #5EEAD4;
}

.stButton > button {
    border-radius: 8px;
    border: 1px solid #2DD4BF;
    background-color: #14B8A6;
    color: #071827;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #0D9488;
    color: white;
    border: 1px solid #5EEAD4;
}

[data-testid="stDataFrame"] {
    border: 1px solid #30445F;
    border-radius: 10px;
}

hr {
    border-color: #30445F;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# PAGE HEADER
# --------------------------------------------------

st.title("🚗 Driver Drowsiness Detection System")

st.caption(
    "Personalized eye monitoring using MediaPipe Face Landmarks and EAR"
)


# --------------------------------------------------
# DATABASE INITIALIZATION
# --------------------------------------------------

initialize_database()


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

defaults = {
    "camera_source": "Laptop Webcam",
    "started": False,
    "camera": None,
    "detector": None,
    "session_id": None,
    "last_saved_at": 0.0,
    "notice": None,
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------------------------
# CAMERA CONTROLS
# --------------------------------------------------

st.sidebar.header("Camera Controls")

camera_source = st.sidebar.radio(
    "Choose Camera",
    ["Laptop Webcam", "Android Mobile Camera"],
    disabled=st.session_state.started
)

phone_camera_url = st.sidebar.text_input(
    "Android Camera URL",
    value="http://192.168.1.4:8080/video",
    disabled=st.session_state.started
)

if camera_source == "Android Mobile Camera":
    st.sidebar.caption("Keep IP Webcam running on your phone.")


start_col, stop_col = st.sidebar.columns(2)


# START DETECTION

if start_col.button(
    "Start",
    disabled=st.session_state.started,
    use_container_width=True
):

    if camera_source == "Laptop Webcam":
        camera_source_value = 0
    else:
        camera_source_value = phone_camera_url

    try:
        camera = LatestFrameCamera(camera_source_value)

    except Exception as error:
        st.sidebar.error(f"Camera error: {error}")
        camera = None

    if camera is None:
        st.stop()

    if not camera.isOpened():

        st.sidebar.error(
            "Could not open the selected camera."
        )

        camera.release()

    else:

        try:

            detector = DrowsinessDetector()

            session_id = start_session()

            st.session_state.camera = camera
            st.session_state.detector = detector
            st.session_state.session_id = session_id
            st.session_state.last_saved_at = 0.0
            st.session_state.camera_source = camera_source
            st.session_state.started = True
            st.session_state.notice = None

            st.rerun()

        except Exception as error:

            camera.release()

            st.sidebar.error(
                f"Could not start detection: {error}"
            )


# STOP DETECTION

if stop_col.button(
    "Stop",
    disabled=not st.session_state.started,
    use_container_width=True
):

    detector = st.session_state.detector
    camera = st.session_state.camera
    session_id = st.session_state.session_id

    try:

        if detector is not None and session_id is not None:

            finish_session(
                session_id,
                detector.blink_count,
                detector.warning_count
            )

        st.session_state.notice = (
            "Session stopped and saved successfully."
        )

    except Exception as error:

        st.session_state.notice = (
            f"Error while saving session: {error}"
        )

    finally:

        if camera is not None:
            camera.release()

        if detector is not None:
            detector.close()

        st.session_state.started = False
        st.session_state.camera = None
        st.session_state.detector = None
        st.session_state.session_id = None


# --------------------------------------------------
# SESSION NOTIFICATION
# --------------------------------------------------

if st.session_state.notice:

    st.success(st.session_state.notice)


# --------------------------------------------------
# LIVE CAMERA DETECTION
# --------------------------------------------------

@st.fragment(run_every=0.15)
def live_detection():

    if not st.session_state.started:

        st.info(
            "Press Start to begin monitoring."
        )

        return

    camera = st.session_state.camera
    detector = st.session_state.detector
    session_id = st.session_state.session_id

    if camera is None or detector is None:

        st.warning(
            "Camera or detector is unavailable."
        )

        return

    success, frame = camera.read()

    if not success:
        st.warning(
            "Unable to read camera frame."
        )
        return

    # Rotate Android camera frame to portrait orientation
    if st.session_state.camera_source == "Android Mobile Camera":
        frame = cv2.rotate(
            frame,
            cv2.ROTATE_90_CLOCKWISE
        )

    # Process camera frame
    processed_frame = detector.process_frame(frame)

    # Get detection statistics
    stats = detector.get_stats()

    # Save readings approximately once per second
    current_time = time.monotonic()

    if current_time - st.session_state.last_saved_at >= 1.0:

        save_reading(
            session_id,
            stats["ear"],
            stats["status"],
            stats["threshold"]
        )

        st.session_state.last_saved_at = current_time

    # Convert BGR to RGB
    display_frame = cv2.cvtColor(
        processed_frame,
        cv2.COLOR_BGR2RGB
    )

    # --------------------------------------------------
    # TWO-COLUMN DASHBOARD
    # --------------------------------------------------

    camera_col, stats_col = st.columns(
        [2, 1],
        gap="large"
    )

    # LEFT: CAMERA FEED

    with camera_col:

        st.subheader("Live Camera Feed")

        st.image(
            display_frame,
            channels="RGB",
            use_container_width=True
        )

    # RIGHT: DETECTION STATISTICS

    with stats_col:

        st.subheader("Detection Statistics")

        st.metric(
            "Current EAR",
            f"{stats['ear']:.3f}"
            if stats["ear"] is not None else "N/A"
        )

        metric_col1, metric_col2 = st.columns(2)

        metric_col1.metric(
            "Blink Count",
            stats["blink_count"]
        )

        metric_col2.metric(
            "Warnings",
            stats["warning_count"]
        )

        st.metric(
            "Average EAR",
            f"{stats['average_ear']:.3f}"
            if stats["average_ear"] is not None else "N/A"
        )

        st.divider()

        # DETECTION STATUS

        st.subheader("Current Status")

        if "WARNING" in stats["status"]:

            st.error(
                f"⚠️ {stats['status']}"
            )

        elif stats["status"] == "EYES OPEN":

            st.success(
                f"🟢 {stats['status']}"
            )

        elif stats["status"] == "NO FACE":

            st.warning(
                stats["status"]
            )

        else:

            st.info(
                stats["status"]
            )

        # PERSONALIZED CALIBRATION

        st.subheader("Personalized Calibration")

        st.progress(
            stats["calibration_progress"]
        )

        if stats["threshold"] is not None:

            st.write(
                f"Personalized EAR Threshold: "
                f"{stats['threshold']:.3f}"
            )

        else:

            st.caption(
                "Calibrating... Keep your face visible."
            )


# --------------------------------------------------
# DISPLAY LIVE DETECTION
# --------------------------------------------------

live_detection()


# --------------------------------------------------
# SESSION HISTORY
# --------------------------------------------------

st.divider()

st.header("📊 Previous Session History")

connection = get_connection()

try:

    history = pd.read_sql_query(
        """
        SELECT
            id AS Session,
            start_time AS Started,
            end_time AS Ended,
            ROUND(duration_seconds, 1) AS Duration_Seconds,
            blink_count AS Blinks,
            warning_count AS Warnings,
            ROUND(average_ear, 3) AS Average_EAR,
            ROUND(personalized_threshold, 3) AS Threshold

        FROM sessions

        WHERE end_time IS NOT NULL

        ORDER BY id DESC

        LIMIT 10
        """,
        connection
    )

finally:

    connection.close()


if history.empty:

    st.info(
        "No completed sessions yet."
    )

else:

    st.dataframe(
        history,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "M.Sc. Mathematics (AI & Data Science) Project | 2026"
)

st.caption(
    "Note: This is an experimental prototype, "
    "not a certified driver-safety system."
)
