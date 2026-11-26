
import streamlit as st
import streamlit.components.v1 as components
import tensorflow as tf
import tensorflow_hub as hub
import librosa
import numpy as np
import pandas as pd
from ultralytics import YOLO
import cv2
import os
import tempfile
import io
import uuid
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from datetime import datetime
from traffic_utils import (
    get_traffic_density,
    get_vehicle_count_and_confidence,
    get_frame_interval,
    should_log_emergency_verification,
)


PROJECT_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="AI Traffic Management System",
    page_icon="🚦",
    layout="wide"
)


@st.cache_resource
def load_models():
    yolo_model = YOLO(str(PROJECT_DIR / "yolo11n.pt"))
    yamnet_model = hub.load("https://tfhub.dev/google/yamnet/1")
    class_map_path = yamnet_model.class_map_path().numpy().decode("utf-8")
    class_names = pd.read_csv(class_map_path)["display_name"].tolist()
    return yolo_model, yamnet_model, class_names


st.title("🚦 AI-Based Context-Aware Honking Detection")
st.caption(
    "Audio classification, vehicle detection and simulated intelligent traffic signals"
)

with st.spinner("Loading AI models..."):
    yolo_model, yamnet_model, class_names = load_models()


if "analysis" not in st.session_state:
    st.session_state.analysis = None

if "emergency_verified" not in st.session_state:
    st.session_state.emergency_verified = False

if "emergency_lane" not in st.session_state:
    st.session_state.emergency_lane = "North"

if "analysis_logged_id" not in st.session_state:
    st.session_state.analysis_logged_id = None

if "verification_logged_id" not in st.session_state:
    st.session_state.verification_logged_id = None

if "analysis_tasks" not in st.session_state:
    st.session_state.analysis_tasks = None

if "signal_phase" not in st.session_state:
    st.session_state.signal_phase = "NS_GREEN"

if "signal_phase_started" not in st.session_state:
    st.session_state.signal_phase_started = time.time()


ANALYSIS_LOG_FILE = str(PROJECT_DIR / "traffic_analysis_logs.csv")
SIGNAL_HISTORY_FILE = str(PROJECT_DIR / "traffic_signal_history.csv")


def append_history(file_path, row):
    """Append one event to a local CSV history file."""
    new_row = pd.DataFrame([row])
    if os.path.exists(file_path):
        new_row.to_csv(file_path, mode="a", header=False, index=False)
    else:
        new_row.to_csv(file_path, index=False)


def get_traffic_density(vehicle_count):
    # Prototype thresholds based on the average number of vehicles detected per sampled frame.
    if vehicle_count < 3:
        return "LOW"
    elif vehicle_count < 8:
        return "MEDIUM"
    return "HIGH"


def get_signal_status(decision, verified, lane):
    if decision == "VERIFY_EMERGENCY":
        if not verified:
            return "ALL RED - WAITING FOR VERIFICATION"
        return f"{lane.upper()} GREEN - EMERGENCY PRIORITY"
    return "NORTH/SOUTH GREEN - EAST/WEST RED"


st.sidebar.header("Upload Input Files")

audio_file = st.sidebar.file_uploader(
    "Upload traffic audio (WAV)",
    type=["wav"]
)

video_file = st.sidebar.file_uploader(
    "Upload traffic video",
    type=["mp4", "avi", "mov"]
)


def get_class_score(scores, keywords):
    matching_indices = []

    for i, name in enumerate(class_names):
        name_lower = name.lower()

        if any(keyword in name_lower for keyword in keywords):
            matching_indices.append(i)

    if not matching_indices:
        return 0.0

    return float(np.mean(scores[:, matching_indices]))




def classify_audio(audio_data):
    audio, sample_rate = librosa.load(
        io.BytesIO(audio_data),
        sr=16000,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("The uploaded audio file is empty.")

    waveform = tf.convert_to_tensor(audio, dtype=tf.float32)

    scores, embeddings, spectrogram = yamnet_model(waveform)
    scores = scores.numpy()

    horn_indices = [
        i for i, name in enumerate(class_names)
        if any(word in name.lower() for word in
               ["vehicle horn", "car horn", "honking"])
    ]

    siren_indices = [
        i for i, name in enumerate(class_names)
        if "siren" in name.lower()
    ]

    horn_score = (
        float(np.mean(scores[:, horn_indices]))
        if horn_indices else 0.0
    )

    siren_class_scores = [
        float(np.mean(scores[:, i]))
        for i in siren_indices
    ]

    siren_score = (
        max(siren_class_scores)
        if siren_class_scores else 0.0
    )

    mean_scores = np.mean(scores, axis=0)
    top_indices = np.argsort(mean_scores)[-10:][::-1]

    return horn_score, siren_score




def traffic_decision(horn_score, siren_score, vehicle_count):
    if siren_score >= 0.20 and siren_score > horn_score * 2:
        return "VERIFY_EMERGENCY"

    elif horn_score >= 0.08 and horn_score > siren_score * 2:
        if vehicle_count >= 5:
            return "HONKING_IN_CONGESTION"
        else:
            return "HONKING_DETECTED"

    else:
        return "NORMAL"


def process_video(video_data, model):
    input_path = None
    output_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as temp_input:
            temp_input.write(video_data)
            input_path = temp_input.name

        cap = cv2.VideoCapture(input_path)

        if not cap.isOpened():
            raise ValueError("Unable to open the uploaded video.")

        fps = cap.get(cv2.CAP_PROP_FPS)

        if not fps or fps <= 0:
            fps = 25

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if width <= 0 or height <= 0:
            raise ValueError("Invalid video dimensions.")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        frame_interval = get_frame_interval(fps, 1)

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as temp_output:
            output_path = temp_output.name

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        writer = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (width, height)
        )

        if not writer.isOpened():
            raise ValueError("Unable to create the processed video.")

        frame_number = 0
        frames_processed = 0
        vehicle_counts = []
        detection_confidences = []
        last_annotated_frame = None
        first_annotated_frame = None

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            if frame_number % frame_interval == 0:
                results = model(frame, verbose=False)

                annotated_frame = results[0].plot()

                detected_classes = results[0].boxes.cls.cpu().numpy()
                detected_confidences = results[0].boxes.conf.cpu().numpy()
                vehicle_count, vehicle_confidence = get_vehicle_count_and_confidence(
                    detected_classes, detected_confidences
                )
                if vehicle_confidence > 0:
                    detection_confidences.append(vehicle_confidence)

                vehicle_counts.append(vehicle_count)

                last_annotated_frame = annotated_frame.copy()

                if first_annotated_frame is None:
                    first_annotated_frame = annotated_frame.copy()

                frames_processed += 1

            if last_annotated_frame is not None:
                writer.write(last_annotated_frame)
            else:
                writer.write(frame)

            frame_number += 1

        cap.release()
        writer.release()

        if frames_processed == 0:
            raise ValueError("No video frames could be processed.")

        average_vehicle_count = float(np.mean(vehicle_counts))
        average_detection_confidence = (
            float(np.mean(detection_confidences))
            if detection_confidences else 0.0
        )

        with open(output_path, "rb") as file:
            output_video = file.read()

        return (
            average_vehicle_count,
            first_annotated_frame,
            frames_processed,
            output_video,
            average_detection_confidence,
            None
        )

    except Exception as error:
        return None, None, 0, None, 0.0, str(error)

    finally:
        if input_path and os.path.exists(input_path):
            os.remove(input_path)

        if output_path and os.path.exists(output_path):
            os.remove(output_path)


st.sidebar.divider()

run_button = st.sidebar.button(
    "Run AI Traffic Simulation",
    type="primary",
    use_container_width=True
)


NORMAL_PHASE_SEQUENCE = [
    ("NS_GREEN", 12),
    ("NS_YELLOW", 3),
    ("ALL_RED", 2),
    ("EW_GREEN", 12),
    ("EW_YELLOW", 3),
    ("ALL_RED", 2),
]


def green_duration(vehicle_count):
    if vehicle_count >= 8:
        return 30
    if vehicle_count >= 3:
        return 20
    return 12


def advance_normal_phase(vehicle_count=0):
    phase = st.session_state.signal_phase
    elapsed = time.time() - st.session_state.signal_phase_started
    if phase == "NS_GREEN":
        duration = green_duration(vehicle_count)
        next_phase = "NS_YELLOW"
    elif phase == "EW_GREEN":
        duration = green_duration(vehicle_count)
        next_phase = "EW_YELLOW"
    elif phase in ("NS_YELLOW", "EW_YELLOW"):
        duration = 3
        next_phase = "ALL_RED_NS" if phase == "NS_YELLOW" else "ALL_RED_EW"
    elif phase in ("ALL_RED_NS", "ALL_RED_EW"):
        duration = 2
        next_phase = "EW_GREEN" if phase == "ALL_RED_NS" else "NS_GREEN"
    else:
        duration = green_duration(vehicle_count)
        next_phase = "NS_YELLOW"

    if elapsed >= duration:
        st.session_state.signal_phase = next_phase
        st.session_state.signal_phase_started = time.time()


def phase_lights():
    phase = st.session_state.signal_phase
    if phase == "NS_GREEN":
        return "green", "green", "red", "red"
    if phase == "EW_GREEN":
        return "red", "red", "green", "green"
    if phase == "NS_YELLOW":
        return "yellow", "yellow", "red", "red"
    if phase == "EW_YELLOW":
        return "red", "red", "yellow", "yellow"
    if phase.startswith("EM_GREEN_"):
        lane = phase.replace("EM_GREEN_", "").lower()
        return tuple("green" if lane == name else "red" for name in ("north", "south", "east", "west"))
    if phase.startswith("EM_YELLOW_"):
        lane = phase.replace("EM_YELLOW_", "").lower()
        return tuple("yellow" if lane == name else "red" for name in ("north", "south", "east", "west"))
    return "red", "red", "red", "red"


def render_live_junction(title="Live Traffic Junction"):
    north, south, east, west = phase_lights()
    def light(color):
        return f'<span style="display:inline-block;width:18px;height:18px;border-radius:50%;background:{color};border:2px solid #111;"></span>'
    st.subheader(title)
    phase = st.session_state.signal_phase
    if phase in ("NS_GREEN", "EW_GREEN"):
        duration = green_duration(
            st.session_state.analysis["vehicle_count"]
            if st.session_state.analysis else 0
        )
    elif "YELLOW" in phase:
        duration = 3
    else:
        duration = 2
    remaining = max(0, duration - int(time.time() - st.session_state.signal_phase_started))
    st.caption(f"{phase.replace('_', ' ')} — {remaining}s remaining")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"**North** {light(north)}", unsafe_allow_html=True)
    c2.markdown(f"**South** {light(south)}", unsafe_allow_html=True)
    c3.markdown(f"**East** {light(east)}", unsafe_allow_html=True)
    c4.markdown(f"**West** {light(west)}", unsafe_allow_html=True)


if run_button:
    if audio_file is None or video_file is None:
        st.warning("Please upload both an audio file and a traffic video.")
    else:
        st.session_state.analysis = None
        st.session_state.emergency_verified = False
        st.session_state.verification_logged_id = None
        st.session_state.signal_phase = "NS_GREEN"
        st.session_state.signal_phase_started = time.time()
        executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="traffic-analysis")
        st.session_state.analysis_tasks = {
            "executor": executor,
            "audio": executor.submit(classify_audio, audio_file.getvalue()),
            "video": executor.submit(process_video, video_file.getvalue(), yolo_model),
            "audio_name": audio_file.name,
            "video_name": video_file.name,
            "video_bytes": video_file.getvalue(),
        }
        st.rerun()


tasks = st.session_state.analysis_tasks
if tasks is not None:
    audio_done = tasks["audio"].done()
    video_done = tasks["video"].done()
    vehicle_hint = (
        st.session_state.analysis["vehicle_count"]
        if st.session_state.analysis else 0
    )
    if st.session_state.signal_phase in (
        "NS_GREEN", "NS_YELLOW", "EW_GREEN", "EW_YELLOW",
        "ALL_RED_NS", "ALL_RED_EW"
    ):
        advance_normal_phase(vehicle_hint)

    render_live_junction("Live Signal — Analyses Running in Parallel")
    p1, p2 = st.columns(2)
    p1.success("Audio analysis complete.") if audio_done else p1.info("Audio analysis running...")
    p2.success("Video analysis complete.") if video_done else p2.info("Video analysis running...")

    if audio_done and video_done:
        try:
            horn_score, siren_score = tasks["audio"].result()
            vehicle_result = tasks["video"].result()
            vehicle_count, annotated_frame, frames_processed, annotated_video, detection_confidence, video_error = vehicle_result
            if video_error:
                st.error("Video processing failed: " + video_error)
            else:
                decision = traffic_decision(horn_score, siren_score, vehicle_count)
                analysis_id = str(uuid.uuid4())
                st.session_state.analysis = {
                    "horn": horn_score,
                    "siren": siren_score,
                    "vehicle_count": vehicle_count,
                    "detection_confidence": detection_confidence,
                    "density": get_traffic_density(vehicle_count),
                    "decision": decision,
                    "analysis_id": analysis_id,
                    "analysis_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "annotated_frame": annotated_frame,
                    "frames_processed": frames_processed,
                    "annotated_video": annotated_video,
                    "audio_filename": tasks["audio_name"],
                    "video_filename": tasks["video_name"],
                    "video_bytes": tasks["video_bytes"],
                }
                current = st.session_state.analysis
                append_history(ANALYSIS_LOG_FILE, {
                    "Analysis ID": analysis_id,
                    "Timestamp": current["analysis_time"],
                    "Audio File": current["audio_filename"],
                    "Video File": current["video_filename"],
                    "Horn Score": round(horn_score, 4),
                    "Siren Score": round(siren_score, 4),
                    "YOLO Mean Detection Confidence": round(detection_confidence, 4),
                    "Average Vehicles Per Sampled Frame": round(vehicle_count, 2),
                    "Traffic Density": current["density"],
                    "AI Decision": decision,
                })
                st.session_state.analysis_logged_id = analysis_id
                append_history(SIGNAL_HISTORY_FILE, {
                    "Timestamp": current["analysis_time"],
                    "Analysis ID": analysis_id,
                    "Event": "AI signal decision",
                    "Signal Status": get_signal_status(decision, False, st.session_state.emergency_lane),
                })
                if decision == "VERIFY_EMERGENCY":
                    st.session_state.signal_phase = "ALL_RED_WAIT"
                    st.session_state.signal_phase_started = time.time()
                st.success("AI traffic analysis completed successfully.")
        except Exception as error:
            st.error("Analysis failed: " + str(error))
        finally:
            tasks["executor"].shutdown(wait=False)
            st.session_state.analysis_tasks = None
    else:
        time.sleep(1)
        st.rerun()


if st.session_state.analysis is not None:

    result = st.session_state.analysis

    st.divider()
    st.header("AI Analysis Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Vehicle Count (Average)",
        f"{result['vehicle_count']:.2f}"
    )

    col2.metric(
        "Horn Score",
        f"{result['horn']:.4f}"
    )

    col3.metric(
        "Siren Score",
        f"{result['siren']:.4f}"
    )

    density_col, confidence_col, time_col = st.columns(3)
    density_col.metric("Traffic Density", result.get("density", get_traffic_density(result["vehicle_count"])))
    confidence_col.metric(
        "YOLO Mean Detection Confidence",
        f"{result.get('detection_confidence', 0.0) * 100:.1f}%"
    )
    time_col.metric("Analysis Time", result.get("analysis_time", "N/A"))

    st.caption(
        "Density is a prototype estimate based on average detections per sampled frame. "
        "YOLO confidence is the mean confidence of detected objects, not overall system accuracy."
    )

    st.subheader("AI Traffic Decision")

    decision = result["decision"]

    if decision == "VERIFY_EMERGENCY":
        st.warning(
            "Possible emergency siren detected. Manual verification required."
        )

    elif decision == "HONKING_IN_CONGESTION":
        st.warning("Honking detected in a congested traffic situation.")

    elif decision == "HONKING_DETECTED":
        st.info("Vehicle honking detected.")

    else:
        st.success("Normal traffic sound detected.")

    st.write("**Decision:**", decision)

    st.divider()

    st.header("Traffic Video Analysis")

    st.write("**Uploaded Video:**", result["video_filename"])

    st.video(video_file.getvalue())

    st.subheader("YOLO Vehicle Detection Sample Frame")

    if result["annotated_frame"] is not None:
        st.image(
            cv2.cvtColor(
                result["annotated_frame"],
                cv2.COLOR_BGR2RGB
            ),
            caption="Detected vehicles using YOLO11n"
        )

    st.write(
        "**Frames processed:**",
        result["frames_processed"]
    )

    st.subheader("Processed Traffic Video")

    st.video(result["annotated_video"])

    st.download_button(
        label="Download Annotated Traffic Video",
        data=result["annotated_video"],
        file_name="traffic_detection_output.mp4",
        mime="video/mp4"
    )

    st.divider()

    st.header("AI Analysis Report")

    emergency_status = (
        "Verified manually"
        if st.session_state.emergency_verified
        else "Not verified"
    )

    report = pd.DataFrame([{
        "Audio File": result["audio_filename"],
        "Video File": result["video_filename"],
        "Horn Score": round(result["horn"], 4),
        "Siren Score": round(result["siren"], 4),
        "Average Vehicle Count": round(result["vehicle_count"], 2),
        "Traffic Density": result.get("density", get_traffic_density(result["vehicle_count"])),
        "YOLO Mean Detection Confidence": round(result.get("detection_confidence", 0.0), 4),
        "Frames Processed": result["frames_processed"],
        "Analysis Timestamp": result.get("analysis_time", ""),
        "Analysis ID": result.get("analysis_id", ""),
        "AI Traffic Decision": result["decision"],
        "Emergency Verification": emergency_status,
        "Selected Emergency Lane": (
            st.session_state.emergency_lane
            if st.session_state.emergency_verified
            else "Not applicable"
        )
    }])

    st.dataframe(report, use_container_width=True)

    csv_data = report.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download AI Analysis Report (CSV)",
        data=csv_data,
        file_name="AI_Traffic_Analysis_Report.csv",
        mime="text/csv"
    )

    st.divider()

    st.header("Four-Way Intelligent Traffic Signal")

    if decision == "VERIFY_EMERGENCY":

        st.warning(
            "Possible emergency detected. Confirm manually before "
            "giving priority to a lane."
        )

        selected_lane = st.selectbox(
            "Select the lane requiring emergency priority",
            ["North", "South", "East", "West"],
            index=["North", "South", "East", "West"].index(
                st.session_state.emergency_lane
            )
        )

        st.session_state.emergency_lane = selected_lane

        if not st.session_state.emergency_verified:

            if st.button("CONFIRM EMERGENCY"):
                st.session_state.emergency_verified = True
                if should_log_emergency_verification(
                    result["analysis_id"],
                    st.session_state.verification_logged_id
                ):
                    append_history(SIGNAL_HISTORY_FILE, {
                        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "Analysis ID": result["analysis_id"],
                        "Event": "Manual emergency verification",
                        "Signal Status": get_signal_status(
                            decision, True, st.session_state.emergency_lane
                        )
                    })
                    st.session_state.verification_logged_id = result["analysis_id"]
                st.session_state.signal_phase = "EM_GREEN_" + st.session_state.emergency_lane
                st.session_state.signal_phase_started = time.time()
                st.rerun()

        else:
            st.success(
                "Emergency manually verified. Priority assigned to "
                + st.session_state.emergency_lane
                + " lane."
            )

            if st.button("Reset Emergency Verification"):
                st.session_state.emergency_verified = False
                st.session_state.verification_logged_id = None
                st.session_state.signal_phase = "ALL_RED_WAIT"
                st.session_state.signal_phase_started = time.time()
                append_history(SIGNAL_HISTORY_FILE, {
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Analysis ID": result["analysis_id"],
                    "Event": "Emergency verification reset",
                    "Signal Status": "ALL RED - VERIFICATION RESET"
                })
                st.rerun()

    intersection_html = """
    <html>
    <head>
    <style>
    body {
        background: #f0f2f6;
        font-family: Arial;
        text-align: center;
    }

    .junction {
        position: relative;
        width: 340px;
        height: 340px;
        margin: 15px auto;
        background: #555;
        border-radius: 10px;
    }

    .road {
        position: absolute;
        background: #444;
    }

    .vertical {
        width: 100px;
        height: 100%;
        left: 120px;
    }

    .horizontal {
        width: 100%;
        height: 100px;
        top: 120px;
    }

    .signal {
        position: absolute;
        background: white;
        border-radius: 8px;
        padding: 7px;
        width: 70px;
        font-weight: bold;
    }

    .light {
        width: 22px;
        height: 22px;
        border-radius: 50%;
        margin: 4px auto;
        border: 2px solid #222;
    }

    .green { background: #00c853; }
    .red { background: #e53935; }
    .yellow { background: #facc15; }

    .north { top: 5px; left: 135px; }
    .south { bottom: 5px; left: 135px; }
    .east { right: 5px; top: 135px; }
    .west { left: 5px; top: 135px; }
    </style>
    </head>

    <body>
    <h3>Four-Way Traffic Junction</h3>

    <div class="junction">
        <div class="road vertical"></div>
        <div class="road horizontal"></div>

        <div class="signal north">
            NORTH
            <div id="north" class="light red"></div>
        </div>

        <div class="signal south">
            SOUTH
            <div id="south" class="light red"></div>
        </div>

        <div class="signal east">
            EAST
            <div id="east" class="light red"></div>
        </div>

        <div class="signal west">
            WEST
            <div id="west" class="light red"></div>
        </div>
    </div>
    </body>
    </html>
    """

    phase = st.session_state.signal_phase
    elapsed = time.time() - st.session_state.signal_phase_started
    if phase.startswith("EM_GREEN_"):
        if elapsed >= 30:
            st.session_state.signal_phase = "EM_YELLOW_" + st.session_state.emergency_lane
            st.session_state.signal_phase_started = time.time()
    elif phase.startswith("EM_YELLOW_"):
        if elapsed >= 3:
            st.session_state.signal_phase = "ALL_RED_WAIT"
            st.session_state.signal_phase_started = time.time()
    elif phase == "ALL_RED_WAIT" and st.session_state.emergency_verified:
        if elapsed >= 2:
            st.session_state.signal_phase = "NS_GREEN"
            st.session_state.signal_phase_started = time.time()
    elif decision != "VERIFY_EMERGENCY":
        advance_normal_phase(result["vehicle_count"])

    north_light, south_light, east_light, west_light = phase_lights()

    intersection_html = intersection_html.replace(
        'id="north" class="light red"',
        f'id="north" class="light {north_light}"'
    )

    intersection_html = intersection_html.replace(
        'id="south" class="light red"',
        f'id="south" class="light {south_light}"'
    )

    intersection_html = intersection_html.replace(
        'id="east" class="light red"',
        f'id="east" class="light {east_light}"'
    )

    intersection_html = intersection_html.replace(
        'id="west" class="light red"',
        f'id="west" class="light {west_light}"'
    )

    components.html(
        intersection_html,
        height=430,
        scrolling=False
    )

    st.subheader("Signal Status")

    signal_col1, signal_col2, signal_col3, signal_col4 = st.columns(4)

    signal_col1.write("**North:** " + north_light.upper())
    signal_col2.write("**South:** " + south_light.upper())
    signal_col3.write("**East:** " + east_light.upper())
    signal_col4.write("**West:** " + west_light.upper())

    st.divider()
    st.header("📊 Traffic Monitoring Dashboard")

    if decision == "VERIFY_EMERGENCY" and not st.session_state.emergency_verified:
        status_color = "#b45309"
        status_background = "#fff7ed"
        status_title = "POSSIBLE EMERGENCY — VERIFY MANUALLY"
        status_description = "All signals remain RED until a person confirms the alert and selects a lane."
    elif decision == "VERIFY_EMERGENCY" and st.session_state.emergency_verified:
        status_color = "#15803d"
        status_background = "#f0fdf4"
        status_title = "EMERGENCY VERIFIED MANUALLY"
        status_description = f"Simulated priority assigned to the {st.session_state.emergency_lane} direction."
    elif decision == "HONKING_IN_CONGESTION":
        status_color = "#b45309"
        status_background = "#fff7ed"
        status_title = "HONKING DETECTED IN HIGH-DENSITY TRAFFIC"
        status_description = "The system detected horn activity in congested traffic."
    elif decision == "HONKING_DETECTED":
        status_color = "#1d4ed8"
        status_background = "#eff6ff"
        status_title = "VEHICLE HONKING DETECTED"
        status_description = "The system detected vehicle horn activity."
    else:
        status_color = "#15803d"
        status_background = "#f0fdf4"
        status_title = "NORMAL TRAFFIC"
        status_description = "No horn or siren condition crossed the current decision thresholds."

    st.markdown(
        f'''<div style="background:{status_background};border-left:5px solid {status_color};padding:14px 18px;border-radius:8px;margin:8px 0 16px 0;">
        <div style="font-size:17px;font-weight:700;color:{status_color};">{status_title}</div>
        <div style="font-size:13px;color:#4b5563;margin-top:4px;">{status_description}</div>
        </div>''',
        unsafe_allow_html=True
    )

    dash1, dash2, dash3 = st.columns(3)
    dash1.metric(
        "Traffic Density",
        result.get("density", get_traffic_density(result["vehicle_count"]))
    )
    dash2.metric("Average Vehicles / Frame", f"{result['vehicle_count']:.2f}")
    dash3.metric(
        "YOLO Detection Confidence",
        f"{result.get('detection_confidence', 0.0) * 100:.1f}%"
    )

    st.caption(
        "Summary of the latest uploaded-sample analysis. Signal operation is simulated; "
        "possible emergency alerts require manual verification."
    )
    time.sleep(1)
    st.rerun()

else:
    st.info(
        "Upload a WAV audio file and a traffic video using the sidebar, "
        "then click Run AI Traffic Simulation."
    )
