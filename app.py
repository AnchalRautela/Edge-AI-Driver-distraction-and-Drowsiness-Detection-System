import av
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

st.set_page_config(
    page_title="Edge AI Driver Safety and Monitoring System",
    layout="wide",
)

# --- Header & Sidebar Controls ---
st.title("Edge AI Driver Safety and Monitoring System")
st.caption("Startup and Entrepreneurship Assessment Project | Universal Edge AI Safety")

with st.sidebar:
    st.header("Safety Controls")
    vehicle_type = st.selectbox(
        "Vehicle Segment",
        ["Personal Car", "Cab / Ride-Hailing", "Delivery Van", "Bus", "Commercial Truck"],
    )
    sensitivity = st.slider("Alert Sensitivity Threshold (frames)", 5, 60, 20)
    camera_mode = st.radio(
        "Camera Mode",
        ["Live Stream (WebRTC)", "Snapshot Fallback"],
    )
    st.divider()
    st.markdown("**Deployment Note:** Processing runs on browser/edge frames with zero `cv2.VideoCapture(0)` server dependency.")


def analyze_frame_for_fatigue(img: np.ndarray, closed_frames: int, threshold: int) -> tuple[np.ndarray, int, str]:
    """Lightweight OpenCV edge check (v1.0 placeholder for EAR / MediaPipe v2.0)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(np.mean(gray))

    # Replace this heuristic with Eye Aspect Ratio (EAR) or head-pose logic in v2.0
    if mean_brightness < 35.0:
        closed_frames += 1
    else:
        closed_frames = max(0, closed_frames - 1)

    if closed_frames >= threshold:
        status = "ALERT: FATIGUE / LOW-LIGHT"
        color = (0, 0, 255)
    else:
        status = "ACTIVE / MONITORING"
        color = (0, 200, 0)

    cv2.putText(img, f"Segment: {vehicle_type}", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(img, f"Status: {status}", (18, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    cv2.putText(img, f"Frames: {closed_frames}/{threshold}", (18, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
    return img, closed_frames, status


class FatigueMonitorProcessor(VideoProcessorBase):
    def __init__(self) -> None:
        self.closed_frames = 0
        self.threshold = 20

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        annotated, self.closed_frames, _ = analyze_frame_for_fatigue(
            img, self.closed_frames, self.threshold
        )
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


# --- Main Workspaces ---
tab_live, tab_analytics, tab_pitch = st.tabs(
    ["Live Monitoring", "Fleet Analytics", "Startup Pitch"]
)

with tab_live:
    st.subheader(f"Cabin Feed — {vehicle_type}")

    if camera_mode == "Live Stream (WebRTC)":
        ctx = webrtc_streamer(
            key="edge-driver-safety",
            video_processor_factory=FatigueMonitorProcessor,
            rtc_configuration=RTCConfiguration(
                {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
            ),
            media_stream_constraints={"video": True, "audio": False},
        )
        if ctx.video_processor:
            ctx.video_processor.threshold = sensitivity
        st.info("Click **START** and allow browser camera access. If venue Wi-Fi blocks WebRTC, switch to **Snapshot Fallback** in the sidebar.")
    else:
        snap = st.camera_input("Capture driver frame")
        if snap is not None:
            raw = np.asarray(bytearray(snap.getvalue()), dtype=np.uint8)
            bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            annotated, frames_hit, status = analyze_frame_for_fatigue(bgr, sensitivity, sensitivity)
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=status, use_container_width=True)
            st.write(f"Evaluated frame count against threshold: **{frames_hit}**")

with tab_analytics:
    st.subheader("Telemetry & Safety Benchmarks")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Monitored Vehicles", "1,240", "+8.4%")
    c2.metric("Fatigue Alerts / Day", "312", "-19.2%")
    c3.metric("Edge Latency", "< 35 ms", "Offline-ready")
    c4.metric("Est. Crash Reduction", "20–35%", "Target")

    chart_df = pd.DataFrame(
        {
            "Hour": ["00:00", "04:00", "08:00", "12:00", "16:00", "20:00"],
            "Drowsiness Events": [48, 62, 19, 14, 22, 37],
            "Distraction Events": [15, 18, 34, 29, 31, 26],
        }
    ).set_index("Hour")
    st.line_chart(chart_df)

with tab_pitch:
    st.subheader("Why It Matters (India Road Safety Context)")
    st.markdown(
        """
        - **Annual burden:** ~5.13 lakh road accidents and ~1.83 lakh deaths per year in India.
        - **Fatigue & distraction:** Drowsiness drives 16–20% of crashes (up to 40% on highways); distraction adds over 1.51 lakh reported incidents.
        - **Universal fit:** Built for personal cars, cabs, delivery vans, buses, and trucks without heavy proprietary hardware.
        - **Roadmap:** v1.0 OpenCV temporal frame thresholding today -> v2.0 EAR facial landmarks, head pose, and TinyML/MediaPipe.
        """
    )
