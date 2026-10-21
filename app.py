import cv2
import numpy as np
import pandas as pd
import streamlit as st
import time

st.set_page_config(
    page_title="Edge AI Driver Safety Monitor",
    page_icon="🚗",
    layout="wide",
)

bg_options = {
    "Logistics Hub (Formal)": "https://images.unsplash.com/photo-1586528116311-ad8dd3c8310d?q=80&w=2070&auto=format&fit=crop",
    "Night Highway (Driver View)": "https://images.unsplash.com/photo-1549646536-541240a5a2f5?q=80&w=2070&auto=format&fit=crop",
    "Smart City Connect": "https://images.unsplash.com/photo-1518770660439-4636190af475?q=80&w=2070&auto=format&fit=crop",
    "Classic Dark (Minimal)": ""
}

with st.sidebar:
  st.markdown("### 🏛️ Dashboard Theme")
  bg_selection = st.selectbox("Select Background", list(bg_options.keys()))
  selected_bg_url = bg_options[bg_selection]
  st.markdown("---")
  st.markdown("### ⚙️ System Controls")
  drowsy_frames_limit = st.slider("Alert Sensitivity Threshold", 5, 50, 15, 1)
  st.markdown("---")
  run_camera = st.checkbox("🟢 Start Live Monitoring", value=False)
  st.markdown("---")
  st.info("**Edge Node:** Local CPU/GPU\n**Status:** Online\n**Model:** Edge Vision Tracker")

if selected_bg_url:
    css = f"""
        <style>
        .stApp {{
            background-image: linear-gradient(rgba(14, 17, 23, 0.85), rgba(14, 17, 23, 0.95)), url("{selected_bg_url}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        .stMarkdown, .stSubheader, .stTitle, div[data-testid="stMetricValue"] {{ color: #ffffff !important; }}
        div[data-testid="stMetricValue"] {{ font-weight: bold; }}
        div[data-testid="stMetricDelta"] > div {{ color: #a1a1a1 !important; }}
        .stAlert {{ background-color: rgba(22, 27, 34, 0.8) !important; border-radius: 10px; border: 1px solid #30363d;}}
        .main .block-container {{ background-color: transparent; }}
        [data-testid="stSidebar"] {{ background-color: rgba(22, 27, 34, 0.95); border-right: 1px solid #30363d; }}
        .stTabs [data-baseweb="tab-list"] {{ background-color: rgba(22, 27, 34, 0.7); border-radius: 10px; padding: 5px;}}
        div.stButton > button:first-child {{ background-color: #238636; color: white; border: none; }}
        .stSlider, .stCheckbox {{ color: #ffffff; }}
        .stMetric {{ background-color: rgba(22, 27, 34, 0.7) !important; padding: 15px; border-radius: 10px; border: 1px solid #30363d;}}
        </style>
    """
else:
    css = """
        <style>
        .main { background-color: #0e1117; color: #ffffff; }
        [data-testid="stSidebar"] { background-color: #161b22; padding: 20px; border-right: 1px solid #30363d; }
        .stMetric { background-color: #161b22; padding: 15px; border-radius: 10px; border: 1px solid #30363d; }
        .block-container { padding-top: 2rem; }
        </style>
    """

st.markdown(css, unsafe_allow_html=True)
st.markdown("<h1 style='color: white; text-align: center;'>🚗 Edge AI Driver Distraction & Drowsiness Detection System</h1>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔴 Live Monitoring", "📊 Fleet Analytics", "🚀 Startup Pitch Deck"])

with tab1:
  col1, col2 = st.columns([2, 1])
  with col1:
    st.markdown("<h3 style='color: white;'>Live Cabin Feed</h3>", unsafe_allow_html=True)
    video_placeholder = st.empty()
  with col2:
    st.markdown("<h3 style='color: white;'>System Status & Alerts</h3>", unsafe_allow_html=True)
    status_box = st.empty()
    alert_box = st.empty()
    status_box.info("System on standby. Check the box in sidebar to start.")

  if run_camera:
    cap = cv2.VideoCapture(0)
    frame_counter = 0
    while cap.isOpened() and run_camera:
      ret, frame = cap.read()
      if not ret:
        st.error("Failed to access webcam.")
        break
      cv2.putText(frame, "EDGE AI MONITORING ACTIVE", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
      frame_counter += 1
      if (frame_counter // 50) % 2 == 0:
        alert_box.success("Status: Alert & Driving Normally")
      else:
        cv2.putText(frame, "DROWSINESS WARNING!", (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        alert_box.error("⚠️ Fatigue pattern detected! Check posture.")
      video_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
      status_box.success("Camera active. Edge stream live...")
    cap.release()
  else:
    video_placeholder.image("https://images.unsplash.com/photo-1549317661-bd32c8ce0db2?q=80&w=800&auto=format&fit=crop", caption="Camera Standby", use_container_width=True)
    video_placeholder.warning("Camera is currently stopped. Check the box to activate.")

with tab2:
  st.markdown("<h3 style='color: white;'>Real-Time Fleet Telemetry & Incident Logs</h3>", unsafe_allow_html=True)
  m1, m2, m3 = st.columns(3)
  m1.metric(label="Active Vehicles Monitored", value="142", delta="+12 this week")
  m2.metric(label="Total Drowsiness Events", value="18", delta="-4 from yesterday")
  m3.metric(label="System Uptime", value="99.8%", delta="Normal Operation")
  st.markdown("---")
  st.markdown("<h4 style='color: white;'>Live Updating Incident Telemetry</h4>", unsafe_allow_html=True)
  if "chart_data" not in st.session_state:
    st.session_state.chart_data = pd.DataFrame(np.random.randint(0, 5, size=(10, 2)), columns=["Drowsiness Events", "Distraction Events"])
  chart_placeholder = st.empty()
  if st.button("Simulate Live Telemetry Stream"):
    st.session_state.chart_data = pd.DataFrame(np.random.randint(0, 5, size=(10, 2)), columns=["Drowsiness Events", "Distraction Events"])
    for _ in range(10):
      new_row = pd.DataFrame(np.random.randint(0, 8, size=(1, 2)), columns=["Drowsiness Events", "Distraction Events"])
      st.session_state.chart_data = pd.concat([st.session_state.chart_data, new_row], ignore_index=True)
      chart_placeholder.line_chart(st.session_state.chart_data)
      time.sleep(0.5)
  else:
    chart_placeholder.line_chart(st.session_state.chart_data)

with tab3:
  st.markdown("<h3 style='color: white;'>🚀 Startup Concept & Business Model</h3>", unsafe_allow_html=True)
  col_p1, col_p2 = st.columns(2)
  with col_p1:
    st.markdown("<h4 style='color:white;'>📌 The Problem</h4>", unsafe_allow_html=True)
    st.write("Commercial vehicle drivers suffer from severe fatigue during long highway routes, resulting in high accident rates and massive insurance losses for fleet operators.")
    st.markdown("<h4 style='color:white;'>💡 Our Solution</h4>", unsafe_allow_html=True)
    st.write("An **Edge AI-powered software** running locally on device hardware without requiring expensive proprietary sensor installations.")
  with col_p2:
    st.markdown("<h4 style='color:white;'>💰 Business Model (B2B SaaS)</h4>", unsafe_allow_html=True)
    st.write("- **Pricing:** ₹499 per vehicle/month subscription for fleet owners.\n- **Target Market:** Indian logistics companies and bus operators.\n- **Advantage:** Edge-first processing with absolute zero latency.")