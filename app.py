import streamlit as st
import cv2
import numpy as np
import time
from PIL import Image
import io

from gesture_detector import HandGestureDetector, HAS_MEDIAPIPE

# Page configuration
st.set_page_config(
    page_title="ISL Live Hand Gesture Detection",
    page_icon="🖐️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling for premium look
st.markdown("""
<style>
    /* Dark aesthetic adjustments */
    .stApp {
        background-color: #0E1117;
        color: #E0E6ED;
    }
    
    /* Header card styling */
    .main-header {
        background: linear-gradient(135deg, #1E2640 0%, #0F172A 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }
    
    .status-badge-ok {
        background-color: #059669;
        color: white;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: bold;
        font-size: 1.1rem;
        display: inline-block;
        box-shadow: 0 0 12px rgba(16, 185, 129, 0.4);
    }
    
    .status-badge-hand {
        background-color: #D97706;
        color: white;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: bold;
        font-size: 1.1rem;
        display: inline-block;
        box-shadow: 0 0 12px rgba(245, 158, 11, 0.4);
    }
    
    .status-badge-none {
        background-color: #475569;
        color: #CBD5E1;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: bold;
        font-size: 1.1rem;
        display: inline-block;
    }
    
    .status-badge-help {
        background-color: #DC2626;
        color: white;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: bold;
        font-size: 1.1rem;
        display: inline-block;
        box-shadow: 0 0 18px rgba(220, 38, 38, 0.6);
        animation: pulse-help 1s infinite;
    }
    
    @keyframes pulse-help {
        0%, 100% { box-shadow: 0 0 18px rgba(220, 38, 38, 0.6); }
        50% { box-shadow: 0 0 30px rgba(220, 38, 38, 0.9); }
    }
    
    /* Video container styling */
    .video-container {
        border-radius: 16px;
        overflow: hidden;
        border: 2px solid #334155;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.5);
    }
    
    /* Message log styling */
    .msg-log-container {
        max-height: 350px;
        overflow-y: auto;
        padding: 4px;
    }
    
    .msg-ok {
        background: linear-gradient(135deg, #064E3B, #065F46);
        border-left: 4px solid #10B981;
        border-radius: 8px;
        padding: 8px 12px;
        margin-bottom: 6px;
        color: #D1FAE5;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    .msg-help {
        background: linear-gradient(135deg, #7F1D1D, #991B1B);
        border-left: 4px solid #EF4444;
        border-radius: 8px;
        padding: 8px 12px;
        margin-bottom: 6px;
        color: #FEE2E2;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    .msg-hand {
        background: linear-gradient(135deg, #78350F, #92400E);
        border-left: 4px solid #F59E0B;
        border-radius: 8px;
        padding: 8px 12px;
        margin-bottom: 6px;
        color: #FEF3C7;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    .msg-time {
        font-size: 0.7rem;
        opacity: 0.7;
        margin-right: 6px;
    }
</style>
""", unsafe_allow_html=True)


# Initialize session state variables
if 'camera_running' not in st.session_state:
    st.session_state.camera_running = False
if 'last_status' not in st.session_state:
    st.session_state.last_status = "NO_HAND"
if 'captured_image' not in st.session_state:
    st.session_state.captured_image = None
if 'captured_status' not in st.session_state:
    st.session_state.captured_status = None
if 'message_log' not in st.session_state:
    st.session_state.message_log = []


# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.image("https://img.icons8.com/color/96/hand.png", width=64)
    st.title("Settings & Control")
    st.markdown("---")
    
    st.subheader("📹 Camera Inputs")
    camera_index = st.selectbox("Select Camera Device", options=[0, 1, 2], index=0)
    mirror_feed = st.checkbox("Mirror Video Feed", value=True)
    
    st.subheader("⚙️ Detection Parameters")
    conf_threshold = st.slider("Min Detection Confidence", min_value=0.3, max_value=1.0, value=0.7, step=0.05)
    
    st.markdown("---")
    st.subheader("💡 Supported Gestures")
    st.markdown("""
    - **👍 Thumbs Up**: Signals **`ALL OKAY`** (Green)
    - **✋ Open Palm**: Signals **`🚨 HELP`** (Red Alert)
    """)

    if not HAS_MEDIAPIPE:
        st.warning("⚠️ `mediapipe` library not detected. Running on OpenCV contour fallback mode.")
    else:
        st.success("⚡ MediaPipe Neural Tracking Engine Ready")


# Initialize Detector
@st.cache_resource
def get_detector(conf):
    return HandGestureDetector(min_detection_confidence=conf)

detector = get_detector(conf_threshold)
detector.update_confidence(conf_threshold)


# --- MAIN HEADER ---
st.markdown("""
<div class="main-header">
    <h1 style="margin:0; font-size:2.2rem; font-weight:700; color:#F8FAFC;">
        🖐️ Indian Sign Language & Hand Gesture Detector
    </h1>
    <p style="margin-top:6px; color:#94A3B8; font-size:1.05rem;">
        Real-time Live Camera feed powered by Streamlit, OpenCV, and Deep Learning Gesture Recognition.
    </p>
</div>
""", unsafe_allow_html=True)


# --- TOP METRICS BAR ---
col_metric1, col_metric2, col_metric3 = st.columns(3)

with col_metric1:
    st.markdown("### Gesture Status")
    status_placeholder = st.empty()

with col_metric2:
    st.markdown("### Frame Rate")
    fps_placeholder = st.empty()

with col_metric3:
    st.markdown("### Hands Count")
    hands_count_placeholder = st.empty()


# Helper to render status badge
def update_status_ui(status, fps=0, num_hands=0):
    if status == "THUMBS_UP":
        status_placeholder.markdown('<div class="status-badge-ok">👍 ALL OKAY</div>', unsafe_allow_html=True)
    elif status == "OPEN_PALM":
        status_placeholder.markdown('<div class="status-badge-help">🚨 HELP DETECTED</div>', unsafe_allow_html=True)
    elif status == "HAND_DETECTED":
        status_placeholder.markdown('<div class="status-badge-hand">✋ Hand Detected</div>', unsafe_allow_html=True)
    else:
        status_placeholder.markdown('<div class="status-badge-none">🔍 Scanning...</div>', unsafe_allow_html=True)
    
    fps_placeholder.metric("FPS", f"{fps:.1f}")
    hands_count_placeholder.metric("Active Hands", f"{num_hands}")

# Initial metric rendering
update_status_ui(st.session_state.last_status, 0, 0)

st.markdown("---")

# --- CAMERA STREAM DISPLAY SECTION ---
col_video, col_controls = st.columns([3, 1])

with col_controls:
    st.markdown("### Camera Controls")
    
    start_button = st.button("▶️ Start Live Camera", use_container_width=True, type="primary")
    stop_button = st.button("⏹️ Stop Camera", use_container_width=True)
    snapshot_button = st.button("📸 Capture Snapshot", use_container_width=True)

    if start_button:
        st.session_state.camera_running = True

    if stop_button:
        st.session_state.camera_running = False

    st.markdown("---")
    st.markdown("**Instructions:**")
    st.info("Click **Start Live Camera** to stream live feed.\n\n👍 **Thumbs Up** → ALL OKAY\n\n✋ **Open Palm** → 🚨 HELP DETECTED")

    st.markdown("---")
    st.markdown("### 💬 Live Detection Log")
    message_log_placeholder = st.empty()


with col_video:
    st.markdown("### Live Stream Window")
    image_placeholder = st.empty()


# Frame Capture & Streaming Loop
if st.session_state.camera_running:
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        st.error(f"❌ Could not open camera at index `{camera_index}`. Please check if camera is connected or selected correctly.")
        st.session_state.camera_running = False
    else:
        prev_time = time.time()
        
        while st.session_state.camera_running:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to grab camera frame.")
                break
            
            # Process frame through HandGestureDetector
            annotated_frame, gesture_status, details = detector.process_frame(frame, mirror=mirror_feed)
            
            # Calculate FPS
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time + 1e-6)
            prev_time = curr_time
            
            # Convert BGR to RGB for Streamlit rendering
            rgb_annotated = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            
            # Display image in Streamlit placeholder
            image_placeholder.image(rgb_annotated, channels="RGB", use_container_width=True)
            
            # Update metrics UI
            update_status_ui(gesture_status, fps, details.get("num_hands", 0))
            st.session_state.last_status = gesture_status
            
            # Append to message log when a gesture is detected
            if gesture_status in ("THUMBS_UP", "OPEN_PALM", "HAND_DETECTED"):
                import datetime
                timestamp = datetime.datetime.now().strftime("%H:%M:%S")
                if gesture_status == "THUMBS_UP":
                    msg_class = "msg-ok"
                    msg_text = "👍 ALL OKAY"
                elif gesture_status == "OPEN_PALM":
                    msg_class = "msg-help"
                    msg_text = "🚨 HELP DETECTED"
                else:
                    msg_class = "msg-hand"
                    msg_text = "✋ Hand Detected"
                
                # Only add if different from last message to avoid spam
                if (not st.session_state.message_log or 
                    st.session_state.message_log[-1]["status"] != gesture_status):
                    st.session_state.message_log.append({
                        "time": timestamp,
                        "status": gesture_status,
                        "class": msg_class,
                        "text": msg_text
                    })
                    # Keep last 50 messages
                    if len(st.session_state.message_log) > 50:
                        st.session_state.message_log = st.session_state.message_log[-50:]
            
            # Render message log
            if st.session_state.message_log:
                log_html = '<div class="msg-log-container">'
                for msg in reversed(st.session_state.message_log):
                    log_html += f'<div class="{msg["class"]}"><span class="msg-time">{msg["time"]}</span>{msg["text"]}</div>'
                log_html += '</div>'
                message_log_placeholder.markdown(log_html, unsafe_allow_html=True)
            
            # Save frame if snapshot requested
            if snapshot_button:
                st.session_state.captured_image = rgb_annotated
                st.session_state.captured_status = gesture_status
            
            # Brief sleep to allow Streamlit UI events to flush
            time.sleep(0.01)
            
        cap.release()
        image_placeholder.info("📷 Camera stopped.")
else:
    image_placeholder.info("Click '▶️ Start Live Camera' to activate the webcam feed.")


# --- SNAPSHOT DISPLAY SECTION ---
if st.session_state.captured_image is not None:
    st.markdown("---")
    st.markdown("### 📸 Captured Snapshot")
    snap_col1, snap_col2 = st.columns([2, 1])
    
    with snap_col1:
        st.image(st.session_state.captured_image, caption=f"Captured Frame | Status: {st.session_state.captured_status}", use_container_width=True)
    
    with snap_col2:
        st.markdown(f"**Detected Status:** `{st.session_state.captured_status}`")
        # Convert image to buffer for download
        pil_img = Image.fromarray(st.session_state.captured_image)
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        byte_im = buf.getvalue()
        
        st.download_button(
            label="💾 Download Snapshot",
            data=byte_im,
            file_name="hand_gesture_snapshot.png",
            mime="image/png",
            use_container_width=True
        )
