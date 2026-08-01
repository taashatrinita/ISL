# Bi-Directional Indian Sign Language Communication System (MVP)

This repository contains a **college demo–oriented** Streamlit prototype that turns a live webcam stream into:

- **Hand landmarks** (MediaPipe) drawn on the video
- **Three rule-based gesture labels**: `HELLO`, `THANK YOU`, `HELP`
- **On-screen text** plus optional **speech** (pyttsx3)

There is **no model training** and **no TensorFlow CNN training loop**—gestures are recognized using lightweight geometry on normalized landmarks.

## Quick start (Windows)

Create a virtual environment (recommended), install dependencies, then run the app:

```powershell
cd "C:\Users\Vivek\OneDrive\Desktop\ISL_PROJECT"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Notes:

- Use **Python 3.10–3.11** if `mediapipe` wheels are unavailable for your Python version.
- Allow **camera permissions** when your browser prompts you.

## Project structure

```
ISL_PROJECT/
├── app.py
├── requirements.txt
├── assets/
│   └── logo.png
├── modules/
│   ├── __init__.py
│   ├── gesture_detection.py
│   └── speech_engine.py
└── README.md
```

## How each module works

### `app.py` (orchestration + UI)

- Configures Streamlit page layout and injects a small CSS theme for a polished dashboard.
- Manages **webcam lifecycle** (`cv2.VideoCapture`) using session state.
- Uses a Streamlit **`@st.fragment(run_every=...)`** panel to refresh frames on a timer without blocking the whole UI (so **Start/Stop** stays responsive).
- Displays metrics, a confidence progress bar, and an “interpretation panel”.

### `modules/gesture_detection.py` (vision + rules)

- Creates a MediaPipe `Hands` object and runs `hands.process(rgb_frame)`.
- Draws landmarks/connections on the BGR frame for visualization.
- Converts landmarks to NumPy arrays and computes simple features:

  - how many non-thumb fingers look “extended”
  - how spread the fingertips are (HELLO vs THANK YOU separation)
  - a thumb-up style cue (HELP)

- Picks the best label and computes a **judge-friendly confidence** from score separation.

### `modules/speech_engine.py` (speech)

- Wraps `pyttsx3` with a **de-duplication** guard so the same gesture does not re-speak every frame.
- Runs `runAndWait()` in a **background thread** so audio does not freeze the Streamlit UI.

## Gesture tips (for the demo)

Hold poses clearly for ~1 second, keep your hand in frame, and face your **palm toward the camera**:

- **HELLO**: fingers extended and **spread apart**
- **THANK YOU**: fingers extended but **closer together** (flat hand)
- **HELP**: **thumb up**, other fingers not fully spread

## Troubleshooting

- **Webcam not opening**: close Zoom/Teams/other apps using the camera; try replugging the camera.
- **No sound**: verify Windows audio output device; try toggling “Enable speech output” in the sidebar.
- **Mediapipe install errors**: switch to Python 3.10/3.11 and reinstall requirements.

## Academic honesty note

This MVP uses **heuristic gesture logic** for demonstration. For a full research system, you would document limitations, collect data ethically, and train/evaluate a proper ISL recognizer.
