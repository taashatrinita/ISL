import cv2
import numpy as np

# MediaPipe solution import handling for compatibility across versions
HAS_MEDIAPIPE = False
mp_hands = None
mp_draw = None
mp_drawing_styles = None

try:
    import mediapipe as mp
    if hasattr(mp, "solutions"):
        mp_hands = mp.solutions.hands
        mp_draw = mp.solutions.drawing_utils
        mp_drawing_styles = mp.solutions.drawing_styles
        HAS_MEDIAPIPE = True
    else:
        try:
            import mediapipe.python.solutions.hands as mp_hands
            import mediapipe.python.solutions.drawing_utils as mp_draw
            import mediapipe.python.solutions.drawing_styles as mp_drawing_styles
            HAS_MEDIAPIPE = True
        except Exception:
            HAS_MEDIAPIPE = False
except Exception:
    HAS_MEDIAPIPE = False


class HandGestureDetector:
    """
    Real-time Hand Detector and Gesture Classifier using MediaPipe & OpenCV.
    Detects hands and identifies key gestures:
      - 'Thumbs Up' ("ALL OKAY 👍")
      - 'Open Palm' ("🚨 HELP")
    """

    def __init__(self, min_detection_confidence=0.7, min_tracking_confidence=0.5):
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        
        if HAS_MEDIAPIPE:
            self.mp_hands = mp_hands
            self.mp_draw = mp_draw
            self.mp_drawing_styles = mp_drawing_styles
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence
            )
        else:
            self.hands = None

    def update_confidence(self, min_detection_confidence):
        """Update detection confidence threshold dynamically."""
        self.min_detection_confidence = min_detection_confidence
        if HAS_MEDIAPIPE and self.hands:
            self.hands = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence
            )

    def _is_thumbs_up(self, landmarks, handedness="Right"):
        """
        Check if hand landmarks form a 'Thumbs Up' gesture.
        Landmark indices:
          0: Wrist
          1-4: Thumb (4 is tip, 3 is IP, 2 is MCP, 1 is CMC)
          5-8: Index finger (8 is tip, 6 is PIP)
          9-12: Middle finger (12 is tip, 10 is PIP)
          13-16: Ring finger (16 is tip, 14 is PIP)
          17-20: Pinky finger (20 is tip, 18 is PIP)
        """
        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        thumb_mcp = landmarks[2]
        wrist = landmarks[0]

        index_tip = landmarks[8]
        index_pip = landmarks[6]
        
        middle_tip = landmarks[12]
        middle_pip = landmarks[10]

        ring_tip = landmarks[16]
        ring_pip = landmarks[14]

        pinky_tip = landmarks[20]
        pinky_pip = landmarks[18]

        # 1. Thumb is pointing significantly upwards relative to wrist & MCP
        thumb_is_up = (thumb_tip.y < thumb_ip.y < thumb_mcp.y) and (thumb_tip.y < wrist.y - 0.1)

        # 2. Other 4 fingers are folded (tip is below PIP joint in y-coordinate)
        index_folded = index_tip.y > index_pip.y
        middle_folded = middle_tip.y > middle_pip.y
        ring_folded = ring_tip.y > ring_pip.y
        pinky_folded = pinky_tip.y > pinky_pip.y

        # Allow slight flexibility (at least 3 of 4 fingers strictly folded)
        other_fingers_folded = sum([index_folded, middle_folded, ring_folded, pinky_folded]) >= 3

        return thumb_is_up and other_fingers_folded

    def _is_open_palm(self, landmarks, handedness="Right"):
        """
        Check if hand landmarks form an 'Open Palm' gesture (all 5 fingers extended).
        This signals HELP / DISTRESS.
        """
        wrist = landmarks[0]

        # Finger tip and PIP/IP landmark indices
        # Thumb: tip=4, ip=3, mcp=2
        # Index: tip=8, pip=6
        # Middle: tip=12, pip=10
        # Ring: tip=16, pip=14
        # Pinky: tip=20, pip=18

        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        thumb_mcp = landmarks[2]

        index_tip = landmarks[8]
        index_pip = landmarks[6]

        middle_tip = landmarks[12]
        middle_pip = landmarks[10]

        ring_tip = landmarks[16]
        ring_pip = landmarks[14]

        pinky_tip = landmarks[20]
        pinky_pip = landmarks[18]

        # All 4 non-thumb fingers must be extended (tip above PIP in y)
        index_extended = index_tip.y < index_pip.y
        middle_extended = middle_tip.y < middle_pip.y
        ring_extended = ring_tip.y < ring_pip.y
        pinky_extended = pinky_tip.y < pinky_pip.y

        fingers_extended_count = sum([index_extended, middle_extended, ring_extended, pinky_extended])

        # Thumb extended: tip is further from palm center than IP joint
        # For right hand, thumb tip x < thumb ip x (pointing left in mirrored view)
        # For left hand, thumb tip x > thumb ip x
        if handedness == "Right":
            thumb_extended = thumb_tip.x < thumb_ip.x
        else:
            thumb_extended = thumb_tip.x > thumb_ip.x

        # All 5 fingers extended, and fingers spread upward (tips above wrist)
        all_tips_above_wrist = all(
            landmarks[tip_idx].y < wrist.y
            for tip_idx in [4, 8, 12, 16, 20]
        )

        return (fingers_extended_count >= 4) and thumb_extended and all_tips_above_wrist

    def process_frame(self, frame, mirror=True):
        """
        Processes a BGR image frame from OpenCV.
        Returns:
            annotated_frame (np.ndarray): Image frame with overlays
            gesture_status (str): "THUMBS_UP", "OPEN_PALM", "HAND_DETECTED", or "NO_HAND"
            details (dict): Metadata including detection details
        """
        if mirror:
            frame = cv2.flip(frame, 1)

        h, w, c = frame.shape
        annotated_frame = frame.copy()

        if HAS_MEDIAPIPE and self.hands:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)

            if results.multi_hand_landmarks:
                detected_gestures = []
                
                for hand_idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    handedness_label = "Hand"
                    if results.multi_handedness and hand_idx < len(results.multi_handedness):
                        handedness_label = results.multi_handedness[hand_idx].classification[0].label

                    # Draw skeletal connections
                    self.mp_draw.draw_landmarks(
                        annotated_frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        self.mp_drawing_styles.get_default_hand_connections_style()
                    )

                    # Compute bounding box
                    x_coords = [int(lm.x * w) for lm in hand_landmarks.landmark]
                    y_coords = [int(lm.y * h) for lm in hand_landmarks.landmark]
                    x_min, x_max = max(0, min(x_coords) - 15), min(w, max(x_coords) + 15)
                    y_min, y_max = max(0, min(y_coords) - 15), min(h, max(y_coords) + 15)

                    # Check gestures in priority order: Thumbs Up > Open Palm > Hand Detected
                    is_thumbs_up = self._is_thumbs_up(hand_landmarks.landmark, handedness_label)
                    is_open_palm = self._is_open_palm(hand_landmarks.landmark, handedness_label)
                    
                    if is_thumbs_up:
                        detected_gestures.append("THUMBS_UP")
                        box_color = (0, 255, 0)  # Green
                        label_text = f"ALL OKAY ({handedness_label})"
                    elif is_open_palm:
                        detected_gestures.append("OPEN_PALM")
                        box_color = (0, 0, 255)  # Red (BGR)
                        label_text = f"HELP! ({handedness_label})"
                    else:
                        detected_gestures.append("HAND_DETECTED")
                        box_color = (255, 200, 0)  # Cyan/Yellow
                        label_text = f"Hand Detected ({handedness_label})"

                    cv2.rectangle(annotated_frame, (x_min, y_min), (x_max, y_max), box_color, 2)
                    
                    (text_w, text_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(annotated_frame, (x_min, max(0, y_min - text_h - 10)), 
                                  (x_min + text_w + 10, y_min), box_color, -1)
                    cv2.putText(annotated_frame, label_text, (x_min + 5, y_min - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

                if "THUMBS_UP" in detected_gestures:
                    primary_status = "THUMBS_UP"
                elif "OPEN_PALM" in detected_gestures:
                    primary_status = "OPEN_PALM"
                else:
                    primary_status = "HAND_DETECTED"

                return annotated_frame, primary_status, {
                    "num_hands": len(results.multi_hand_landmarks),
                    "backend": "MediaPipe"
                }

        # OpenCV skin color contour fallback if MediaPipe is unavailable or detects nothing
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower_skin, upper_skin)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            large_contours = [c for c in contours if cv2.contourArea(c) > 4000]
            if large_contours:
                max_cnt = max(large_contours, key=cv2.contourArea)
                x, y, bw, bh = cv2.boundingRect(max_cnt)
                cv2.rectangle(annotated_frame, (x, y), (x + bw, y + bh), (255, 165, 0), 2)
                cv2.putText(annotated_frame, "Hand Contour Detected", (x, max(20, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 165, 0), 2)
                return annotated_frame, "HAND_DETECTED", {"num_hands": 1, "backend": "OpenCV Contour Fallback"}

        return annotated_frame, "NO_HAND", {"num_hands": 0, "backend": "MediaPipe" if HAS_MEDIAPIPE else "OpenCV"}
