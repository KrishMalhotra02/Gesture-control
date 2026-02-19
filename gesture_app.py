import cv2
import mediapipe as mp
import numpy as np
import threading
import time
import json
import os
import pyautogui
import platform
import subprocess
import math
import webbrowser
from flask import Flask, render_template, Response, request, jsonify
from sklearn.neighbors import KNeighborsClassifier
from collections import deque

# --- ADVANCED CONFIGURATION ---
class AppState:
    def __init__(self):
        self.camera_active = False
        self.control_active = False
        self.recording_mode = False
        self.recording_label = ""
        self.training_data = []
        self.gesture_map = {}
        self.model = None
        
        # Real-time Metrics
        self.current_prediction = "None"
        self.confidence_score = 0.0
        self.fps = 0
        self.stability_score = 0.0
        self.prediction_history = deque(maxlen=10)
        
        # Cooldowns and Mouse State
        self.last_action_time = 0
        self.last_click_time = 0
        self.lock = threading.Lock()
        self.screen_w, self.screen_h = pyautogui.size()
        self.prev_mouse_x, self.prev_mouse_y = self.screen_w / 2, self.screen_h / 2
        
        # OS Detection
        self.is_mac = platform.system() == 'Darwin'

    def save_data(self):
        data = {'training_data': self.training_data, 'gesture_map': self.gesture_map}
        with open('gesture_data.json', 'w') as f: json.dump(data, f)

    def load_data(self):
        if os.path.exists('gesture_data.json'):
            with open('gesture_data.json', 'r') as f:
                data = json.load(f)
                self.training_data = data.get('training_data', [])
                self.gesture_map = data.get('gesture_map', {})
                self.train_model()

    def train_model(self):
        if len(self.training_data) < 2:
            self.model = None
            return
        X = [item['landmarks'] for item in self.training_data]
        y = [item['label'] for item in self.training_data]
        self.model = KNeighborsClassifier(n_neighbors=3)
        self.model.fit(X, y)

state = AppState()
state.load_data()

app = Flask(__name__)
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# --- SYSTEM CONTROL HELPERS ---
def run_applescript(script):
    subprocess.call(['osascript', '-e', script])

def execute_action(action):
    print(f"Executing Action: {action}")
    
    # 1. MAC NATIVE SYSTEM ACTIONS
    if state.is_mac:
        if action == "vol_up": run_applescript("set volume output volume (output volume of (get volume settings) + 6)")
        elif action == "vol_down": run_applescript("set volume output volume (output volume of (get volume settings) - 6)")
        elif action == "mute": run_applescript("set volume output muted not (output muted of (get volume settings))")
        elif action == "bright_up": run_applescript('tell application "System Events" to key code 144')
        elif action == "bright_down": run_applescript('tell application "System Events" to key code 145')
        elif action == "mission_control": run_applescript('tell application "System Events" to key code 160')
        elif action == "launchpad": run_applescript('tell application "System Events" to key code 131')
        
        # Mac Native Navigation
        elif action == "switch_app": 
            run_applescript('tell application "System Events" to key code 48 using command down')
        elif action == "switch_tab":
            run_applescript('tell application "System Events" to key code 48 using control down')
        elif action == "close_tab":
            run_applescript('tell application "System Events" to keystroke "w" using command down')
        elif action == "scroll_up":
            run_applescript('tell application "System Events" to key code 116') # System Page Up
        elif action == "scroll_down":
            run_applescript('tell application "System Events" to key code 121') # System Page Down

    # 2. UNIVERSAL / NATIVE MEDIA ACTIONS
    if action == "play_pause": pyautogui.press('playpause')
    elif action == "next_track": pyautogui.press('nexttrack')
    elif action == "prev_track": pyautogui.press('prevtrack')
    
    # Native OS Browser Request
    elif action == "browser_tab": 
        webbrowser.open_new_tab('https://www.google.com')
        
    # Windows/Linux Fallbacks
    elif not state.is_mac:
        if action == "switch_app": pyautogui.hotkey('alt', 'tab')
        elif action == "switch_tab": pyautogui.hotkey('ctrl', 'tab')
        elif action == "close_tab": pyautogui.hotkey('ctrl', 'w')
        elif action == "scroll_up": pyautogui.press('pageup')
        elif action == "scroll_down": pyautogui.press('pagedown')

def normalize_landmarks(landmarks):
    coords = [[lm.x, lm.y] for lm in landmarks.landmark]
    base_x, base_y = coords[0][0], coords[0][1]
    relative_coords = []
    for x, y in coords:
        relative_coords.append(x - base_x)
        relative_coords.append(y - base_y)
    return relative_coords

def generate_frames():
    cap = cv2.VideoCapture(0)
    prev_frame_time = 0
    
    with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.5) as hands:
        while True:
            new_frame_time = time.time()
            success, frame = cap.read()
            if not success: break

            fps = 1 / (new_frame_time - prev_frame_time)
            prev_frame_time = new_frame_time
            state.fps = int(fps)

            frame = cv2.flip(frame, 1)
            h, w, c = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            gesture_name = "None"

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                    features = normalize_landmarks(hand_landmarks)

                    with state.lock:
                        if state.recording_mode:
                            state.training_data.append({'landmarks': features, 'label': state.recording_label})
                            cv2.circle(frame, (30, 30), 20, (0, 0, 255), -1)
                        
                        elif state.model:
                            try:
                                pred_probs = state.model.predict_proba([features])[0]
                                max_prob = np.max(pred_probs)
                                gesture_name = state.model.classes_[np.argmax(pred_probs)]
                                
                                state.current_prediction = gesture_name
                                state.confidence_score = float(max_prob * 100)
                                state.prediction_history.append(gesture_name)
                                state.stability_score = (state.prediction_history.count(gesture_name) / 10) * 100

                                # Execute Map
                                if state.control_active and gesture_name in state.gesture_map:
                                    action = state.gesture_map[gesture_name]
                                    
                                    # --- CONTINUOUS ACTION: MOUSE CONTROL (PINCH TO CLICK) ---
                                    if action == "mouse_control":
                                        # 1. Cursor Tracking (Index Finger Tip)
                                        idx_x = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].x
                                        idx_y = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].y
                                        
                                        # Map to screen with 15% inner margin
                                        margin_x, margin_y = 0.15, 0.20
                                        screen_x = np.interp(idx_x, [margin_x, 1 - margin_x], [0, state.screen_w])
                                        screen_y = np.interp(idx_y, [margin_y, 1 - margin_y], [0, state.screen_h])

                                        # Smooth cursor movement
                                        smooth_factor = 0.3
                                        curr_x = state.prev_mouse_x + (screen_x - state.prev_mouse_x) * smooth_factor
                                        curr_y = state.prev_mouse_y + (screen_y - state.prev_mouse_y) * smooth_factor
                                        state.prev_mouse_x, state.prev_mouse_y = curr_x, curr_y
                                        
                                        pyautogui.moveTo(curr_x, curr_y)

                                        # 2. Pinch Click (Thumb and Index Finger)
                                        thumb_x = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP].x
                                        thumb_y = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP].y

                                        # Calculate distance between Thumb and Index
                                        dist = math.hypot(thumb_x - idx_x, thumb_y - idx_y)
                                        
                                        # Visual Feedback for tracking (Draw line between thumb and index)
                                        cx, cy = int((idx_x + thumb_x) * w / 2), int((idx_y + thumb_y) * h / 2)
                                        
                                        if dist < 0.05: # Pinch detected
                                            cv2.line(frame, (int(thumb_x * w), int(thumb_y * h)), (int(idx_x * w), int(idx_y * h)), (0, 255, 0), 3)
                                            cv2.circle(frame, (cx, cy), 15, (0, 255, 0), cv2.FILLED)
                                            cv2.putText(frame, "CLICK!", (cx + 20, cy), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                                            
                                            if time.time() - state.last_click_time > 0.5: # Prevent double clicking instantly
                                                pyautogui.click()
                                                state.last_click_time = time.time()
                                        else: # Hovering / Tracking
                                            cv2.line(frame, (int(thumb_x * w), int(thumb_y * h)), (int(idx_x * w), int(idx_y * h)), (255, 0, 255), 2)
                                            cv2.circle(frame, (int(idx_x * w), int(idx_y * h)), 10, (255, 0, 255), cv2.FILLED)

                                    # --- DISCRETE ACTIONS ---
                                    elif state.confidence_score > 80 and state.stability_score > 60:
                                        if time.time() - state.last_action_time > 0.6:
                                            execute_action(action)
                                            state.last_action_time = time.time()
                                            cv2.rectangle(frame, (0, 0), (w, h), (0, 255, 0), 10)

                            except Exception as e:
                                print(f"Predict Error: {e}")
            else:
                state.confidence_score = 0.0
                state.stability_score = 0.0

            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# --- ROUTES ---
@app.route('/')
def index(): return render_template('dashboard.html')

@app.route('/video_feed')
def video_feed(): return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/status')
def get_status():
    with state.lock:
        return jsonify({
            'control_active': state.control_active,
            'current_gesture': state.current_prediction,
            'confidence': state.confidence_score,
            'fps': state.fps,
            'stability': state.stability_score,
            'gesture_count': len(state.gesture_map),
            'sample_count': len(state.training_data)
        })

@app.route('/api/toggle_control', methods=['POST'])
def toggle_control():
    with state.lock: state.control_active = not state.control_active
    return jsonify({'status': state.control_active})

@app.route('/api/gestures', methods=['GET'])
def get_gestures():
    with state.lock: return jsonify(state.gesture_map)

@app.route('/api/add_gesture', methods=['POST'])
def add_gesture():
    data = request.json
    with state.lock:
        state.gesture_map[data['name']] = data['action']
        state.recording_label = data['name']
        state.recording_mode = True
    threading.Thread(target=stop_recording_after_delay).start()
    return jsonify({'status': 'recording_started'})

def stop_recording_after_delay():
    time.sleep(3)
    with state.lock:
        state.recording_mode = False
        state.train_model()
        state.save_data()

@app.route('/api/delete_gesture', methods=['POST'])
def delete_gesture():
    name = request.json['name']
    with state.lock:
        if name in state.gesture_map: del state.gesture_map[name]
        state.training_data = [d for d in state.training_data if d['label'] != name]
        state.train_model()
        state.save_data()
    return jsonify({'status': 'deleted'})

if __name__ == '__main__':
    pyautogui.FAILSAFE = False
    pyautogui.PAUSE = 0
    app.run(host='0.0.0.0', port=5001, debug=False, threaded=True)