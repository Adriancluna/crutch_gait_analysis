#!/usr/bin/env python3
"""
CrutchGuard - Flask Web Application

Integrates the frontend with Python pose analysis backend.
Provides video streaming and real-time feedback via WebSockets.
"""

import cv2
import json
import time
import base64
import threading
import numpy as np
from flask import Flask, render_template, Response, jsonify, request, send_from_directory
from flask_socketio import SocketIO, emit

# Import our analysis modules
import mediapipe as mp
from backend.config import CrutchDeviceProfile
from backend.core.geometry import (
    compute_distance, compute_angle, compute_angle_from_vertical,
    compute_angle_3d, compute_angle_from_vertical_3d,
    check_visibility, extract_point_3d
)
from backend.core.gait_detector import GaitPhaseDetector
from backend.core.temporal_tracker import TemporalTracker
from backend.core.evaluators import (
    evaluate_elbow, evaluate_knee, evaluate_trunk_lean,
    evaluate_shoulder_asym, evaluate_step_length, evaluate_base_width,
    calculate_step_ratio, calculate_base_ratio
)
from backend.core.one_euro_filter import create_balanced_filter
from backend.recommender.live_optimizer import LiveFitOptimizer

# Try to import recommender
try:
    from backend.recommender.knn_recommender import KNNRecommender
    RECOMMENDER_AVAILABLE = True
except ImportError:
    RECOMMENDER_AVAILABLE = False
    print("Warning: KNN Recommender not available")

# Flask setup
app = Flask(__name__, static_folder='frontend', static_url_path='')
app.config['SECRET_KEY'] = 'crutchguard-secret-key'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# MediaPipe setup
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# Global state
class AppState:
    def __init__(self):
        self.reset()

    def reset(self):
        # User data
        self.user_height_cm = None
        self.user_weight_kg = None
        self.expected_leg_length_cm = None

        # Crutch config
        self.grip_min = None
        self.grip_max = None
        self.grip_positions = None
        self.overall_min = None
        self.overall_max = None
        self.overall_positions = None
        self.device_profile = None

        # Current settings
        self.current_grip_idx = 0
        self.current_overall_idx = 0

        # Recommendation
        self.recommendation = None

        # Calibration
        self.calibration_complete = False
        self.pixels_per_cm = None
        self.calibration_frames = []

        # Analysis state
        self.current_step = 1
        self.is_streaming = False
        self.trial_number = 1
        self.trial_scores = []

        # Trackers
        self.tracker = None
        self.phase_detector = None
        self.landmark_filter = None

        # Hip width calibration
        self.calibrated_hip_width_cm = None
        self.hip_width_samples = []

        # Session measurements for feedback
        self.session_frames = []
        self.optimizer = LiveFitOptimizer()

        # Issue tracking for playback
        self.issue_snapshots = []  # List of {timestamp, frame_base64, issues, measurements}
        self.session_start_time = None
        self.current_issues = {}  # Track persistent issues: {issue_type: {start_time, count, last_seen}}
        self.issue_persistence_threshold = 15  # Frames an issue must persist to be flagged

        # Auto-transition tracking for step 4
        self.analysis_frame_count = 0
        self.valid_measurement_count = 0
        self.weight_bearing_count = 0
        self.measurement_history = []  # Recent measurements for variance calculation
        self.analysis_ready = False
        self.min_frames_required = 180  # ~6 seconds at 30fps
        self.min_valid_measurements = 90  # Need at least half with valid data
        self.min_weight_bearing = 30  # Need some weight-bearing frames

state = AppState()

# Camera
camera = None
camera_lock = threading.Lock()
stream_thread = None

# Landmark indices
NOSE = mp_pose.PoseLandmark.NOSE.value
LEFT_WRIST = mp_pose.PoseLandmark.LEFT_WRIST.value
RIGHT_WRIST = mp_pose.PoseLandmark.RIGHT_WRIST.value
LEFT_ANKLE = mp_pose.PoseLandmark.LEFT_ANKLE.value
RIGHT_ANKLE = mp_pose.PoseLandmark.RIGHT_ANKLE.value
LEFT_HIP = mp_pose.PoseLandmark.LEFT_HIP.value
RIGHT_HIP = mp_pose.PoseLandmark.RIGHT_HIP.value
LEFT_SHOULDER = mp_pose.PoseLandmark.LEFT_SHOULDER.value
RIGHT_SHOULDER = mp_pose.PoseLandmark.RIGHT_SHOULDER.value
LEFT_ELBOW = mp_pose.PoseLandmark.LEFT_ELBOW.value
RIGHT_ELBOW = mp_pose.PoseLandmark.RIGHT_ELBOW.value
LEFT_KNEE = mp_pose.PoseLandmark.LEFT_KNEE.value
RIGHT_KNEE = mp_pose.PoseLandmark.RIGHT_KNEE.value
LEFT_FOOT_INDEX = mp_pose.PoseLandmark.LEFT_FOOT_INDEX.value
RIGHT_FOOT_INDEX = mp_pose.PoseLandmark.RIGHT_FOOT_INDEX.value

VISIBILITY_THRESHOLD = 0.7


# ========================================
# Routes
# ========================================

@app.route('/')
def index():
    return send_from_directory('frontend', 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('frontend', path)

@app.route('/api/config', methods=['POST'])
def save_config():
    """Save user measurements and crutch config"""
    data = request.json

    state.user_height_cm = data.get('height_cm')
    state.user_weight_kg = data.get('weight_kg')
    state.expected_leg_length_cm = state.user_height_cm * 0.53

    state.grip_min = data.get('grip_min_cm')
    state.grip_max = data.get('grip_max_cm')
    state.grip_positions = data.get('grip_positions')
    state.overall_min = data.get('overall_min_cm')
    state.overall_max = data.get('overall_max_cm')
    state.overall_positions = data.get('overall_positions')

    # Create device profile
    state.device_profile = CrutchDeviceProfile(
        name="User's Crutch",
        grip_range=(state.grip_min, state.grip_max),
        grip_positions=state.grip_positions,
        overall_range=(state.overall_min, state.overall_max),
        overall_positions=state.overall_positions,
        model_id="user_custom"
    )

    # Initialize trackers
    state.tracker = TemporalTracker(window_size=30)
    state.phase_detector = GaitPhaseDetector(history_size=15)
    state.landmark_filter = create_balanced_filter(rate=30.0)

    return jsonify({'status': 'ok'})

@app.route('/api/recommend', methods=['GET'])
def get_recommendation():
    """Get AI recommendation for crutch settings"""
    if state.user_height_cm is None or state.device_profile is None:
        return jsonify({'error': 'Config not set'}), 400

    # Try to use trained model
    if RECOMMENDER_AVAILABLE:
        try:
            recommender = KNNRecommender()
            recommender.load('backend/models/knn_recommender.pkl')
            rec = recommender.predict(
                state.user_height_cm,
                state.user_weight_kg,
                device_profile=state.device_profile
            )
            state.recommendation = rec
            state.current_grip_idx = rec['grip_setting_idx']
            state.current_overall_idx = rec['overall_setting_idx']

            return jsonify({
                'grip_position': rec['grip_setting_number'],
                'grip_cm': rec['grip_height_cm'],
                'grip_confidence': rec['grip_confidence'],
                'overall_position': rec['overall_setting_number'],
                'overall_cm': rec['overall_length_cm'],
                'overall_confidence': rec['overall_confidence'],
                'method': rec.get('method', 'knn')
            })
        except Exception as e:
            print(f"Recommender error: {e}")

    # Fallback to clinical formula
    ideal_grip = state.user_height_cm * 0.485
    ideal_overall = state.user_height_cm * 0.77

    grip_info = state.device_profile.cm_to_setting(ideal_grip, 'grip')
    overall_info = state.device_profile.cm_to_setting(ideal_overall, 'overall')

    state.current_grip_idx = grip_info['setting_idx']
    state.current_overall_idx = overall_info['setting_idx']

    return jsonify({
        'grip_position': grip_info['setting_number'],
        'grip_cm': grip_info['actual_cm'],
        'grip_confidence': 0.85,
        'overall_position': overall_info['setting_number'],
        'overall_cm': overall_info['actual_cm'],
        'overall_confidence': 0.85,
        'method': 'clinical_formula'
    })

@app.route('/api/adjust', methods=['POST'])
def adjust_settings():
    """Adjust crutch settings"""
    data = request.json
    setting = data.get('setting')  # 'grip' or 'overall'
    delta = data.get('delta', 0)   # +1 or -1

    if setting == 'grip':
        new_idx = state.current_grip_idx + delta
        if 0 <= new_idx < state.grip_positions:
            state.current_grip_idx = new_idx
    elif setting == 'overall':
        new_idx = state.current_overall_idx + delta
        if 0 <= new_idx < state.overall_positions:
            state.current_overall_idx = new_idx

    # Get current values in cm
    grip_cm = state.device_profile.setting_to_cm(state.current_grip_idx, 'grip')
    overall_cm = state.device_profile.setting_to_cm(state.current_overall_idx, 'overall')

    return jsonify({
        'grip_position': state.current_grip_idx + 1,
        'grip_cm': grip_cm,
        'overall_position': state.current_overall_idx + 1,
        'overall_cm': overall_cm
    })

@app.route('/api/start_calibration', methods=['POST'])
def start_calibration():
    """Start calibration process"""
    state.calibration_complete = False
    state.calibration_frames = []
    state.pixels_per_cm = None
    state.current_step = 3
    return jsonify({'status': 'ok'})

@app.route('/api/start_analysis', methods=['POST'])
def start_analysis():
    """Start gait analysis"""
    state.current_step = 4

    # Reset issue tracking for this analysis session
    state.issue_snapshots = []
    state.session_start_time = None
    state.current_issues = {}

    # Reset analysis tracking
    state.analysis_frame_count = 0
    state.valid_measurement_count = 0
    state.weight_bearing_count = 0
    state.measurement_history = []
    state.analysis_ready = False

    # Reset session frames for this trial
    state.session_frames = []

    return jsonify({'status': 'ok'})

@app.route('/api/new_trial', methods=['POST'])
def new_trial():
    """Start a new trial with potentially new settings"""
    data = request.json or {}

    # Update settings if provided
    if 'grip_position' in data:
        state.current_grip_idx = data['grip_position'] - 1
    if 'overall_position' in data:
        state.current_overall_idx = data['overall_position'] - 1

    state.trial_number += 1
    # Reset trackers and session frames
    state.tracker = TemporalTracker(window_size=30)
    state.session_frames = []

    # Reset issue tracking for playback
    state.issue_snapshots = []
    state.session_start_time = None
    state.current_issues = {}

    # Reset analysis tracking for auto-transition
    state.analysis_frame_count = 0
    state.valid_measurement_count = 0
    state.weight_bearing_count = 0
    state.measurement_history = []
    state.analysis_ready = False

    # Reset calibration state - this is critical for re-calibration
    state.calibration_complete = False
    state.calibration_frames = []
    state.current_step = 3  # Set to calibration step so stream_video does calibration

    return jsonify({
        'trial_number': state.trial_number,
        'grip_position': state.current_grip_idx + 1,
        'overall_position': state.current_overall_idx + 1
    })

@app.route('/api/session_summary', methods=['GET'])
def get_session_summary():
    """Get summary of current session for feedback display including body map data"""
    if not state.session_frames:
        return jsonify({
            'avg_elbow': None,
            'avg_trunk': None,
            'fit_score': None,
            'n_frames': 0,
            'body_map': get_default_body_map(),
            'issues': []
        })

    # Analyze session frames
    biomech = state.optimizer.analyze_weight_bearing_frames(state.session_frames)

    if biomech is None:
        return jsonify({
            'avg_elbow': None,
            'avg_trunk': None,
            'fit_score': None,
            'n_frames': len(state.session_frames),
            'body_map': get_default_body_map(),
            'issues': []
        })

    fit_score = state.optimizer.compute_fit_score(biomech)

    # Generate body map status and issues list
    body_map, issues = analyze_body_parts(biomech)

    return jsonify({
        'avg_elbow': round(biomech['avg_elbow'], 1),
        'avg_elbow_r': round(biomech['avg_elbow_r'], 1),
        'avg_elbow_l': round(biomech['avg_elbow_l'], 1),
        'avg_trunk': round(biomech['avg_trunk'], 1),
        'elbow_asymmetry': round(biomech['elbow_asymmetry'], 1),
        'fit_score': round(fit_score, 1),
        'n_frames': biomech['n_frames'],
        'body_map': body_map,
        'issues': issues
    })


def get_default_body_map():
    """Return default body map with all parts in 'unknown' state"""
    return {
        'left_shoulder': 'unknown',
        'right_shoulder': 'unknown',
        'shoulders': 'unknown',
        'left_elbow': 'unknown',
        'right_elbow': 'unknown',
        'trunk': 'unknown',
        'left_hip': 'unknown',
        'right_hip': 'unknown',
        'hips': 'unknown',
        'left_knee': 'unknown',
        'right_knee': 'unknown'
    }


def analyze_body_parts(biomech):
    """Analyze biomechanics data and return body map status and issues list"""
    body_map = {
        'left_shoulder': 'good',
        'right_shoulder': 'good',
        'shoulders': 'good',
        'left_elbow': 'good',
        'right_elbow': 'good',
        'trunk': 'good',
        'left_hip': 'good',
        'right_hip': 'good',
        'hips': 'good',
        'left_knee': 'good',
        'right_knee': 'good'
    }
    issues = []

    # Optimal elbow angle is 150-160 degrees (15-30 degree bend)
    # Warning: 140-150 or 160-170
    # Critical: <140 or >170
    avg_elbow_r = biomech.get('avg_elbow_r')
    avg_elbow_l = biomech.get('avg_elbow_l')
    avg_trunk = biomech.get('avg_trunk')
    elbow_asymmetry = biomech.get('elbow_asymmetry', 0)

    # Right elbow analysis
    if avg_elbow_r is not None:
        if avg_elbow_r < 140:
            body_map['right_elbow'] = 'critical'
            issues.append({
                'severity': 'critical',
                'title': 'Right elbow too bent',
                'description': f'Average angle: {avg_elbow_r:.0f}°. Consider raising your grip height for better arm extension.',
                'body_part': 'right_elbow'
            })
        elif avg_elbow_r > 170:
            body_map['right_elbow'] = 'critical'
            issues.append({
                'severity': 'critical',
                'title': 'Right elbow too straight',
                'description': f'Average angle: {avg_elbow_r:.0f}°. Consider lowering your grip height for proper shock absorption.',
                'body_part': 'right_elbow'
            })
        elif avg_elbow_r < 150 or avg_elbow_r > 160:
            body_map['right_elbow'] = 'warning'
            if avg_elbow_r < 150:
                issues.append({
                    'severity': 'warning',
                    'title': 'Right elbow slightly bent',
                    'description': f'Average angle: {avg_elbow_r:.0f}°. A small grip adjustment may help.',
                    'body_part': 'right_elbow'
                })
            else:
                issues.append({
                    'severity': 'warning',
                    'title': 'Right elbow slightly extended',
                    'description': f'Average angle: {avg_elbow_r:.0f}°. Minor adjustment recommended.',
                    'body_part': 'right_elbow'
                })

    # Left elbow analysis
    if avg_elbow_l is not None:
        if avg_elbow_l < 140:
            body_map['left_elbow'] = 'critical'
            issues.append({
                'severity': 'critical',
                'title': 'Left elbow too bent',
                'description': f'Average angle: {avg_elbow_l:.0f}°. Consider raising your grip height for better arm extension.',
                'body_part': 'left_elbow'
            })
        elif avg_elbow_l > 170:
            body_map['left_elbow'] = 'critical'
            issues.append({
                'severity': 'critical',
                'title': 'Left elbow too straight',
                'description': f'Average angle: {avg_elbow_l:.0f}°. Consider lowering your grip height for proper shock absorption.',
                'body_part': 'left_elbow'
            })
        elif avg_elbow_l < 150 or avg_elbow_l > 160:
            body_map['left_elbow'] = 'warning'
            if avg_elbow_l < 150:
                issues.append({
                    'severity': 'warning',
                    'title': 'Left elbow slightly bent',
                    'description': f'Average angle: {avg_elbow_l:.0f}°. A small grip adjustment may help.',
                    'body_part': 'left_elbow'
                })
            else:
                issues.append({
                    'severity': 'warning',
                    'title': 'Left elbow slightly extended',
                    'description': f'Average angle: {avg_elbow_l:.0f}°. Minor adjustment recommended.',
                    'body_part': 'left_elbow'
                })

    # Shoulder asymmetry (from elbow asymmetry)
    if elbow_asymmetry > 10:
        body_map['shoulders'] = 'critical'
        body_map['left_shoulder'] = 'warning'
        body_map['right_shoulder'] = 'warning'
        issues.append({
            'severity': 'critical',
            'title': 'Significant arm asymmetry',
            'description': f'Your arms show {elbow_asymmetry:.0f}° difference. Try to distribute weight more evenly.',
            'body_part': 'shoulders'
        })
    elif elbow_asymmetry > 5:
        body_map['shoulders'] = 'warning'
        issues.append({
            'severity': 'warning',
            'title': 'Mild arm asymmetry',
            'description': f'Your arms show {elbow_asymmetry:.0f}° difference between sides.',
            'body_part': 'shoulders'
        })

    # Trunk lean analysis
    if avg_trunk is not None:
        if abs(avg_trunk) > 15:
            body_map['trunk'] = 'critical'
            body_map['hips'] = 'warning'
            direction = 'forward' if avg_trunk > 0 else 'backward'
            issues.append({
                'severity': 'critical',
                'title': f'Excessive {direction} lean',
                'description': f'Average trunk lean: {abs(avg_trunk):.0f}°. This may indicate crutches are too short. Try increasing overall length.',
                'body_part': 'trunk'
            })
        elif abs(avg_trunk) > 8:
            body_map['trunk'] = 'warning'
            direction = 'forward' if avg_trunk > 0 else 'backward'
            issues.append({
                'severity': 'warning',
                'title': f'Slight {direction} lean',
                'description': f'Average trunk lean: {abs(avg_trunk):.0f}°. Minor posture adjustment may help.',
                'body_part': 'trunk'
            })

    return body_map, issues

@app.route('/api/submit_feedback', methods=['POST'])
def submit_feedback():
    """Process user feedback and suggest new settings"""
    data = request.json

    rating = data.get('rating', 3)
    issues = data.get('issues', [])

    # Current settings
    current_grip_idx = state.current_grip_idx
    current_overall_idx = state.current_overall_idx
    current_grip_cm = state.device_profile.setting_to_cm(current_grip_idx, 'grip')
    current_overall_cm = state.device_profile.setting_to_cm(current_overall_idx, 'overall')

    current_config = {
        'grip_height_cm': current_grip_cm,
        'grip_setting_idx': current_grip_idx,
        'overall_length_cm': current_overall_cm,
        'overall_setting_idx': current_overall_idx
    }

    # Analyze session data if available
    biomech = None
    suggestions = []

    if state.session_frames:
        biomech = state.optimizer.analyze_weight_bearing_frames(state.session_frames)
        if biomech:
            suggestions = state.optimizer.recommend_adjustment(
                biomech, current_config, state.device_profile
            )

    # If no data-driven suggestions, use user feedback
    if not suggestions or (len(suggestions) == 1 and suggestions[0]['type'] == 'success'):
        # Check user-reported issues
        if 'none' in issues or rating >= 4:
            # User says it's good
            return jsonify({
                'optimal': True,
                'message': 'Your settings are optimal! Great job.',
                'new_grip_position': current_grip_idx + 1,
                'new_grip_cm': current_grip_cm,
                'new_overall_position': current_overall_idx + 1,
                'new_overall_cm': current_overall_cm
            })

        # User reported issues - use rule-based adjustment
        new_grip_idx = current_grip_idx
        new_overall_idx = current_overall_idx
        reason = "Based on your feedback: "

        if 'elbow_bent' in issues:
            # Elbows too bent -> raise grip
            new_grip_idx = min(new_grip_idx + 1, state.grip_positions - 1)
            reason += "Raising grip height. "

        if 'elbow_straight' in issues:
            # Elbows too straight -> lower grip
            new_grip_idx = max(new_grip_idx - 1, 0)
            reason += "Lowering grip height. "

        if 'trunk_lean' in issues:
            # Forward lean -> raise overall
            new_overall_idx = min(new_overall_idx + 1, state.overall_positions - 1)
            reason += "Increasing overall length. "

        if 'grip_high' in issues:
            new_grip_idx = max(new_grip_idx - 1, 0)
            reason += "Lowering grip. "

        if 'grip_low' in issues:
            new_grip_idx = min(new_grip_idx + 1, state.grip_positions - 1)
            reason += "Raising grip. "

        # Check if any change was made
        if new_grip_idx == current_grip_idx and new_overall_idx == current_overall_idx:
            return jsonify({
                'optimal': True,
                'message': 'No clear adjustment needed. Try the current settings again.',
                'new_grip_position': current_grip_idx + 1,
                'new_grip_cm': current_grip_cm,
                'new_overall_position': current_overall_idx + 1,
                'new_overall_cm': current_overall_cm
            })

        new_grip_cm = state.device_profile.setting_to_cm(new_grip_idx, 'grip')
        new_overall_cm = state.device_profile.setting_to_cm(new_overall_idx, 'overall')

        return jsonify({
            'optimal': False,
            'reason': reason.strip(),
            'new_grip_position': new_grip_idx + 1,
            'new_grip_cm': new_grip_cm,
            'new_overall_position': new_overall_idx + 1,
            'new_overall_cm': new_overall_cm
        })

    # Use data-driven suggestions
    first_suggestion = suggestions[0]

    if first_suggestion['type'] == 'success':
        return jsonify({
            'optimal': True,
            'message': first_suggestion['reason'],
            'new_grip_position': current_grip_idx + 1,
            'new_grip_cm': current_grip_cm,
            'new_overall_position': current_overall_idx + 1,
            'new_overall_cm': current_overall_cm
        })

    if first_suggestion['type'] == 'warning':
        return jsonify({
            'optimal': False,
            'reason': first_suggestion['reason'],
            'new_grip_position': current_grip_idx + 1,
            'new_grip_cm': current_grip_cm,
            'new_overall_position': current_overall_idx + 1,
            'new_overall_cm': current_overall_cm
        })

    # Apply suggested adjustment
    new_grip_idx = current_grip_idx
    new_overall_idx = current_overall_idx

    for suggestion in suggestions:
        if suggestion['type'] == 'grip_height':
            if suggestion['adjustment'] == 'increase':
                new_grip_idx = min(new_grip_idx + 1, state.grip_positions - 1)
            elif suggestion['adjustment'] == 'decrease':
                new_grip_idx = max(new_grip_idx - 1, 0)

        elif suggestion['type'] == 'overall_height':
            if suggestion['adjustment'] == 'increase':
                new_overall_idx = min(new_overall_idx + 1, state.overall_positions - 1)
            elif suggestion['adjustment'] == 'decrease':
                new_overall_idx = max(new_overall_idx - 1, 0)

    new_grip_cm = state.device_profile.setting_to_cm(new_grip_idx, 'grip')
    new_overall_cm = state.device_profile.setting_to_cm(new_overall_idx, 'overall')

    return jsonify({
        'optimal': False,
        'reason': first_suggestion['reason'],
        'new_grip_position': new_grip_idx + 1,
        'new_grip_cm': new_grip_cm,
        'new_overall_position': new_overall_idx + 1,
        'new_overall_cm': new_overall_cm
    })

@app.route('/api/issue_timeline', methods=['GET'])
def get_issue_timeline():
    """Get timeline of detected issues with snapshots for playback"""
    if not state.issue_snapshots:
        return jsonify({
            'issues': [],
            'total_duration': 0,
            'has_issues': False
        })

    # Calculate total session duration
    total_duration = 0
    if state.session_start_time:
        total_duration = time.time() - state.session_start_time

    # Filter out issues from the last 5 seconds (often caused by user stopping)
    cutoff_time = total_duration - 5.0

    # Format issues for frontend, excluding last 5 seconds
    issues = []
    for snapshot in state.issue_snapshots:
        # Skip issues that occurred in the last 5 seconds
        if snapshot['timestamp'] > cutoff_time:
            continue

        issues.append({
            'id': len(issues),
            'timestamp': round(snapshot['timestamp'], 1),
            'duration': round(snapshot.get('duration', 0), 1),
            'type': snapshot['issue']['type'],
            'message': snapshot['issue']['message'],
            'location': snapshot['issue']['location'],
            'severity': snapshot['issue']['severity'],
            'frame': snapshot['frame'],
            'measurements': snapshot['measurements']
        })

    return jsonify({
        'issues': issues,
        'total_duration': round(total_duration, 1),
        'has_issues': len(issues) > 0
    })


# ========================================
# WebSocket Events
# ========================================

@socketio.on('connect')
def handle_connect():
    print('Client connected')

@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected')
    state.is_streaming = False

@socketio.on('start_stream')
def handle_start_stream():
    """Start video streaming"""
    global camera, stream_thread

    with camera_lock:
        if camera is None or not camera.isOpened():
            camera = cv2.VideoCapture(0)
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            camera.set(cv2.CAP_PROP_FPS, 30)

    if not camera.isOpened():
        emit('camera_error', {'message': 'Could not open camera. Check camera permissions.'})
        return

    state.is_streaming = True

    # Only spawn a new thread if one isn't already running
    if stream_thread is None or not stream_thread.is_alive():
        stream_thread = threading.Thread(target=stream_video, daemon=True)
        stream_thread.start()

    emit('stream_started')

@socketio.on('stop_stream')
def handle_stop_stream():
    """Stop video streaming"""
    state.is_streaming = False
    emit('stream_stopped')


def stream_video():
    """Video streaming thread"""
    global camera

    with mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        model_complexity=1
    ) as pose:

        while state.is_streaming:
            with camera_lock:
                if camera is None or not camera.isOpened():
                    break
                ret, frame = camera.read()

            if not ret:
                time.sleep(0.01)
                continue

            # Flip for mirror effect
            frame = cv2.flip(frame, 1)

            # Process frame
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = pose.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            image_height, image_width = image.shape[:2]

            # Process based on current step
            if state.current_step == 3:
                # Calibration step
                image, data = process_calibration(image, results, image_width, image_height)
                socketio.emit('calibration_update', data)

            elif state.current_step == 4:
                # Analysis step
                image, data = process_analysis(image, results, image_width, image_height)
                socketio.emit('analysis_update', data)

            # Draw pose landmarks
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(80, 200, 180), thickness=2, circle_radius=3),
                    mp_drawing.DrawingSpec(color=(80, 130, 80), thickness=2)
                )

            # Encode and send frame
            _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            frame_data = base64.b64encode(buffer).decode('utf-8')
            socketio.emit('video_frame', {'image': frame_data})

            time.sleep(0.033)  # ~30fps


def process_calibration(image, results, width, height):
    """Process frame during calibration"""
    data = {
        'phase': 'positioning',
        'visibility': {'head': False, 'arms': False, 'legs': False, 'distance': False},
        'progress': 0,
        'message': 'Position yourself 5-7 feet from camera'
    }

    if not results.pose_landmarks:
        return image, data

    landmarks = results.pose_landmarks.landmark

    # Visibility checks
    head_visible = landmarks[NOSE].visibility > 0.5
    arms_visible = (landmarks[LEFT_WRIST].visibility > 0.5 and
                   landmarks[RIGHT_WRIST].visibility > 0.5)
    legs_visible = (landmarks[LEFT_ANKLE].visibility > 0.5 and
                   landmarks[RIGHT_ANKLE].visibility > 0.5)

    # Distance check
    hip_y = (landmarks[LEFT_HIP].y + landmarks[RIGHT_HIP].y) * 0.5
    ankle_y = (landmarks[LEFT_ANKLE].y + landmarks[RIGHT_ANKLE].y) * 0.5
    body_height_pixels = abs((ankle_y - hip_y) * height)
    good_distance = 150 < body_height_pixels < 400

    data['visibility'] = {
        'head': head_visible,
        'arms': arms_visible,
        'legs': legs_visible,
        'distance': good_distance
    }

    all_visible = head_visible and arms_visible and legs_visible and good_distance

    if all_visible:
        # Collect calibration frame
        lh = landmarks[LEFT_HIP]
        rh = landmarks[RIGHT_HIP]
        la = landmarks[LEFT_ANKLE]
        ra = landmarks[RIGHT_ANKLE]

        left_leg_px = compute_distance(
            (lh.x * width, lh.y * height),
            (la.x * width, la.y * height)
        )
        right_leg_px = compute_distance(
            (rh.x * width, rh.y * height),
            (ra.x * width, ra.y * height)
        )
        avg_leg_px = (left_leg_px + right_leg_px) / 2

        state.calibration_frames.append(avg_leg_px)
        data['progress'] = len(state.calibration_frames)
        data['phase'] = 'calibrating'
        data['message'] = f'Hold still... {len(state.calibration_frames)}/30'

        if len(state.calibration_frames) >= 30:
            # Calibration complete
            avg_px = np.mean(state.calibration_frames)
            state.pixels_per_cm = avg_px / state.expected_leg_length_cm
            state.calibration_complete = True
            data['phase'] = 'complete'
            data['message'] = 'Calibration complete!'
            data['pixels_per_cm'] = state.pixels_per_cm
    else:
        state.calibration_frames = []  # Reset if not all visible
        data['message'] = 'Position yourself so all body parts are visible'

    return image, data


def process_analysis(image, results, width, height):
    """Process frame during gait analysis"""
    data = {
        'trial': state.trial_number,
        'measurements': {},
        'evaluations': {},
        'feedback': [],
        'phase': 'STANDING',
        'score': None
    }

    if not results.pose_landmarks or state.pixels_per_cm is None:
        return image, data

    landmarks = results.pose_landmarks.landmark
    world_landmarks = results.pose_world_landmarks.landmark if results.pose_world_landmarks else None

    current_time = time.time()

    # Check visibility
    def in_frame(lm, margin=0.05):
        return margin < lm.x < 1.0 - margin and margin < lm.y < 1.0 - margin

    right_arm_visible = check_visibility(landmarks, [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST], VISIBILITY_THRESHOLD)
    left_arm_visible = check_visibility(landmarks, [LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST], VISIBILITY_THRESHOLD)

    right_leg_visible = (check_visibility(landmarks, [RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE], VISIBILITY_THRESHOLD) and
                        in_frame(landmarks[RIGHT_HIP]) and in_frame(landmarks[RIGHT_KNEE]) and in_frame(landmarks[RIGHT_ANKLE]) and
                        landmarks[RIGHT_KNEE].y > landmarks[RIGHT_HIP].y and landmarks[RIGHT_ANKLE].y > landmarks[RIGHT_KNEE].y)

    left_leg_visible = (check_visibility(landmarks, [LEFT_HIP, LEFT_KNEE, LEFT_ANKLE], VISIBILITY_THRESHOLD) and
                       in_frame(landmarks[LEFT_HIP]) and in_frame(landmarks[LEFT_KNEE]) and in_frame(landmarks[LEFT_ANKLE]) and
                       landmarks[LEFT_KNEE].y > landmarks[LEFT_HIP].y and landmarks[LEFT_ANKLE].y > landmarks[LEFT_KNEE].y)

    trunk_visible = check_visibility(landmarks, [LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP], VISIBILITY_THRESHOLD)
    feet_visible = (check_visibility(landmarks, [LEFT_FOOT_INDEX, RIGHT_FOOT_INDEX], VISIBILITY_THRESHOLD) and
                   in_frame(landmarks[LEFT_ANKLE]) and in_frame(landmarks[RIGHT_ANKLE]))

    # Extract positions (with filtering)
    inv_ppc = 1.0 / state.pixels_per_cm

    # Compute measurements
    # Shoulders
    lx_shoulder = landmarks[LEFT_SHOULDER].x * width
    ly_shoulder = landmarks[LEFT_SHOULDER].y * height
    rx_shoulder = landmarks[RIGHT_SHOULDER].x * width
    ry_shoulder = landmarks[RIGHT_SHOULDER].y * height

    # Hips
    lx_hip = landmarks[LEFT_HIP].x * width
    ly_hip = landmarks[LEFT_HIP].y * height
    rx_hip = landmarks[RIGHT_HIP].x * width
    ry_hip = landmarks[RIGHT_HIP].y * height

    # Ankles
    lx_ankle = landmarks[LEFT_ANKLE].x * width
    ly_ankle = landmarks[LEFT_ANKLE].y * height
    rx_ankle = landmarks[RIGHT_ANKLE].x * width
    ry_ankle = landmarks[RIGHT_ANKLE].y * height

    # Leg lengths
    left_leg_px = compute_distance((lx_hip, ly_hip), (lx_ankle, ly_ankle))
    right_leg_px = compute_distance((rx_hip, ry_hip), (rx_ankle, ry_ankle))
    avg_leg_cm = (left_leg_px + right_leg_px) / 2 * inv_ppc

    # Hip width
    hip_width_px = compute_distance((lx_hip, ly_hip), (rx_hip, ry_hip))
    hip_width_cm = hip_width_px * inv_ppc

    # Step length & base width
    step_length = None
    step_ratio = None
    base_of_support = None
    base_ratio = None

    if feet_visible:
        step_length_px = abs(rx_ankle - lx_ankle)
        step_length = step_length_px * inv_ppc
        step_ratio = calculate_step_ratio(step_length, state.expected_leg_length_cm)

        lx_foot = landmarks[LEFT_FOOT_INDEX].x * width
        ly_foot = landmarks[LEFT_FOOT_INDEX].y * height
        rx_foot = landmarks[RIGHT_FOOT_INDEX].x * width
        ry_foot = landmarks[RIGHT_FOOT_INDEX].y * height
        base_px = compute_distance((lx_foot, ly_foot), (rx_foot, ry_foot))
        base_of_support = base_px * inv_ppc
        base_ratio = calculate_base_ratio(base_of_support, hip_width_cm)

    # Compute angles using 3D landmarks
    right_elbow_angle = None
    left_elbow_angle = None
    right_knee_angle = None
    left_knee_angle = None
    trunk_lean_angle = None

    if right_arm_visible and world_landmarks:
        right_elbow_angle = compute_angle_3d(
            extract_point_3d(world_landmarks[RIGHT_SHOULDER]),
            extract_point_3d(world_landmarks[RIGHT_ELBOW]),
            extract_point_3d(world_landmarks[RIGHT_WRIST])
        )

    if left_arm_visible and world_landmarks:
        left_elbow_angle = compute_angle_3d(
            extract_point_3d(world_landmarks[LEFT_SHOULDER]),
            extract_point_3d(world_landmarks[LEFT_ELBOW]),
            extract_point_3d(world_landmarks[LEFT_WRIST])
        )

    if right_leg_visible and world_landmarks:
        right_knee_angle = compute_angle_3d(
            extract_point_3d(world_landmarks[RIGHT_HIP]),
            extract_point_3d(world_landmarks[RIGHT_KNEE]),
            extract_point_3d(world_landmarks[RIGHT_ANKLE])
        )

    if left_leg_visible and world_landmarks:
        left_knee_angle = compute_angle_3d(
            extract_point_3d(world_landmarks[LEFT_HIP]),
            extract_point_3d(world_landmarks[LEFT_KNEE]),
            extract_point_3d(world_landmarks[LEFT_ANKLE])
        )

    if trunk_visible and world_landmarks:
        mid_shoulder = (
            (world_landmarks[LEFT_SHOULDER].x + world_landmarks[RIGHT_SHOULDER].x) / 2,
            (world_landmarks[LEFT_SHOULDER].y + world_landmarks[RIGHT_SHOULDER].y) / 2,
            (world_landmarks[LEFT_SHOULDER].z + world_landmarks[RIGHT_SHOULDER].z) / 2
        )
        mid_hip = (
            (world_landmarks[LEFT_HIP].x + world_landmarks[RIGHT_HIP].x) / 2,
            (world_landmarks[LEFT_HIP].y + world_landmarks[RIGHT_HIP].y) / 2,
            (world_landmarks[LEFT_HIP].z + world_landmarks[RIGHT_HIP].z) / 2
        )
        trunk_lean_angle = compute_angle_from_vertical_3d(mid_shoulder, mid_hip)

    # Shoulder asymmetry
    shoulder_asym = None
    if trunk_visible:
        shoulder_diff = abs(ly_shoulder - ry_shoulder)
        shoulder_asym = (shoulder_diff / avg_leg_cm) * 100 if avg_leg_cm > 0 else None

    # Update gait phase
    state.phase_detector.update({
        'rx_ankle': rx_ankle, 'ry_ankle': ry_ankle,
        'lx_ankle': lx_ankle, 'ly_ankle': ly_ankle,
        'rx_foot': rx_ankle, 'ry_foot': ry_ankle,
        'lx_foot': lx_ankle, 'ly_foot': ly_ankle,
        'rx_hip': rx_hip, 'ry_hip': ry_hip,
        'lx_hip': lx_hip, 'ly_hip': ly_hip
    })
    current_phase = state.phase_detector.get_phase()

    # Evaluate
    evaluations = {
        'elbow_r': evaluate_elbow(right_elbow_angle, 'right', current_phase),
        'elbow_l': evaluate_elbow(left_elbow_angle, 'left', current_phase),
        'knee_r': evaluate_knee(right_knee_angle, 'right'),
        'knee_l': evaluate_knee(left_knee_angle, 'left'),
        'trunk': evaluate_trunk_lean(trunk_lean_angle, current_phase),
        'shoulder': evaluate_shoulder_asym(shoulder_asym),
        'step': evaluate_step_length(length_cm=step_length, ratio=step_ratio, use_ratio=True),
        'base': evaluate_base_width(width_cm=base_of_support, ratio=base_ratio, use_ratio=True)
    }

    # Update tracker
    measurements = {}
    if right_elbow_angle is not None: measurements['elbow_r'] = right_elbow_angle
    if left_elbow_angle is not None: measurements['elbow_l'] = left_elbow_angle
    if trunk_lean_angle is not None: measurements['trunk_lean'] = trunk_lean_angle
    if right_knee_angle is not None: measurements['knee_r'] = right_knee_angle
    if left_knee_angle is not None: measurements['knee_l'] = left_knee_angle
    if step_length is not None: measurements['step_length'] = step_length
    if base_of_support is not None: measurements['base_width'] = base_of_support
    if shoulder_asym is not None: measurements['shoulder_asym'] = shoulder_asym

    state.tracker.update(measurements=measurements, evaluations=evaluations)

    # Store frame for session analysis (used in feedback step)
    if right_elbow_angle is not None or left_elbow_angle is not None:
        frame_data = {
            'measurements': {
                'elbow_r': right_elbow_angle,
                'elbow_l': left_elbow_angle,
                'trunk_lean': trunk_lean_angle,
                'gait_phase': current_phase
            }
        }
        state.session_frames.append(frame_data)
        # Keep only last 300 frames (~10 seconds)
        if len(state.session_frames) > 300:
            state.session_frames = state.session_frames[-300:]

    # Get persistent issues
    persistent_issues = []
    for key in ['elbow_r', 'elbow_l', 'trunk', 'knee_r', 'knee_l', 'step', 'base', 'shoulder']:
        if state.tracker.is_issue_persistent(key, min_persistence=0.6):
            msg = evaluations[key].get('message')
            if msg:
                persistent_issues.append(msg)

    # Track issues for playback snapshots
    current_time = time.time()
    if state.session_start_time is None:
        state.session_start_time = current_time

    elapsed_time = current_time - state.session_start_time

    # Define issue detection with strict thresholds
    detected_issues = []

    # Elbow issues (only flag if significantly outside range)
    if right_elbow_angle is not None:
        if right_elbow_angle < 140:
            detected_issues.append({
                'type': 'elbow_r_bent',
                'message': f'Right elbow too bent ({right_elbow_angle:.0f}°)',
                'location': 'right_elbow',
                'severity': 'warning' if right_elbow_angle > 130 else 'critical'
            })
        elif right_elbow_angle > 170:
            detected_issues.append({
                'type': 'elbow_r_straight',
                'message': f'Right elbow too straight ({right_elbow_angle:.0f}°)',
                'location': 'right_elbow',
                'severity': 'warning' if right_elbow_angle < 175 else 'critical'
            })

    if left_elbow_angle is not None:
        if left_elbow_angle < 140:
            detected_issues.append({
                'type': 'elbow_l_bent',
                'message': f'Left elbow too bent ({left_elbow_angle:.0f}°)',
                'location': 'left_elbow',
                'severity': 'warning' if left_elbow_angle > 130 else 'critical'
            })
        elif left_elbow_angle > 170:
            detected_issues.append({
                'type': 'elbow_l_straight',
                'message': f'Left elbow too straight ({left_elbow_angle:.0f}°)',
                'location': 'left_elbow',
                'severity': 'warning' if left_elbow_angle < 175 else 'critical'
            })

    # Trunk lean (only flag significant lean)
    if trunk_lean_angle is not None and trunk_lean_angle > 15:
        detected_issues.append({
            'type': 'trunk_lean',
            'message': f'Excessive forward lean ({trunk_lean_angle:.0f}°)',
            'location': 'trunk',
            'severity': 'warning' if trunk_lean_angle < 20 else 'critical'
        })

    # Shoulder asymmetry (only flag significant asymmetry)
    if shoulder_asym is not None and shoulder_asym > 8:
        detected_issues.append({
            'type': 'shoulder_asym',
            'message': f'Shoulder asymmetry detected ({shoulder_asym:.0f}%)',
            'location': 'shoulders',
            'severity': 'warning' if shoulder_asym < 12 else 'critical'
        })

    # Update issue persistence tracking
    current_issue_types = {issue['type'] for issue in detected_issues}

    for issue in detected_issues:
        issue_type = issue['type']
        if issue_type not in state.current_issues:
            state.current_issues[issue_type] = {
                'start_time': elapsed_time,
                'count': 1,
                'last_seen': elapsed_time,
                'issue': issue,
                'snapshot_taken': False
            }
        else:
            state.current_issues[issue_type]['count'] += 1
            state.current_issues[issue_type]['last_seen'] = elapsed_time
            state.current_issues[issue_type]['issue'] = issue

    # Clear issues that haven't been seen recently (> 0.5 seconds)
    issues_to_remove = []
    for issue_type, tracking in state.current_issues.items():
        if issue_type not in current_issue_types:
            if elapsed_time - tracking['last_seen'] > 0.5:
                issues_to_remove.append(issue_type)

    for issue_type in issues_to_remove:
        del state.current_issues[issue_type]

    # Capture snapshot when issue crosses persistence threshold
    for issue_type, tracking in state.current_issues.items():
        if tracking['count'] >= state.issue_persistence_threshold and not tracking['snapshot_taken']:
            # Encode current frame for snapshot
            _, buffer = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 75])
            frame_base64 = base64.b64encode(buffer).decode('utf-8')

            snapshot = {
                'timestamp': tracking['start_time'],
                'duration': elapsed_time - tracking['start_time'],
                'frame': frame_base64,
                'issue': tracking['issue'],
                'measurements': {
                    'elbow_r': round(right_elbow_angle, 1) if right_elbow_angle else None,
                    'elbow_l': round(left_elbow_angle, 1) if left_elbow_angle else None,
                    'trunk_lean': round(trunk_lean_angle, 1) if trunk_lean_angle else None,
                    'shoulder_asym': round(shoulder_asym, 1) if shoulder_asym else None
                }
            }
            state.issue_snapshots.append(snapshot)
            tracking['snapshot_taken'] = True

            # Limit to 20 snapshots max
            if len(state.issue_snapshots) > 20:
                state.issue_snapshots = state.issue_snapshots[-20:]

    # Track analysis progress for auto-transition
    state.analysis_frame_count += 1

    # Count valid measurements (at least one elbow angle detected)
    if right_elbow_angle is not None or left_elbow_angle is not None:
        state.valid_measurement_count += 1

    # Count weight-bearing frames
    if current_phase.startswith('WEIGHT_BEARING'):
        state.weight_bearing_count += 1

    # Store measurement for variance tracking (only valid ones)
    if right_elbow_angle is not None and left_elbow_angle is not None:
        state.measurement_history.append({
            'elbow_avg': (right_elbow_angle + left_elbow_angle) / 2,
            'trunk': trunk_lean_angle if trunk_lean_angle else 0
        })
        # Keep last 60 measurements
        if len(state.measurement_history) > 60:
            state.measurement_history = state.measurement_history[-60:]

    # Determine analysis status
    progress_pct = min(100, (state.analysis_frame_count / state.min_frames_required) * 100)

    if state.analysis_frame_count < 60:
        analysis_status = 'starting'
        analysis_message = 'Keep walking...'
    elif state.analysis_frame_count < state.min_frames_required:
        analysis_status = 'collecting'
        analysis_message = 'Keep moving, gathering data...'
    elif state.valid_measurement_count < state.min_valid_measurements:
        analysis_status = 'need_data'
        analysis_message = 'Need more clear poses, keep walking...'
    elif state.weight_bearing_count < state.min_weight_bearing:
        analysis_status = 'need_walking'
        analysis_message = 'Please continue walking with crutches...'
    else:
        # Check measurement consistency (low variance = consistent data)
        if len(state.measurement_history) >= 30:
            elbow_values = [m['elbow_avg'] for m in state.measurement_history[-30:]]
            variance = np.var(elbow_values)
            if variance < 100:  # Reasonably consistent
                analysis_status = 'ready'
                analysis_message = 'Analysis complete!'
                state.analysis_ready = True
            else:
                analysis_status = 'stabilizing'
                analysis_message = 'Almost done, keep steady...'
        else:
            analysis_status = 'almost_ready'
            analysis_message = 'Almost done...'

    # Build response data
    data['phase'] = current_phase
    data['measurements'] = {
        'elbow_r': round(right_elbow_angle, 1) if right_elbow_angle else None,
        'elbow_l': round(left_elbow_angle, 1) if left_elbow_angle else None,
        'knee_r': round(right_knee_angle, 1) if right_knee_angle else None,
        'knee_l': round(left_knee_angle, 1) if left_knee_angle else None,
        'trunk_lean': round(trunk_lean_angle, 1) if trunk_lean_angle else None,
        'step_length': round(step_length, 1) if step_length else None,
        'base_width': round(base_of_support, 1) if base_of_support else None,
        'shoulder_asym': round(shoulder_asym, 1) if shoulder_asym else None
    }
    data['evaluations'] = {
        k: {'status': v['status'], 'color': v['color']}
        for k, v in evaluations.items()
    }
    data['feedback'] = persistent_issues[:3]
    data['current_settings'] = {
        'grip_position': state.current_grip_idx + 1,
        'grip_cm': state.device_profile.setting_to_cm(state.current_grip_idx, 'grip'),
        'overall_position': state.current_overall_idx + 1,
        'overall_cm': state.device_profile.setting_to_cm(state.current_overall_idx, 'overall')
    }

    # Add analysis progress info
    data['analysis_progress'] = {
        'status': analysis_status,
        'message': analysis_message,
        'progress_pct': round(progress_pct),
        'ready': state.analysis_ready,
        'frames_collected': state.analysis_frame_count,
        'valid_measurements': state.valid_measurement_count
    }

    return image, data


# ========================================
# Main
# ========================================

if __name__ == '__main__':
    print("=" * 60)
    print("CrutchGuard Web Application")
    print("=" * 60)
    print("\nStarting server at http://localhost:5001")
    print("Press Ctrl+C to stop\n")

    # Pre-initialize camera on the main thread so macOS shows the
    # camera permission dialog here (not from a background thread).
    print("Initializing camera...")
    _test_cap = cv2.VideoCapture(0)
    if _test_cap.isOpened():
        print("Camera access granted.")
        _test_cap.release()
    else:
        print("Warning: Could not open camera. Check System Settings → Privacy & Security → Camera and grant access to your terminal app, then restart.")

    socketio.run(app, host='0.0.0.0', port=5001, debug=False, allow_unsafe_werkzeug=True)
