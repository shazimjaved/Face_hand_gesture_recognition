"""
Configuration file for Hand Gesture Recognition System

This file contains all the configurable parameters for the system.
"""

# Camera settings
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# Hand detection settings
HAND_DETECTION_CONFIDENCE = 0.4
HAND_TRACKING_CONFIDENCE = 0.6
MAX_NUM_HANDS = 2

# Data collection settings
SAMPLES_PER_CLASS = 100
NUM_GESTURE_CLASSES = 5
AUTO_CAPTURE_ENABLED = True  # Auto-captures when a hand is stable
AUTO_CAPTURE_INTERVAL_MS = 700  # Minimum time between auto captures per sample
AUTO_CAPTURE_CONFIDENCE = 0.7   # Min detector confidence to auto-capture

# Gesture class names
GESTURE_NAMES = [
    "fist",           # Class 0
    "open_palm",      # Class 1
    "thumbs_up",      # Class 2
    "peace_sign",     # Class 3
    "pointing"        # Class 4
]

# Model settings
MODEL_INPUT_SHAPE = (63,)  # 21 landmarks × 3 coordinates
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 100
PATIENCE = 15

# Data preprocessing settings
TEST_SIZE = 0.2
VAL_SIZE = 0.2
AUGMENTATION_FACTOR = 3
RANDOM_STATE = 42

# File paths
DATA_DIR = "data"
MODELS_DIR = "models"
PROCESSED_DATA_DIR = "processed_data"

# Visualization settings
PLOT_DPI = 300
FIGURE_SIZE = (10, 8)
COLORS = {
    'landmarks': 'red',
    'connections': 'blue',
    'bounding_box': 'green',
    'text': 'white'
}

# Enhanced Visualization Settings
VISUALIZATION_SCHEME = 'unified'  # Options: 'unified', 'neon', 'sunset', 'ocean'
ENHANCED_POINT_RADIUS = 4
ENHANCED_LINE_THICKNESS = 2
ENHANCED_GLOW_RADIUS = 6
ENHANCED_ALPHA_BLEND = 0.7

# Image Quality Enhancement
UPSCALE_FACTOR = 1.0  # 1.0 = no upscaling, 1.5 = 50% larger
DENOISE_STRENGTH = 0  # 0 = no denoising, higher = more aggressive
ENABLE_BLUR_FILTER = False
ENABLE_SHARPEN_FILTER = False
ENABLE_CONTRAST_ENHANCEMENT = False
ENABLE_SATURATION_ENHANCEMENT = False
ENABLE_VISUAL_EFFECTS = False  # Disable vignette and border effects

# UI/overlay customization
DRAW_FACE_CONTOURS = True
DRAW_FACE_TESSELLATION = False
DRAW_HAND_CONNECTIONS = True
HAND_NODE_SIZE = 8
HAND_LINE_THICKNESS = 3
FACE_LINE_THICKNESS = 1
# Minimal overlay mode (only key points + arrows, hides mesh/connections)
MINIMAL_OVERLAY = True
# Reference overlay: blue hand points + white lines; red face points + green guides
REFERENCE_OVERLAY = True
HIDE_ACTION_UI = False
# Show/hide channels
SHOW_FACE = True
SHOW_HAND = True
# Fingertip/point colors (same for face and hand now)
FINGER_TIP_COLORS = {
    'thumb': (200, 200, 255),
    'index': (200, 200, 255),
    'middle': (200, 200, 255),
    'ring': (200, 200, 255),
    'pinky': (200, 200, 255)
}
# Reference overlay colors (unified look)
REF_FACE_POINT_COLOR = (200, 200, 255)   # face points (BGR)
REF_FACE_GUIDE_COLOR = (0, 255, 0)       # green guides (will be disabled)
REF_HAND_POINT_COLOR = (200, 200, 255)   # hand points (same as face)
REF_HAND_LINE_COLOR = (255, 255, 255)    # hand bone lines
REF_POINT_RADIUS = 3
REF_LINE_THICKNESS = 2
REF_FACE_GUIDE_LINES = 0                 # 0 = no face guide lines
# Gesture trail and labels
HAND_TRAIL_POINTS = 20
HAND_TRAIL_COLOR = (255, 255, 255)
HAND_TRAIL_THICKNESS = 2
ENABLE_HAND_TRAIL = False
SHOW_FINGERTIP_LABELS = False

# Performance settings
FPS_UPDATE_INTERVAL = 1.0  # seconds
GESTURE_HISTORY_LENGTH = 5
CONFIDENCE_THRESHOLD = 0.65  # global fallback

# Per-class confidence thresholds (by gesture name). Falls back to CONFIDENCE_THRESHOLD when missing.
PER_CLASS_CONFIDENCE = {
    'fist': 0.65,
    'open_palm': 0.65,
    'thumbs_up': 0.65,
    'peace_sign': 0.65,
    'pointing': 0.65,
}

# Augmentation settings
NOISE_STD = 0.01
NOISE_CLIP_RANGE = (-1, 1)

# Action mapping (PREFERRED): map gesture name -> action
# Actions supported: 'volume_up', 'volume_down', 'mute', 'next_slide', 'prev_slide', 'play_pause', 'screenshot', 'none'
ACTION_MAPPING_BY_NAME = {
    'fist': 'mute',
    'open_palm': 'play_pause',
    'thumbs_up': 'volume_up',
    'peace_sign': 'next_slide',
    'pointing': 'screenshot'
}

# Backward compatibility: index-based mapping (used only if name-based not available)
ACTION_MAPPING = {
    0: 'mute',         # fist
    1: 'play_pause',   # open_palm
    2: 'volume_up',    # thumbs_up
    3: 'next_slide',   # peace_sign
    4: 'screenshot'    # pointing
}

# Cooldown in seconds to avoid repeated triggers
ACTION_COOLDOWN_SECONDS = 1.8

# Live toggle: start with actions enabled/disabled
ACTIONS_ENABLED_DEFAULT = True
