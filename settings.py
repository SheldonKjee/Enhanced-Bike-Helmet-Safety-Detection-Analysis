from pathlib import Path
import sys
import os

# Get the absolute path of the current file
file_path = Path(__file__).resolve()

# Get the parent directory of the current file
root_path = file_path.parent

# Add the root path to the sys.path list if it is not already there
if root_path not in sys.path:
    sys.path.append(str(root_path))

# Get the relative path of the root directory with respect to the current working directory
ROOT = root_path.relative_to(Path.cwd()) if root_path != Path.cwd() else Path('.')

# ============== SOURCE CONFIGURATIONS ==============
IMAGE = 'Image'
VIDEO = 'Video'
WEBCAM = 'Webcam'
DEVICECAM = 'Devicecam'
RTSP = 'RTSP'
YOUTUBE = 'YouTube'

SOURCES_LIST = [IMAGE, VIDEO, WEBCAM, DEVICECAM, YOUTUBE]

# ============== IMAGE CONFIGURATIONS ==============
IMAGES_DIR = ROOT / 'images'
DEFAULT_IMAGE = IMAGES_DIR / 'BikesHelmets6.png'
DEFAULT_DETECT_IMAGE = IMAGES_DIR / 'BikesHelmets6_detected.jpg'

# ============== VIDEO CONFIGURATIONS ==============
VIDEO_DIR = ROOT / 'videos'
VIDEO_1_PATH = VIDEO_DIR / 'video_1.mp4'
VIDEO_2_PATH = VIDEO_DIR / 'video_2.mp4'
VIDEO_3_PATH = VIDEO_DIR / 'video_3.mp4'
VIDEOS_DICT = {
    'video_1': VIDEO_1_PATH,
    'video_2': VIDEO_2_PATH,
    'video_3': VIDEO_3_PATH,
}

# ============== ML MODEL CONFIGURATIONS ==============
MODEL_DIR = ROOT / 'weights'
DETECTION_MODEL = MODEL_DIR / 'best.pt'
SEGMENTATION_MODEL = MODEL_DIR / 'best.pt'

# Model inference settings
MODEL_CONFIDENCE_DEFAULT = 0.40  # Default confidence threshold
MODEL_IOU_THRESHOLD = 0.45  # IOU threshold for NMS

# ============== DETECTION CONFIGURATIONS ==============
# Class IDs for the detection model
CLASS_NAMES = {
    0: 'bike',      # Motorcycle/Bike
    1: 'helmet',    # Helmet
    2: 'person',    # Person
    3: 'head'       # Head without helmet
}

# Detection thresholds
HELMET_HEAD_MATCH_THRESHOLD = 100  # pixels
OVERCROWDING_THRESHOLD = 150  # pixels
MAX_PEOPLE_PER_BIKE = 2  # Legal limit for two-wheelers

# ============== WEBCAM CONFIGURATIONS ==============
WEBCAM_PATH = 0  # Default webcam (0 for primary camera)

# ============== PERFORMANCE CONFIGURATIONS ==============
VIDEO_FRAME_SKIP = 3  # Process every Nth frame for video
MAX_DETECTION_HISTORY = 100  # Maximum detections to keep in history
IMAGE_MAX_SIZE = 1280  # Maximum image dimension for processing
