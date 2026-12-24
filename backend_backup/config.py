import os
from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
FRAMES_DIR = DATA_DIR / "frames"
DEPTH_DIR = DATA_DIR / "depth"
SCENES_DIR = DATA_DIR / "scenes"
DEMO_DIR = BASE_DIR / "demo"

# Create directories if they do not exist
for d in [UPLOAD_DIR, FRAMES_DIR, DEPTH_DIR, SCENES_DIR, DEMO_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Video Processing Parameters
DEFAULT_SAMPLE_FPS = 3          # Sample 3-5 frames per second for speed and low overlap
BLUR_THRESHOLD = 30.0           # Laplacian variance threshold to discard blurry frames
MAX_FRAME_WIDTH = 640           # Resize frames for fast depth & reconstruction on CPU

# Pinhole Camera Intrinsics Approximation (Standard Mobile/Webcam FOV ~60 degrees)
# fx = fy = width / (2 * tan(fov / 2)) approx 1.0 * width
DEFAULT_FOV_DEG = 60.0

# 3D Reconstruction Settings
VOXEL_SIZE = 0.05               # 5cm grid downsampling for snappy WebGL performance
MAX_DEPTH_METERS = 8.0          # Max distance cutoff
MIN_DEPTH_METERS = 0.2          # Min distance cutoff

# Hazard Alert Thresholds
GAS_WARN_PPM = 350.0            # Elevated gas concentration
GAS_DANGER_PPM = 650.0          # Hazardous combustible/smoke level
TEMP_WARN_CELSIUS = 40.0        # Thermal warning
TEMP_DANGER_CELSIUS = 60.0      # Thermal danger / fire hotspot
