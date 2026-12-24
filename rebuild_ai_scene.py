"""
Rebuild user scene with the new Depth-Anything V2 AI depth model.
Run: wsl /usr/bin/python3 /mnt/c/Users/ADMIN/OneDrive/Documents/RMAP/rebuild_ai_scene.py
"""
import sys
sys.path.insert(0, "/mnt/c/Users/ADMIN/OneDrive/Documents/RMAP")

from pathlib import Path
from backend.pipeline.frame_extractor import FrameExtractor
from backend.pipeline.depth_estimator import DepthEstimator
from backend.pipeline.reconstructor import Reconstructor3D
from backend.pipeline.detector import ObjectDetector3D
from backend.config import UPLOAD_DIR, DATA_DIR
import json

# Find the user's bedroom video
video_id = "recon_1788582030"
upload_path = None
for f in UPLOAD_DIR.glob(f"{video_id}_*"):
    upload_path = f
    break

if upload_path is None:
    # Try new upload IDs
    for f in UPLOAD_DIR.glob("recon_*"):
        print(f"Found upload: {f.name}")
    print("ERROR: Could not find bedroom video. Please check uploads directory.")
    sys.exit(1)

print(f"[1/5] Found video: {upload_path.name}")

# Extract keyframes
extractor = FrameExtractor()
frames_info, intrinsics = extractor.extract_keyframes(str(upload_path), video_id)
print(f"[2/5] Extracted {len(frames_info)} keyframes. Intrinsics: fx={intrinsics['fx']:.1f}")

# AI Depth estimation (Depth-Anything V2 ONNX)
print(f"[3/5] Running Depth-Anything V2 AI depth estimation on {len(frames_info)} frames...")
estimator = DepthEstimator()
if estimator.ort_session is not None:
    print("  AI model: Depth-Anything V2 Small ONNX ✓")
elif estimator.model is not None:
    print("  AI model: PyTorch MiDaS (fallback)")
else:
    print("  AI model: Geometric heuristic fallback")

depth_info = estimator.process_frames(frames_info, video_id)
print(f"[3/5] Done. Depth range: {depth_info[0]['min_dist']:.2f}m - {depth_info[0]['max_dist']:.2f}m")

# 3D Reconstruction (solid mesh)
print(f"[4/5] Building solid 3D mesh from {len(frames_info)} keyframes...")
reconstructor = Reconstructor3D()
scene_data = reconstructor.build_scene(video_id, frames_info, depth_info, intrinsics)

# Object detection
print(f"[5/5] Detecting 3D objects...")
detector = ObjectDetector3D()
objects = detector.detect_and_lift_3d(frames_info, depth_info, intrinsics)
scene_data["objects"] = objects

# Patch the on-disk JSON with objects
scene_json = Path(scene_data["json_path"])
with open(scene_json, "r") as f:
    stored = json.load(f)
stored["objects"] = objects
with open(scene_json, "w") as f:
    json.dump(stored, f)

print(f"\n✓ AI RECONSTRUCTION COMPLETE!")
print(f"  Scene ID:    {scene_data['scene_id']}")
print(f"  Vertices:    {scene_data['total_points']:,}")
print(f"  Triangles:   {scene_data['total_faces']:,}")
print(f"  Objects:     {len(objects)}")
print(f"  Bounds:      {scene_data['bounds']}")
print(f"  Depth model: {'AI (Depth-Anything V2)' if estimator.ort_session else 'Geometric'}")
print(f"\nOpen http://localhost:8000 and upload your video, or click 'Load Demo Room'.")
print(f"Scene '{scene_data['scene_id']}' is on disk — use /api/scene/{scene_data['scene_id']} to load it.")
