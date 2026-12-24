import glob
from pathlib import Path
from backend.pipeline.reconstructor import Reconstructor3D
from backend.pipeline.detector import ObjectDetector3D
import json

if __name__ == "__main__":
    rec = Reconstructor3D()
    detector = ObjectDetector3D()

    video_id = "recon_1788582030"
    frames = sorted(glob.glob(f"data/frames/{video_id}/*.jpg"))
    frames_info = [{"path": p, "index": i} for i, p in enumerate(frames)]
    depths = sorted(glob.glob(f"data/depth/{video_id}/*.npz"))
    depth_info = [{"raw_path": p, "index": i} for i, p in enumerate(depths)]
    intrinsics = {"fx": 550.0, "fy": 550.0, "cx": 320.0, "cy": 240.0, "width": 640, "height": 480}

    print(f"Rebuilding solid 3D mesh for {video_id} ({len(frames)} frames)...")
    scene_meta = rec.build_scene(video_id, frames_info, depth_info, intrinsics)
    
    # Run detector
    objects = detector.detect_and_lift_3d(frames_info, depth_info, intrinsics)
    scene_meta["objects"] = objects

    with open(scene_meta["json_path"], "w", encoding="utf-8") as f:
        json.dump(scene_meta, f)

    print("\n--- SOLID MESH GENERATION RESULTS ---")
    print("Total 3D Vertices:", scene_meta["total_points"])
    print("Total Mesh Faces (Triangles):", scene_meta["total_faces"])
    print("Room Bounding Box:", scene_meta["bounds"])
    print("3D Objects Grounded:", len(objects))
    print("OBJ Mesh File:", scene_meta.get("obj_path"))
    print("JSON Scene File:", scene_meta.get("json_path"))
    print("--- SUCCESS ---")
