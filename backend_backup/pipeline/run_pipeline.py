import time
from typing import Dict, Any, Callable, Optional
from backend.pipeline.frame_extractor import FrameExtractor
from backend.pipeline.depth_estimator import DepthEstimator
from backend.pipeline.reconstructor import Reconstructor3D
from backend.pipeline.detector import ObjectDetector3D

class PipelineManager:
    """Orchestrates video extraction, monocular depth, 3D unprojection, and YOLO object recognition."""

    def __init__(self):
        print("[R-MAP Pipeline] Initializing pipeline components...")
        self.extractor = FrameExtractor()
        self.depth_estimator = DepthEstimator()
        self.reconstructor = Reconstructor3D()
        self.detector = ObjectDetector3D()
        print("[R-MAP Pipeline] All pipeline components ready.")

    def process_video(self, video_path: str, video_id: str, progress_callback: Optional[Callable[[int, str], None]] = None) -> Dict[str, Any]:
        """Runs the full Offline Reconstruction pipeline with granular progress reporting."""
        
        def update(pct: int, msg: str):
            if progress_callback:
                progress_callback(pct, msg)
            print(f"[R-MAP Progress {pct}%] {msg}")

        start_time = time.time()
        
        # 1. Frame Extraction (0% - 25%)
        update(5, "Analyzing video stream and extracting sharp keyframes...")
        extraction_meta = self.extractor.extract_keyframes(video_path, video_id)
        update(25, f"Extracted {extraction_meta['extracted_count']} keyframes successfully.")

        if extraction_meta["extracted_count"] == 0:
            raise ValueError("No sharp frames could be extracted from the video.")

        # 2. Depth Estimation (25% - 60%)
        update(30, "Inferring monocular dense depth maps using AI model...")
        depth_meta = self.depth_estimator.process_frames(extraction_meta["frames"], video_id)
        update(60, f"Generated {len(depth_meta)} depth maps.")

        # 3. 3D Spatial Reconstruction (60% - 80%)
        update(65, "Back-projecting RGB-D pixels to 3D point cloud & voxelizing...")
        scene_meta = self.reconstructor.build_scene(
            video_id, 
            extraction_meta["frames"], 
            depth_meta, 
            extraction_meta["intrinsics"]
        )
        update(80, f"Built 3D point cloud with {scene_meta['total_points']} vertices.")

        # 4. Object Detection & 3D Grounding (80% - 95%)
        update(85, "Running YOLOv8 object recognition and calculating 3D centroids...")
        objects_meta = self.detector.detect_and_lift_3d(
            extraction_meta["frames"], 
            depth_meta, 
            extraction_meta["intrinsics"]
        )
        scene_meta["objects"] = objects_meta
        update(95, f"Detected and lifted {len(objects_meta)} objects into 3D world space.")

        # Finalize
        elapsed = round(time.time() - start_time, 2)
        scene_meta["elapsed_sec"] = elapsed
        scene_meta["extraction"] = extraction_meta

        # Resave scene.json with objects included
        import json
        with open(scene_meta["json_path"], "w", encoding="utf-8") as f:
            json.dump(scene_meta, f)

        update(100, f"Reconstruction complete in {elapsed}s.")
        return scene_meta

# Singleton instance
pipeline_manager = PipelineManager()
