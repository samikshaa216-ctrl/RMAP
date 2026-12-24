import time
from typing import Dict, Any, Callable, Optional
from backend.pipeline.frame_extractor import FrameExtractor
from backend.pipeline.depth_estimator import DepthEstimator
from backend.pipeline.reconstructor import Reconstructor3D
from backend.pipeline.detector import ObjectDetector3D

class PipelineManager:
    """Orchestrates the full R-MAP reconstruction pipeline.

    Reconstruction priority:
      1. COLMAP sparse SfM + depth fusion  (most accurate)
      2. ORB + improved triangulation fallback  (no COLMAP matches)
    """

    def __init__(self):
        print("[R-MAP Pipeline] Initialising pipeline components...")
        self.extractor       = FrameExtractor()
        self.depth_estimator = DepthEstimator()
        self.reconstructor   = Reconstructor3D()
        self.detector        = ObjectDetector3D()

        # Try to load COLMAP reconstructor (may fail if colmap not installed)
        try:
            from backend.pipeline.colmap_reconstructor import ColmapReconstructor
            self.colmap = ColmapReconstructor()
            print("[R-MAP Pipeline] COLMAP reconstructor available.")
        except Exception as e:
            self.colmap = None
            print(f"[R-MAP Pipeline] COLMAP not available: {e}")

        print("[R-MAP Pipeline] All pipeline components ready.")

    def process_video(
        self,
        video_path: str,
        video_id: str,
        progress_callback: Optional[Callable[[int, str], None]] = None,
    ) -> Dict[str, Any]:
        """Runs the full Offline Reconstruction pipeline."""

        def update(pct: int, msg: str):
            if progress_callback:
                progress_callback(pct, msg)
            print(f"[R-MAP Progress {pct}%] {msg}")

        start_time = time.time()

        # 1. Frame Extraction (0–25%)
        update(5, "Analysing video stream and extracting sharp keyframes...")
        extraction_meta = self.extractor.extract_keyframes(video_path, video_id)
        update(25, f"Extracted {extraction_meta['extracted_count']} keyframes.")

        if extraction_meta["extracted_count"] == 0:
            raise ValueError("No sharp frames could be extracted from the video.")

        # 2. Depth Estimation (25–60%)
        update(30, "Inferring dense depth maps via Depth-Anything V2 ONNX...")
        depth_meta = self.depth_estimator.process_frames(extraction_meta["frames"], video_id)
        update(60, f"Generated {len(depth_meta)} depth maps.")

        # 3. 3D Reconstruction (60–80%)
        update(65, "Reconstructing 3D scene...")
        scene_meta = None
        method = "unknown"

        # 3a. Try COLMAP
        if self.colmap is not None and extraction_meta["extracted_count"] >= 6:
            try:
                update(66, "Attempting COLMAP sparse SfM reconstruction...")

                def colmap_cb(msg):
                    update(67, f"COLMAP: {msg}")

                scene_meta = self.colmap.process(
                    video_id,
                    extraction_meta["frames"],
                    depth_meta,
                    extraction_meta["intrinsics"],
                    progress_cb=colmap_cb,
                )
                method = "COLMAP"
                update(80, f"COLMAP reconstruction: {scene_meta['total_points']} pts.")
            except Exception as e:
                import traceback
                traceback.print_exc()
                update(67, f"COLMAP failed ({e}). Falling back to ORB pipeline...")
                scene_meta = None

        # 3b. ORB fallback
        if scene_meta is None:
            update(68, "Running ORB + depth fusion reconstruction...")
            scene_meta = self.reconstructor.build_scene(
                video_id,
                extraction_meta["frames"],
                depth_meta,
                extraction_meta["intrinsics"],
            )
            scene_meta["reconstruction_method"] = "ORB_fallback"
            method = "ORB_fallback"
            update(80, f"ORB reconstruction: {scene_meta['total_points']} pts.")

        # 4. Object Detection (80–95%)
        update(85, "Running object recognition and 3D grounding...")
        objects_meta = self.detector.detect_and_lift_3d(
            extraction_meta["frames"],
            depth_meta,
            extraction_meta["intrinsics"],
        )
        scene_meta["objects"] = objects_meta
        update(95, f"Detected {len(objects_meta)} objects.")

        # Finalise
        elapsed = round(time.time() - start_time, 2)
        scene_meta["elapsed_sec"]           = elapsed
        scene_meta["extraction"]            = extraction_meta
        scene_meta["reconstruction_method"] = method

        import json
        with open(scene_meta["json_path"], "w", encoding="utf-8") as f:
            json.dump(scene_meta, f)

        update(100, f"Reconstruction complete in {elapsed}s using {method}.")
        return scene_meta


# Singleton
pipeline_manager = PipelineManager()
