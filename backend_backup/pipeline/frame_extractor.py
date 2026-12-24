import cv2
import os
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from backend.config import FRAMES_DIR, DEFAULT_SAMPLE_FPS, BLUR_THRESHOLD, MAX_FRAME_WIDTH, DEFAULT_FOV_DEG

class FrameExtractor:
    """Extracts, filters, and downsamples keyframes from input reconnaissance video."""
    
    def __init__(self, sample_fps: int = DEFAULT_SAMPLE_FPS, blur_thresh: float = BLUR_THRESHOLD, max_width: int = MAX_FRAME_WIDTH):
        self.sample_fps = sample_fps
        self.blur_thresh = blur_thresh
        self.max_width = max_width

    def compute_blur_metric(self, image: np.ndarray) -> float:
        """Returns the variance of the Laplacian (higher means sharper)."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    def extract_keyframes(self, video_path: str, video_id: str) -> Dict[str, Any]:
        """Extracts sharp keyframes from the video."""
        output_dir = FRAMES_DIR / video_id
        output_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video: {video_path}")

        native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration_sec = total_frames / native_fps if native_fps > 0 else 0

        # Frame step based on requested sampling FPS
        step = max(1, int(round(native_fps / self.sample_fps)))
        
        extracted_frames: List[Dict[str, Any]] = []
        frame_idx = 0
        saved_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0:
                # Resize frame if needed for fast processing on CPU
                h, w = frame.shape[:2]
                if w > self.max_width:
                    scale = self.max_width / float(w)
                    new_h = int(round(h * scale))
                    frame_resized = cv2.resize(frame, (self.max_width, new_h), interpolation=cv2.INTER_AREA)
                else:
                    frame_resized = frame

                # Blur check
                sharpness = self.compute_blur_metric(frame_resized)
                # Keep frame if sufficiently sharp or if we need at least some frames
                if sharpness >= self.blur_thresh or len(extracted_frames) == 0:
                    frame_filename = f"frame_{saved_count:04d}.jpg"
                    frame_filepath = output_dir / frame_filename
                    cv2.imwrite(str(frame_filepath), frame_resized, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

                    extracted_frames.append({
                        "index": saved_count,
                        "frame_idx_native": frame_idx,
                        "timestamp": round(frame_idx / native_fps, 2),
                        "path": str(frame_filepath),
                        "filename": frame_filename,
                        "sharpness": round(sharpness, 1),
                        "width": frame_resized.shape[1],
                        "height": frame_resized.shape[0]
                    })
                    saved_count += 1

            frame_idx += 1

        cap.release()

        # Compute pinhole camera intrinsics for resized frames
        if extracted_frames:
            w = extracted_frames[0]["width"]
            h = extracted_frames[0]["height"]
            fov_rad = np.radians(DEFAULT_FOV_DEG)
            fx = (w / 2.0) / np.tan(fov_rad / 2.0)
            fy = fx
            cx = w / 2.0
            cy = h / 2.0
            intrinsics = {
                "fx": float(fx),
                "fy": float(fy),
                "cx": float(cx),
                "cy": float(cy),
                "width": w,
                "height": h,
                "fov_deg": DEFAULT_FOV_DEG
            }
        else:
            intrinsics = {}

        return {
            "video_id": video_id,
            "total_native_frames": total_frames,
            "native_fps": round(native_fps, 2),
            "duration_sec": round(duration_sec, 2),
            "extracted_count": len(extracted_frames),
            "frames": extracted_frames,
            "intrinsics": intrinsics
        }
