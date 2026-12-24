import cv2
import os
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
from backend.config import DEPTH_DIR, MIN_DEPTH_METERS, MAX_DEPTH_METERS

MODEL_PATH = Path(__file__).parent.parent.parent / "models" / "depth_anything_v2_small.onnx"

class DepthEstimator:
    """Estimates dense monocular depth maps from RGB frames.
    Priority: Depth-Anything V2 (ONNX) > Geometric Edge-Aware Fallback.
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.ort_session = None
        self.model = None  # PyTorch (legacy, not used)
        self._init_model()

    def _init_model(self):
        """Loads Depth-Anything V2 via ONNX Runtime (fast, CPU-friendly, ~49MB model)."""
        # 1. Try ONNX Runtime with Depth-Anything V2
        if MODEL_PATH.exists():
            try:
                import onnxruntime as ort
                print(f"[R-MAP Depth] Loading Depth-Anything V2 Small ONNX model from {MODEL_PATH}")
                sess_options = ort.SessionOptions()
                sess_options.intra_op_num_threads = 4
                self.ort_session = ort.InferenceSession(
                    str(MODEL_PATH),
                    sess_options=sess_options,
                    providers=["CPUExecutionProvider"]
                )
                # Warm-up with a dummy image
                dummy = np.zeros((1, 3, 518, 518), dtype=np.float32)
                input_name = self.ort_session.get_inputs()[0].name
                self.ort_session.run(None, {input_name: dummy})
                print("[R-MAP Depth] Depth-Anything V2 ONNX model loaded and warmed up.")
                return
            except Exception as e:
                print(f"[R-MAP Depth] ONNX model init failed ({e}). Trying PyTorch MiDaS...")
                self.ort_session = None
        else:
            print(f"[R-MAP Depth] ONNX model not found at {MODEL_PATH}. Run download_depth_model.py to enable AI depth.")

        # 2. Try PyTorch MiDaS (legacy)
        try:
            import torch
            print("[R-MAP Depth] Initializing MiDaS_small depth model on CPU...")
            self.model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
            self.model.to(self.device)
            self.model.eval()
            midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
            self.transform = midas_transforms.small_transform
            print("[R-MAP Depth] MiDaS_small model loaded successfully.")
        except Exception as e:
            print(f"[R-MAP Depth] PyTorch fallback skipped ({e}). Using geometric edge-aware depth.")
            self.model = None

    def _estimate_onnx(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Run Depth-Anything V2 ONNX inference."""
        h, w = frame_bgr.shape[:2]
        
        # Preprocess: resize to 518x518, normalize to ImageNet stats
        input_size = 518
        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
        img_float = img_resized.astype(np.float32) / 255.0
        
        # ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img_norm = (img_float - mean) / std
        
        # NCHW format
        img_batch = img_norm.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)
        
        # Run inference
        input_name = self.ort_session.get_inputs()[0].name
        output = self.ort_session.run(None, {input_name: img_batch})[0]
        
        # Output shape: (1, H, W) or (1, 1, H, W) — disparity/inverse depth
        depth_raw = output.squeeze()
        
        # Resize back to original frame size
        depth_resized = cv2.resize(depth_raw, (w, h), interpolation=cv2.INTER_LINEAR)
        
        # Depth-Anything outputs relative disparity (higher = closer).
        # Normalize to [MIN_DEPTH, MAX_DEPTH] meters with inversion.
        d_min, d_max = depth_resized.min(), depth_resized.max()
        if d_max > d_min:
            normalized_disp = (depth_resized - d_min) / (d_max - d_min)
        else:
            normalized_disp = np.ones_like(depth_resized) * 0.5
        
        # Invert: high disparity = close object
        depth_meters = MIN_DEPTH_METERS + (1.0 - normalized_disp) * (MAX_DEPTH_METERS - MIN_DEPTH_METERS)
        return depth_meters.astype(np.float32)

    def _estimate_geometric(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Improved geometric fallback for indoor room depth estimation.
        Uses multiple visual cues: perspective, texture gradient, luminance variance,
        saturation, and edge density to produce a much more realistic indoor depth map.
        """
        h, w = frame_bgr.shape[:2]
        y_indices, x_indices = np.indices((h, w), dtype=np.float32)

        # ── Cue 1: Vertical perspective gradient (floor=close, ceiling/horizon=far) ──
        # For indoor rooms: floor pixels in lower 40% of image, horizon ~35-40%
        horizon_frac = 0.40
        horizon_y = h * horizon_frac
        # Below horizon: closer. Above horizon: farther.
        v_norm = np.clip((y_indices - horizon_y) / (h - horizon_y + 1e-5), 0.0, 1.0)
        depth_perspective = MIN_DEPTH_METERS + (1.0 - v_norm) * (MAX_DEPTH_METERS - MIN_DEPTH_METERS)

        # ── Cue 2: Texture/detail gradient (defocus → far objects have less texture) ──
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Local Laplacian variance → sharp = close, blurry = far
        laplacian = cv2.Laplacian(gray, cv2.CV_32F)
        abs_lap = np.abs(laplacian)
        # Smooth the sharpness map
        sharpness = cv2.GaussianBlur(abs_lap, (31, 31), 0)
        sharpness_norm = np.clip(sharpness / (sharpness.max() + 1e-5), 0.0, 1.0)
        # Sharper → closer
        depth_sharpness = MIN_DEPTH_METERS + (1.0 - sharpness_norm) * (MAX_DEPTH_METERS - MIN_DEPTH_METERS)

        # ── Cue 3: Color saturation (colorful objects tend to be closer) ──
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        saturation = hsv[:, :, 1] / 255.0  # 0..1
        sat_smooth = cv2.GaussianBlur(saturation, (21, 21), 0)
        # Higher saturation → closer
        depth_saturation = MIN_DEPTH_METERS + (1.0 - sat_smooth) * (MAX_DEPTH_METERS - MIN_DEPTH_METERS)

        # ── Cue 4: Edge density (walls/edges at distance boundaries) ──
        gray_u8 = gray.astype(np.uint8)
        edges = cv2.Canny(gray_u8, 30, 100).astype(np.float32) / 255.0
        edge_density = cv2.GaussianBlur(edges, (41, 41), 0)
        # Dense edges = object boundaries = mid-range depth
        depth_edges = MIN_DEPTH_METERS + (1.0 - edge_density * 0.5) * (MAX_DEPTH_METERS - MIN_DEPTH_METERS) * 0.8

        # ── Cue 5: Horizontal center bias (objects in center tend to be at mid-range) ──
        cx_norm = np.abs(x_indices / w - 0.5) * 2.0  # 0 at center, 1 at edges
        depth_center = MIN_DEPTH_METERS + cx_norm * (MAX_DEPTH_METERS - MIN_DEPTH_METERS) * 0.3

        # ── Weighted fusion ──
        # Perspective is the dominant cue for indoor rooms
        depth_map = (
            depth_perspective * 0.40 +
            depth_sharpness   * 0.30 +
            depth_saturation  * 0.15 +
            depth_edges       * 0.10 +
            depth_center      * 0.05
        )

        # Bilateral filter to smooth depth while preserving edges
        depth_map = cv2.bilateralFilter(depth_map, 9, 1.5, 1.5)
        depth_map = np.clip(depth_map, MIN_DEPTH_METERS, MAX_DEPTH_METERS)

        return depth_map.astype(np.float32)

    def estimate_frame_depth(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Returns a depth map (float32) scaled in approximate meters [MIN_DEPTH, MAX_DEPTH].
        Uses the best available estimator (ONNX AI > PyTorch MiDaS > Geometric Fallback).
        """
        # 1. ONNX Runtime (Depth-Anything V2) — best quality
        if self.ort_session is not None:
            try:
                return self._estimate_onnx(frame_bgr)
            except Exception as e:
                print(f"[R-MAP Depth] ONNX inference error ({e}), falling back to geometric.")

        # 2. PyTorch MiDaS (if installed)
        if self.model is not None:
            try:
                import torch
                h, w = frame_bgr.shape[:2]
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                input_batch = self.transform(rgb).to(self.device)
                with torch.no_grad():
                    prediction = self.model(input_batch)
                    prediction = torch.nn.functional.interpolate(
                        prediction.unsqueeze(1), size=(h, w),
                        mode="bicubic", align_corners=False,
                    ).squeeze()
                    depth_raw = prediction.cpu().numpy()
                d_min, d_max = depth_raw.min(), depth_raw.max()
                normalized_disp = (depth_raw - d_min) / (d_max - d_min + 1e-5)
                depth_meters = MIN_DEPTH_METERS + (1.0 - normalized_disp) * (MAX_DEPTH_METERS - MIN_DEPTH_METERS)
                return depth_meters.astype(np.float32)
            except Exception as e:
                print(f"[R-MAP Depth] PyTorch inference error ({e}), using geometric.")

        # 3. Improved Geometric Fallback
        return self._estimate_geometric(frame_bgr)

    def process_frames(self, frames_info: List[Dict[str, Any]], video_id: str) -> List[Dict[str, Any]]:
        """Processes each frame and saves its depth map and depth colormap for preview."""
        output_dir = DEPTH_DIR / video_id
        output_dir.mkdir(parents=True, exist_ok=True)

        depth_records = []
        for item in frames_info:
            img = cv2.imread(item["path"])
            if img is None:
                continue

            depth_map = self.estimate_frame_depth(img)

            # Save raw depth as npz (compressed float array)
            raw_depth_name = f"depth_{item['index']:04d}.npz"
            raw_path = output_dir / raw_depth_name
            np.savez_compressed(str(raw_path), depth=depth_map)

            # Save visual 8-bit colormap preview (TURBO colormap: blue=near, red=far)
            norm_depth = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            depth_color = cv2.applyColorMap(norm_depth, cv2.COLORMAP_TURBO)
            preview_name = f"depth_preview_{item['index']:04d}.jpg"
            preview_path = output_dir / preview_name
            cv2.imwrite(str(preview_path), depth_color)

            depth_records.append({
                "index": item["index"],
                "raw_path": str(raw_path),
                "preview_path": str(preview_path),
                "preview_filename": preview_name,
                "min_dist": float(np.min(depth_map)),
                "max_dist": float(np.max(depth_map)),
                "mean_dist": float(np.mean(depth_map))
            })

        return depth_records
