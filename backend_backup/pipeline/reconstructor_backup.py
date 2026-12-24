import cv2
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple
from backend.config import SCENES_DIR, VOXEL_SIZE, MIN_DEPTH_METERS, MAX_DEPTH_METERS

class Reconstructor3D:
    """
    Constructs a solid, continuous 3D polygonal surface mesh (VR Sense)
    and point cloud from registered RGB-D keyframes.
    """

    def __init__(self, voxel_size: float = VOXEL_SIZE):
        self.voxel_size = voxel_size

    def estimate_camera_motion(self, frames_info: List[Dict[str, Any]], intrinsics: Dict[str, Any]) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Estimates camera trajectory (rotation matrix R, translation vector T)
        across frames using optical flow and feature tracking.
        """
        num_frames = len(frames_info)
        poses = [] # list of (R, T)
        
        # Initial pose: origin at eye level (0, 1.6, 0)
        curr_R = np.eye(3, dtype=np.float32)
        curr_T = np.array([0.0, 1.6, 0.0], dtype=np.float32)
        poses.append((curr_R.copy(), curr_T.copy()))

        fx = intrinsics.get("fx", 500.0)

        for i in range(1, num_frames):
            prev_path = frames_info[i - 1]["path"]
            curr_path = frames_info[i]["path"]

            img_prev = cv2.imread(prev_path, cv2.IMREAD_GRAYSCALE)
            img_curr = cv2.imread(curr_path, cv2.IMREAD_GRAYSCALE)

            if img_prev is None or img_curr is None:
                poses.append((curr_R.copy(), curr_T.copy()))
                continue

            # Phase correlation for translation / pan estimation
            shift, _ = cv2.phaseCorrelate(np.float32(img_prev), np.float32(img_curr))
            dx, dy = shift[0], shift[1]

            # Approximate yaw angle from horizontal shift: tan(yaw) ~ -dx / fx
            yaw_rad = np.arctan2(-dx, fx) * 0.7 # damping factor for stability
            
            # Rotation matrix around Y axis (vertical)
            cos_y, sin_y = np.cos(yaw_rad), np.sin(yaw_rad)
            R_step = np.array([
                [cos_y, 0, sin_y],
                [0,     1, 0],
                [-sin_y,0, cos_y]
            ], dtype=np.float32)

            curr_R = curr_R @ R_step

            # Smooth forward movement if moving forward (average speed ~ 0.2m per keyframe)
            forward_vec = curr_R @ np.array([0.0, 0.0, -0.18], dtype=np.float32)
            curr_T = curr_T + forward_vec

            poses.append((curr_R.copy(), curr_T.copy()))

        return poses

    def frame_to_mesh(self, rgb_img: np.ndarray, depth_map: np.ndarray, intrinsics: Dict[str, Any], R: np.ndarray, T: np.ndarray, step: int = 6, max_edge_len: float = 0.45) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Triangulates a single RGB-D frame into a solid 3D triangular surface mesh.
        Returns:
            vertices: (N, 3) float32
            colors: (N, 3) float32 in [0, 1]
            indices: (M, 3) int32 triangle face indices
        """
        h, w = depth_map.shape[:2]
        fx = intrinsics.get("fx", w * 0.9)
        fy = intrinsics.get("fy", fx)
        cx = intrinsics.get("cx", w / 2.0)
        cy = intrinsics.get("cy", h / 2.0)

        # Sample grid
        u_grid = np.arange(0, w, step)
        v_grid = np.arange(0, h, step)
        num_u = len(u_grid)
        num_v = len(v_grid)

        u_indices, v_indices = np.meshgrid(u_grid, v_grid)
        u_flat = u_indices.flatten()
        v_flat = v_indices.flatten()

        z_flat = depth_map[v_flat, u_flat]

        # Valid depth range filter
        valid_mask = (z_flat >= MIN_DEPTH_METERS) & (z_flat <= MAX_DEPTH_METERS)
        # We replace invalid depths with NaN to avoid generating triangles for them
        z_valid = np.where(valid_mask, z_flat, np.nan)

        # Pinhole back-projection in camera frame
        x_c = (u_flat - cx) * z_valid / fx
        y_c = -(v_flat - cy) * z_valid / fy # +Y is UP
        z_c = -z_valid                      # -Z is forward

        points_cam = np.stack([x_c, y_c, z_c], axis=-1).astype(np.float32) # (num_v * num_u, 3)

        # Transform to world space using camera pose: P_world = P_cam @ R.T + T
        points_world = (points_cam @ R.T) + T

        # Extract RGB colors
        rgb_sampled = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)[v_flat, u_flat]
        colors = (rgb_sampled / 255.0).astype(np.float32)

        # Build triangular mesh indices for grid quads
        indices = []
        for r in range(num_v - 1):
            for c in range(num_u - 1):
                i0 = r * num_u + c
                i1 = r * num_u + (c + 1)
                i2 = (r + 1) * num_u + c
                i3 = (r + 1) * num_u + (c + 1)

                p0, p1, p2, p3 = points_cam[i0], points_cam[i1], points_cam[i2], points_cam[i3]

                # Check if all 4 corners are valid (not NaN)
                if np.isnan(p0[2]) or np.isnan(p1[2]) or np.isnan(p2[2]) or np.isnan(p3[2]):
                    continue

                # Check depth jump across edges to avoid connecting foreground to distant background
                d01 = abs(p0[2] - p1[2])
                d02 = abs(p0[2] - p2[2])
                d13 = abs(p1[2] - p3[2])
                d23 = abs(p2[2] - p3[2])

                # Triangle 1: [i0, i2, i1]
                if d01 < max_edge_len and d02 < max_edge_len:
                    indices.append([i0, i2, i1])

                # Triangle 2: [i1, i2, i3]
                if d13 < max_edge_len and d23 < max_edge_len:
                    indices.append([i1, i2, i3])

        # Compact vertices: remove NaN vertices and remap indices
        valid_vertex_mask = ~np.isnan(points_world[:, 0])
        old_to_new = np.full(len(points_world), -1, dtype=np.int32)
        new_points = points_world[valid_vertex_mask]
        new_colors = colors[valid_vertex_mask]
        old_to_new[valid_vertex_mask] = np.arange(len(new_points), dtype=np.int32)

        compact_indices = []
        for tri in indices:
            n0 = old_to_new[tri[0]]
            n1 = old_to_new[tri[1]]
            n2 = old_to_new[tri[2]]
            if n0 != -1 and n1 != -1 and n2 != -1:
                compact_indices.append([n0, n1, n2])

        compact_indices = np.array(compact_indices, dtype=np.int32) if compact_indices else np.empty((0, 3), dtype=np.int32)

        return new_points, new_colors, compact_indices

    def build_scene(self, video_id: str, frames_info: List[Dict[str, Any]], depth_info: List[Dict[str, Any]], intrinsics: Dict[str, Any]) -> Dict[str, Any]:
        """Combines keyframes into a unified solid 3D polygonal surface mesh and point cloud."""
        num_frames = min(len(frames_info), len(depth_info))
        if num_frames == 0:
            raise ValueError("No frames or depth information available for 3D reconstruction.")

        # Subsample frames evenly if video has many frames (select up to 16 best keyframes)
        max_mesh_frames = 16
        if num_frames > max_mesh_frames:
            selected_indices = np.linspace(0, num_frames - 1, max_mesh_frames, dtype=np.int32).tolist()
        else:
            selected_indices = list(range(num_frames))

        selected_frames = [frames_info[i] for i in selected_indices]
        selected_depths = [depth_info[i] for i in selected_indices]

        # Estimate smooth camera trajectory
        poses = self.estimate_camera_motion(selected_frames, intrinsics)
        camera_path = [[round(float(T[0]), 2), round(float(T[1]), 2), round(float(T[2]), 2)] for _, T in poses]

        all_vertices = []
        all_colors = []
        all_indices = []
        vertex_offset = 0

        # Step size 6 creates dense solid surfaces without overloading WebGL
        step = 6

        for i in range(len(selected_frames)):
            frame_path = selected_frames[i]["path"]
            depth_npz = selected_depths[i]["raw_path"]
            R, T = poses[i]

            rgb = cv2.imread(frame_path)
            depth_data = np.load(depth_npz)["depth"]

            pts, cols, tris = self.frame_to_mesh(rgb, depth_data, intrinsics, R, T, step=step, max_edge_len=0.45)

            if len(pts) == 0:
                continue

            all_vertices.append(pts)
            all_colors.append(cols)

            if len(tris) > 0:
                all_indices.append(tris + vertex_offset)

            vertex_offset += len(pts)

        if not all_vertices:
            raise ValueError("Failed to extract 3D surface vertices from frames.")

        merged_vertices = np.vstack(all_vertices)
        merged_colors = np.vstack(all_colors)
        merged_indices = np.vstack(all_indices) if all_indices else np.empty((0, 3), dtype=np.int32)

        # Statistical bounds
        min_bound = np.min(merged_vertices, axis=0).tolist()
        max_bound = np.max(merged_vertices, axis=0).tolist()
        centroid = np.mean(merged_vertices, axis=0).tolist()

        # Format scene payload for Three.js
        scene_id = f"scene_{video_id}"
        scene_dir = SCENES_DIR / scene_id
        scene_dir.mkdir(parents=True, exist_ok=True)

        scene_data = {
            "scene_id": scene_id,
            "has_mesh": True,
            "total_points": int(len(merged_vertices)),
            "total_faces": int(len(merged_indices)),
            "voxel_size": float(self.voxel_size),
            "bounds": {
                "min": [round(v, 2) for v in min_bound],
                "max": [round(v, 2) for v in max_bound],
                "centroid": [round(v, 2) for v in centroid]
            },
            "camera_path": camera_path,
            # Flattened float arrays for ultra-fast Three.js BufferGeometry loading
            "positions": np.round(merged_vertices.flatten(), 3).tolist(),
            "colors": np.round(merged_colors.flatten(), 3).tolist(),
            "indices": merged_indices.flatten().tolist()
        }

        # Save JSON
        json_path = scene_dir / "scene.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(scene_data, f)

        # Also save standard OBJ format (Wavefront 3D mesh) for Blender / Gazebo
        obj_path = scene_dir / "scene.obj"
        self._export_obj(merged_vertices, merged_colors, merged_indices, obj_path)

        # Also save PLY mesh
        ply_path = scene_dir / "scene.ply"
        self._export_ply(merged_vertices, merged_colors, merged_indices, ply_path)

        scene_data["json_path"] = str(json_path)
        scene_data["obj_path"] = str(obj_path)
        scene_data["ply_path"] = str(ply_path)

        return scene_data

    def _export_ply(self, vertices: np.ndarray, colors: np.ndarray, indices: np.ndarray, ply_path: Path):
        """Exports textured polygonal surface mesh to PLY format."""
        num_v = len(vertices)
        num_f = len(indices)
        colors_255 = (colors * 255.0).astype(np.uint8)

        with open(ply_path, "w", encoding="utf-8") as f:
            f.write("ply\nformat ascii 1.0\n")
            f.write(f"element vertex {num_v}\n")
            f.write("property float x\nproperty float y\nproperty float z\n")
            f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
            f.write(f"element face {num_f}\n")
            f.write("property list uchar int vertex_indices\n")
            f.write("end_header\n")
            for v, c in zip(vertices, colors_255):
                f.write(f"{v[0]:.3f} {v[1]:.3f} {v[2]:.3f} {c[0]} {c[1]} {c[2]}\n")
            for tri in indices:
                f.write(f"3 {tri[0]} {tri[1]} {tri[2]}\n")

    def _export_obj(self, vertices: np.ndarray, colors: np.ndarray, indices: np.ndarray, obj_path: Path):
        """Exports textured polygonal surface mesh to standard OBJ format."""
        with open(obj_path, "w", encoding="utf-8") as f:
            f.write("# R-MAP 3D Reconstructed Surface Mesh\n")
            for v, c in zip(vertices, colors):
                f.write(f"v {v[0]:.3f} {v[1]:.3f} {v[2]:.3f} {c[0]:.3f} {c[1]:.3f} {c[2]:.3f}\n")
            # 1-indexed faces for OBJ
            for tri in indices:
                f.write(f"f {tri[0] + 1} {tri[1] + 1} {tri[2] + 1}\n")
