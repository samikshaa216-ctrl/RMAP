import cv2
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple

from backend.config import (
    SCENES_DIR,
    VOXEL_SIZE,
    MIN_DEPTH_METERS,
    MAX_DEPTH_METERS
)


class Reconstructor3D:
    """
    R-MAP 3D reconstruction pipeline.

    Offline pipeline:

        RGB keyframes
            ↓
        Visual feature matching
            ↓
        Essential matrix
            ↓
        Camera pose estimation
            ↓
        Depth Anything depth
            ↓
        RGB-D back projection
            ↓
        Registered 3D point cloud
            ↓
        Three.js / OBJ / PLY

    IMPORTANT:
        Monocular video does not provide absolute metric scale.
        The offline reconstruction therefore uses relative scale.

        Live mode will later improve this using:
            LiDAR + IMU + wheel odometry + camera.
    """

    def __init__(self, voxel_size: float = VOXEL_SIZE):
        self.voxel_size = voxel_size

    # ============================================================
    # CAMERA MOTION ESTIMATION
    # ============================================================

    def estimate_camera_motion(
        self,
        frames_info: List[Dict[str, Any]],
        intrinsics: Dict[str, Any]
    ) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Estimate camera poses using visual feature matching.

        Returns list of (R, T) where:
          R = rotation matrix (camera-to-world) as 3×3 float32
          T = camera position in world coordinates as (3,) float32

        The translation scale is estimated by triangulating matched
        feature points and using the median baseline from the
        first-to-current keyframe distance.

        We do NOT use a fixed 0.08m per frame — that causes duplication.
        """
        num_frames = len(frames_info)
        if num_frames == 0:
            return []

        poses = []
        # Initial pose: identity rotation, eye-level position
        world_R = np.eye(3, dtype=np.float64)
        world_T = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        poses.append((world_R.copy().astype(np.float32), world_T.copy().astype(np.float32)))

        fx = float(intrinsics.get("fx", 500.0))
        fy = float(intrinsics.get("fy", fx))
        cx_hint = intrinsics.get("cx", None)
        cy_hint = intrinsics.get("cy", None)

        orb = cv2.ORB_create(nfeatures=2500, scaleFactor=1.2, nlevels=8, fastThreshold=15)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        # Sliding window: always match against the previous frame
        prev_img  = None
        prev_kp   = None
        prev_desc = None

        for i in range(num_frames):
            curr_path = frames_info[i]["path"]
            curr_img  = cv2.imread(curr_path, cv2.IMREAD_GRAYSCALE)
            if curr_img is None:
                poses.append((world_R.copy().astype(np.float32), world_T.copy().astype(np.float32)))
                continue

            h, w = curr_img.shape[:2]
            actual_cx = float(cx_hint) if cx_hint is not None else w / 2.0
            actual_cy = float(cy_hint) if cy_hint is not None else h / 2.0
            K = np.array([[fx, 0.0, actual_cx], [0.0, fy, actual_cy], [0.0, 0.0, 1.0]], dtype=np.float64)

            curr_kp, curr_desc = orb.detectAndCompute(curr_img, None)

            if i == 0:
                prev_img  = curr_img
                prev_kp   = curr_kp
                prev_desc = curr_desc
                continue

            # ── need at least descriptors on both sides ──
            if prev_desc is None or curr_desc is None or len(prev_kp) < 20 or len(curr_kp) < 20:
                poses.append((world_R.copy().astype(np.float32), world_T.copy().astype(np.float32)))
                prev_img = curr_img; prev_kp = curr_kp; prev_desc = curr_desc
                continue

            try:
                matches = matcher.knnMatch(prev_desc, curr_desc, k=2)
            except cv2.error:
                poses.append((world_R.copy().astype(np.float32), world_T.copy().astype(np.float32)))
                prev_img = curr_img; prev_kp = curr_kp; prev_desc = curr_desc
                continue

            good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]

            if len(good) < 12:
                poses.append((world_R.copy().astype(np.float32), world_T.copy().astype(np.float32)))
                prev_img = curr_img; prev_kp = curr_kp; prev_desc = curr_desc
                continue

            pts_prev = np.float32([prev_kp[m.queryIdx].pt for m in good])
            pts_curr = np.float32([curr_kp[m.trainIdx].pt for m in good])

            try:
                E, mask = cv2.findEssentialMat(pts_prev, pts_curr, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
                if E is None:
                    raise ValueError("E is None")
                inliers, R_rel, t_rel, pose_mask = cv2.recoverPose(E, pts_prev, pts_curr, K)
            except Exception:
                poses.append((world_R.copy().astype(np.float32), world_T.copy().astype(np.float32)))
                prev_img = curr_img; prev_kp = curr_kp; prev_desc = curr_desc
                continue

            if inliers < 10:
                poses.append((world_R.copy().astype(np.float32), world_T.copy().astype(np.float32)))
                prev_img = curr_img; prev_kp = curr_kp; prev_desc = curr_desc
                continue

            R_rel = R_rel.astype(np.float64)
            t_rel = t_rel.reshape(3).astype(np.float64)

            # ── Triangulate to estimate scale ──────────────────────
            # P1 = K [I | 0]  P2 = K [R_rel | t_rel]
            P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
            P2 = K @ np.hstack([R_rel, t_rel.reshape(3, 1)])

            if mask is not None:
                inlier_mask = mask.ravel().astype(bool)
                pts_p = pts_prev[inlier_mask].T   # (2, N)
                pts_c = pts_curr[inlier_mask].T
            else:
                pts_p = pts_prev.T
                pts_c = pts_curr.T

            try:
                pts4d = cv2.triangulatePoints(P1, P2, pts_p, pts_c)
                pts3d = (pts4d[:3] / pts4d[3]).T  # (N, 3) in frame-1 camera coords
                # Keep points in front of both cameras
                valid_z = (pts3d[:, 2] > 0.1) & (pts3d[:, 2] < 100.0)
                pts3d = pts3d[valid_z]
            except Exception:
                pts3d = np.zeros((0, 3))

            # Scale = median z of triangulated points / 1.0
            # (we want world units where ~typical room depth is 2–5 m)
            if len(pts3d) >= 8:
                median_depth = float(np.median(pts3d[:, 2]))
                # We want the median depth to be ~2.0 world units (arbitrary but consistent)
                scale = 2.0 / median_depth if median_depth > 0.01 else 0.1
                scale = np.clip(scale, 0.01, 5.0)
            else:
                # Fallback: small conservative step
                scale = 0.15

            t_rel_scaled = t_rel * scale

            # ── Accumulate world pose ───────────────────────────────
            # COLMAP convention: R_rel rotates from prev→curr camera frame
            # Our world_R is camera-to-world, world_T is camera position
            world_T = world_T + world_R @ t_rel_scaled
            world_R = world_R @ R_rel.T   # update rotation

            poses.append((world_R.copy().astype(np.float32), world_T.copy().astype(np.float32)))

            prev_img  = curr_img
            prev_kp   = curr_kp
            prev_desc = curr_desc

        return poses


    # ============================================================
    # RGB-D FRAME → POINT CLOUD
    # ============================================================

    def frame_to_points(
        self,
        rgb_img: np.ndarray,
        depth_map: np.ndarray,
        intrinsics: Dict[str, Any],
        R: np.ndarray,
        T: np.ndarray,
        step: int = 6,
        depth_scale: float = 1.0,
        depth_shift: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert one RGB-D frame into a 3D point cloud in world coordinates.

        depth_scale and depth_shift allow correcting monocular relative depth:
            d_metric = depth_scale * d_relative + depth_shift

        R is camera-to-world rotation (3×3).
        T is camera position in world coordinates (3,).

        Back-projection:
            P_cam = [(u-cx)/fx*d, (v-cy)/fy*d, d]  (standard Z-forward)
            P_world = R @ P_cam + T
        """
        if rgb_img is None:
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)

        h, w = depth_map.shape[:2]

        fx = float(intrinsics.get("fx", w * 0.9))
        fy = float(intrinsics.get("fy", fx))
        cx = float(intrinsics.get("cx", w / 2.0))
        cy = float(intrinsics.get("cy", h / 2.0))

        v_grid, u_grid = np.mgrid[0:h:step, 0:w:step]
        u = u_grid.astype(np.float32)
        v = v_grid.astype(np.float32)
        z_raw = depth_map[::step, ::step].astype(np.float32)

        # Apply scale/shift
        z = depth_scale * z_raw + depth_shift

        valid = np.isfinite(z) & (z >= MIN_DEPTH_METERS) & (z <= MAX_DEPTH_METERS)
        if not np.any(valid):
            return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.float32)

        u = u[valid]; v = v[valid]; z = z[valid]

        # Back-project to camera coordinates (standard Z-forward)
        xc = (u - cx) * z / fx
        yc = (v - cy) * z / fy
        zc = z

        pts_cam = np.stack([xc, yc, zc], axis=-1).astype(np.float32)  # (N, 3)

        # Camera → world:  P_world = R @ P_cam + T
        pts_world = (pts_cam @ R.T.astype(np.float32)) + T.astype(np.float32)

        # Colors
        rgb = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
        colors = rgb[v.astype(np.int32), u.astype(np.int32)].astype(np.float32) / 255.0

        return pts_world, colors

    # ============================================================
    # BUILD COMPLETE SCENE
    # ============================================================

    def build_scene(
        self,
        video_id: str,
        frames_info: List[Dict[str, Any]],
        depth_info: List[Dict[str, Any]],
        intrinsics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Build a unified 3D point cloud from registered RGB-D frames.

        First milestone:
            stable spatial point cloud.

        Mesh generation is intentionally disabled here until the
        point cloud is verified to be spatially coherent.
        """

        num_frames = min(
            len(frames_info),
            len(depth_info)
        )

        if num_frames == 0:

            raise ValueError(
                "No frames or depth information available "
                "for 3D reconstruction."
            )

        # --------------------------------------------------------
        # Select keyframes
        # --------------------------------------------------------

        max_keyframes = 40

        if num_frames > max_keyframes:

            selected_indices = (
                np.linspace(
                    0,
                    num_frames - 1,
                    max_keyframes,
                    dtype=np.int32
                )
                .tolist()
            )

        else:

            selected_indices = list(
                range(num_frames)
            )

        selected_frames = [
            frames_info[i]
            for i in selected_indices
        ]

        selected_depths = [
            depth_info[i]
            for i in selected_indices
        ]

        print(
            f"[R-MAP] Selected "
            f"{len(selected_frames)} keyframes "
            f"for reconstruction."
        )

        # --------------------------------------------------------
        # Estimate camera trajectory
        # --------------------------------------------------------

        print(
            "[R-MAP] Estimating camera motion..."
        )

        poses = self.estimate_camera_motion(
            selected_frames,
            intrinsics
        )

        camera_path = []

        for _, T in poses:

            camera_path.append(
                [
                    round(
                        float(T[0]),
                        3
                    ),
                    round(
                        float(T[1]),
                        3
                    ),
                    round(
                        float(T[2]),
                        3
                    )
                ]
            )

        # --------------------------------------------------------
        # Accumulate point cloud
        # --------------------------------------------------------

        all_vertices = []
        all_colors = []

        step = 6

        for i in range(
            len(selected_frames)
        ):

            frame_path = (
                selected_frames[i]["path"]
            )

            depth_path = (
                selected_depths[i]["raw_path"]
            )

            R, T = poses[i]

            rgb = cv2.imread(
                frame_path
            )

            if rgb is None:

                print(
                    f"[R-MAP] WARNING: "
                    f"Could not read frame "
                    f"{frame_path}"
                )

                continue

            try:

                depth_data = np.load(
                    depth_path
                )["depth"]

            except Exception as e:

                print(
                    f"[R-MAP] WARNING: "
                    f"Could not read depth "
                    f"{depth_path}: {e}"
                )

                continue

            pts, cols = self.frame_to_points(
                rgb,
                depth_data,
                intrinsics,
                R,
                T,
                step=step
            )

            if len(pts) == 0:
                continue

            all_vertices.append(
                pts
            )

            all_colors.append(
                cols
            )

            print(
                f"[R-MAP] Frame "
                f"{i + 1}/"
                f"{len(selected_frames)}: "
                f"{len(pts)} points"
            )

        if not all_vertices:
            raise ValueError("Failed to extract 3D points from frames.")

        # ── Merge ───────────────────────────────────────────────────
        merged_vertices = np.vstack(all_vertices).astype(np.float32)
        merged_colors   = np.vstack(all_colors).astype(np.float32)

        # ── Remove non-finite ───────────────────────────────────────
        finite_mask = np.isfinite(merged_vertices).all(axis=1)
        merged_vertices = merged_vertices[finite_mask]
        merged_colors   = merged_colors[finite_mask]

        # ── Voxel downsample ────────────────────────────────────────
        from backend.pipeline.colmap_reconstructor import _voxel_down, _remove_outliers
        merged = np.concatenate([merged_vertices, merged_colors], axis=1)
        merged = _voxel_down(merged, self.voxel_size)
        merged = _remove_outliers(merged, cell_size=0.2, min_pts=4)
        merged_vertices = merged[:, :3]
        merged_colors   = merged[:, 3:6]

        # ── Percentile clip ─────────────────────────────────────────
        if len(merged_vertices) > 100:
            lower = np.percentile(merged_vertices, 1, axis=0)
            upper = np.percentile(merged_vertices, 99, axis=0)
            ok = ((merged_vertices >= lower) & (merged_vertices <= upper)).all(axis=1)
            merged_vertices = merged_vertices[ok]
            merged_colors   = merged_colors[ok]

        # ── Normalize to [-4, 4] world units ───────────────────────
        if len(merged_vertices) > 0:
            cen = np.median(merged_vertices, axis=0)
            xc  = merged_vertices - cen
            d90 = np.percentile(np.linalg.norm(xc, axis=1), 90)
            scale = 4.0 / d90 if d90 > 0.01 else 1.0
            merged_vertices = xc * scale
            camera_path = [
                [(T.astype(np.float64) - cen)[j] * scale for j in range(3)]
                for _, T in poses
            ]
        else:
            camera_path = [[T[0], T[1], T[2]] for _, T in poses]

        # ── Final statistics ───────────────────────────────────────

        min_bound = np.min(
            merged_vertices,
            axis=0
        ).tolist()

        max_bound = np.max(
            merged_vertices,
            axis=0
        ).tolist()

        centroid = np.mean(
            merged_vertices,
            axis=0
        ).tolist()

        print(
            "[R-MAP] Reconstruction complete."
        )

        print(
            f"[R-MAP] Points: "
            f"{len(merged_vertices)}"
        )

        print(
            f"[R-MAP] Bounds: "
            f"{min_bound} → {max_bound}"
        )

        # --------------------------------------------------------
        # Scene directory
        # --------------------------------------------------------

        scene_id = (
            f"scene_{video_id}"
        )

        scene_dir = (
            SCENES_DIR
            / scene_id
        )

        scene_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        # --------------------------------------------------------
        # NO TRIANGLES YET
        # --------------------------------------------------------
        #
        # This is intentional.
        #
        # We want to verify the registered point cloud before
        # attempting surface reconstruction.
        # --------------------------------------------------------

        merged_indices = np.empty(
            (0, 3),
            dtype=np.int32
        )

        # --------------------------------------------------------
        # Scene JSON
        # --------------------------------------------------------

        scene_data = {

            "scene_id": scene_id,

            "has_mesh": False,

            "representation": "point_cloud",

            "reconstruction_method": "ORB_fallback",

            "total_points": int(len(merged_vertices)),

            "total_faces": 0,

            "voxel_size": float(self.voxel_size),

            "bounds": {

                "min": [
                    round(
                        float(v),
                        3
                    )
                    for v in min_bound
                ],

                "max": [
                    round(
                        float(v),
                        3
                    )
                    for v in max_bound
                ],

                "centroid": [
                    round(
                        float(v),
                        3
                    )
                    for v in centroid
                ]
            },

            "camera_path": camera_path,

            # Three.js BufferGeometry
            "positions": (
                np.round(
                    merged_vertices.flatten(),
                    4
                ).tolist()
            ),

            "colors": (
                np.round(
                    merged_colors.flatten(),
                    4
                ).tolist()
            ),

            "indices": []
        }

        # --------------------------------------------------------
        # Save JSON
        # --------------------------------------------------------

        json_path = (
            scene_dir
            / "scene.json"
        )

        with open(
            json_path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                scene_data,
                f
            )

        # --------------------------------------------------------
        # Save PLY
        # --------------------------------------------------------

        ply_path = (
            scene_dir
            / "scene.ply"
        )

        self._export_ply(
            merged_vertices,
            merged_colors,
            merged_indices,
            ply_path
        )

        # --------------------------------------------------------
        # Save OBJ
        # --------------------------------------------------------

        obj_path = (
            scene_dir
            / "scene.obj"
        )

        self._export_obj(
            merged_vertices,
            merged_colors,
            merged_indices,
            obj_path
        )

        # --------------------------------------------------------
        # Add paths to response
        # --------------------------------------------------------

        scene_data["json_path"] = (
            str(json_path)
        )

        scene_data["obj_path"] = (
            str(obj_path)
        )

        scene_data["ply_path"] = (
            str(ply_path)
        )

        return scene_data

    # ============================================================
    # PLY EXPORT
    # ============================================================

    def _export_ply(
        self,
        vertices: np.ndarray,
        colors: np.ndarray,
        indices: np.ndarray,
        ply_path: Path
    ):
        """
        Export point cloud / mesh to PLY.

        At this stage indices are empty, so this produces a valid
        coloured point-cloud PLY.
        """

        num_vertices = len(
            vertices
        )

        num_faces = len(
            indices
        )

        colors_255 = np.clip(
            colors * 255.0,
            0,
            255
        ).astype(
            np.uint8
        )

        with open(
            ply_path,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                "ply\n"
            )

            f.write(
                "format ascii 1.0\n"
            )

            f.write(
                f"element vertex "
                f"{num_vertices}\n"
            )

            f.write(
                "property float x\n"
            )

            f.write(
                "property float y\n"
            )

            f.write(
                "property float z\n"
            )

            f.write(
                "property uchar red\n"
            )

            f.write(
                "property uchar green\n"
            )

            f.write(
                "property uchar blue\n"
            )

            f.write(
                f"element face "
                f"{num_faces}\n"
            )

            f.write(
                "property list uchar int vertex_indices\n"
            )

            f.write(
                "end_header\n"
            )

            for vertex, color in zip(
                vertices,
                colors_255
            ):

                f.write(
                    f"{vertex[0]:.4f} "
                    f"{vertex[1]:.4f} "
                    f"{vertex[2]:.4f} "
                    f"{color[0]} "
                    f"{color[1]} "
                    f"{color[2]}\n"
                )

            for tri in indices:

                f.write(
                    f"3 "
                    f"{tri[0]} "
                    f"{tri[1]} "
                    f"{tri[2]}\n"
                )

    # ============================================================
    # OBJ EXPORT
    # ============================================================

    def _export_obj(
        self,
        vertices: np.ndarray,
        colors: np.ndarray,
        indices: np.ndarray,
        obj_path: Path
    ):
        """
        Export coloured point cloud / mesh to OBJ.
        """

        with open(
            obj_path,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                "# R-MAP 3D Reconstruction\n"
            )

            f.write(
                "# Offline monocular reconstruction\n"
            )

            for vertex, color in zip(
                vertices,
                colors
            ):

                f.write(
                    f"v "
                    f"{vertex[0]:.4f} "
                    f"{vertex[1]:.4f} "
                    f"{vertex[2]:.4f} "
                    f"{color[0]:.4f} "
                    f"{color[1]:.4f} "
                    f"{color[2]:.4f}\n"
                )

            # OBJ faces are 1-indexed.
            for tri in indices:

                f.write(
                    f"f "
                    f"{tri[0] + 1} "
                    f"{tri[1] + 1} "
                    f"{tri[2] + 1}\n"
                )