import cv2
import json
import time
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

        Returns:
            List of (R, T)

            R = camera-to-world rotation
            T = camera position in world coordinates

        Unlike the old implementation, this DOES NOT assume:
            "camera moves forward 0.18 m every frame."

        Instead, camera motion is estimated from visual features.

        NOTE:
            Translation scale is ambiguous for monocular video.
            We normalize the translation direction and use a small
            relative step for the offline MVP.
        """

        num_frames = len(frames_info)

        if num_frames == 0:
            return []

        poses = []

        # --------------------------------------------------------
        # Initial camera pose
        # --------------------------------------------------------

        world_R = np.eye(3, dtype=np.float32)

        # Keep the original eye-level convention used by R-MAP.
        world_T = np.array(
            [0.0, 1.6, 0.0],
            dtype=np.float32
        )

        poses.append(
            (
                world_R.copy(),
                world_T.copy()
            )
        )

        # --------------------------------------------------------
        # Camera intrinsics
        # --------------------------------------------------------

        fx = float(intrinsics.get("fx", 500.0))
        fy = float(intrinsics.get("fy", fx))

        # These defaults are intentionally image-independent here.
        # Actual image dimensions are used below when possible.
        cx = intrinsics.get("cx", None)
        cy = intrinsics.get("cy", None)

        # --------------------------------------------------------
        # ORB feature detector
        # --------------------------------------------------------

        orb = cv2.ORB_create(
            nfeatures=2500,
            scaleFactor=1.2,
            nlevels=8,
            fastThreshold=15
        )

        matcher = cv2.BFMatcher(
            cv2.NORM_HAMMING
        )

        previous_keypoints = None
        previous_descriptors = None

        # --------------------------------------------------------
        # Process consecutive frames
        # --------------------------------------------------------

        for i in range(1, num_frames):

            previous_path = frames_info[i - 1]["path"]
            current_path = frames_info[i]["path"]

            previous_img = cv2.imread(
                previous_path,
                cv2.IMREAD_GRAYSCALE
            )

            current_img = cv2.imread(
                current_path,
                cv2.IMREAD_GRAYSCALE
            )

            # ----------------------------------------------------
            # Invalid images
            # ----------------------------------------------------

            if previous_img is None or current_img is None:

                poses.append(
                    (
                        world_R.copy(),
                        world_T.copy()
                    )
                )

                continue

            # ----------------------------------------------------
            # Camera matrix
            # ----------------------------------------------------

            h, w = current_img.shape[:2]

            actual_cx = (
                float(cx)
                if cx is not None
                else w / 2.0
            )

            actual_cy = (
                float(cy)
                if cy is not None
                else h / 2.0
            )

            K = np.array(
                [
                    [fx, 0.0, actual_cx],
                    [0.0, fy, actual_cy],
                    [0.0, 0.0, 1.0]
                ],
                dtype=np.float64
            )

            # ----------------------------------------------------
            # Detect ORB features
            # ----------------------------------------------------

            kp_prev, des_prev = orb.detectAndCompute(
                previous_img,
                None
            )

            kp_curr, des_curr = orb.detectAndCompute(
                current_img,
                None
            )

            if (
                des_prev is None
                or des_curr is None
                or len(kp_prev) < 20
                or len(kp_curr) < 20
            ):

                poses.append(
                    (
                        world_R.copy(),
                        world_T.copy()
                    )
                )

                continue

            # ----------------------------------------------------
            # Feature matching
            # ----------------------------------------------------

            try:
                matches = matcher.knnMatch(
                    des_prev,
                    des_curr,
                    k=2
                )
            except cv2.error:
                poses.append(
                    (
                        world_R.copy(),
                        world_T.copy()
                    )
                )
                continue

            good_matches = []

            for pair in matches:

                if len(pair) < 2:
                    continue

                m, n = pair

                # Lowe ratio test
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

            # Need enough correspondences for geometry.
            if len(good_matches) < 12:

                poses.append(
                    (
                        world_R.copy(),
                        world_T.copy()
                    )
                )

                continue

            # ----------------------------------------------------
            # Matched image coordinates
            # ----------------------------------------------------

            pts_prev = np.float32(
                [
                    kp_prev[m.queryIdx].pt
                    for m in good_matches
                ]
            )

            pts_curr = np.float32(
                [
                    kp_curr[m.trainIdx].pt
                    for m in good_matches
                ]
            )

            # ----------------------------------------------------
            # Essential matrix
            # ----------------------------------------------------

            try:

                E, mask = cv2.findEssentialMat(
                    pts_prev,
                    pts_curr,
                    K,
                    method=cv2.RANSAC,
                    prob=0.999,
                    threshold=1.0
                )

            except cv2.error:

                poses.append(
                    (
                        world_R.copy(),
                        world_T.copy()
                    )
                )

                continue

            if E is None:

                poses.append(
                    (
                        world_R.copy(),
                        world_T.copy()
                    )
                )

                continue

            # ----------------------------------------------------
            # Recover relative camera motion
            # ----------------------------------------------------

            try:

                inliers, R_rel, t_rel, pose_mask = cv2.recoverPose(
                    E,
                    pts_prev,
                    pts_curr,
                    K
                )

            except cv2.error:

                poses.append(
                    (
                        world_R.copy(),
                        world_T.copy()
                    )
                )

                continue

            if inliers < 12:

                poses.append(
                    (
                        world_R.copy(),
                        world_T.copy()
                    )
                )

                continue

            R_rel = R_rel.astype(
                np.float32
            )

            t_rel = t_rel.reshape(
                3
            ).astype(
                np.float32
            )

            # ----------------------------------------------------
            # Monocular translation
            # ----------------------------------------------------
            #
            # recoverPose gives translation direction only.
            # Absolute distance cannot be recovered from a single
            # monocular camera without an external scale source.
            #
            # We therefore normalize the translation direction.
            # ----------------------------------------------------

            translation_norm = np.linalg.norm(
                t_rel
            )

            if translation_norm > 1e-6:

                t_rel = (
                    t_rel
                    / translation_norm
                )

                # Conservative relative movement.
                translation_scale = 0.08

                t_rel *= translation_scale

            else:

                t_rel[:] = 0.0

            # ----------------------------------------------------
            # Convert relative pose to world pose
            # ----------------------------------------------------
            #
            # OpenCV recoverPose describes:
            #
            #       X_current =
            #           R_rel * X_previous + t_rel
            #
            # Our stored R is camera-to-world.
            #
            # Therefore:
            #
            #       R_world_current =
            #           R_world_previous * R_rel.T
            #
            # and camera position is updated accordingly.
            # ----------------------------------------------------

            R_previous = world_R.copy()

            world_R = (
                R_previous
                @ R_rel.T
            )

            world_T = (
                world_T
                - R_previous
                @ R_rel.T
                @ t_rel
            )

            poses.append(
                (
                    world_R.copy(),
                    world_T.copy()
                )
            )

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
        step: int = 6
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert one RGB-D frame into a 3D point cloud.

        Returns:

            points:
                (N, 3) float32

            colors:
                (N, 3) float32 in [0, 1]

        We deliberately create POINTS first instead of connecting
        neighbouring pixels into triangles.

        This prevents bad monocular depth estimates from creating
        giant stretched triangles across the scene.
        """

        if rgb_img is None:
            return (
                np.empty(
                    (0, 3),
                    dtype=np.float32
                ),
                np.empty(
                    (0, 3),
                    dtype=np.float32
                )
            )

        h, w = depth_map.shape[:2]

        # --------------------------------------------------------
        # Camera intrinsics
        # --------------------------------------------------------

        fx = float(
            intrinsics.get(
                "fx",
                w * 0.9
            )
        )

        fy = float(
            intrinsics.get(
                "fy",
                fx
            )
        )

        cx = float(
            intrinsics.get(
                "cx",
                w / 2.0
            )
        )

        cy = float(
            intrinsics.get(
                "cy",
                h / 2.0
            )
        )

        # --------------------------------------------------------
        # Downsample image
        # --------------------------------------------------------

        v_grid, u_grid = np.mgrid[
            0:h:step,
            0:w:step
        ]

        u = u_grid.astype(
            np.float32
        )

        v = v_grid.astype(
            np.float32
        )

        z = depth_map[
            ::step,
            ::step
        ].astype(
            np.float32
        )

        # --------------------------------------------------------
        # Valid depth
        # --------------------------------------------------------

        valid = np.isfinite(z)

        valid &= (
            z >= MIN_DEPTH_METERS
        )

        valid &= (
            z <= MAX_DEPTH_METERS
        )

        if not np.any(valid):

            return (
                np.empty(
                    (0, 3),
                    dtype=np.float32
                ),
                np.empty(
                    (0, 3),
                    dtype=np.float32
                )
            )

        u = u[valid]
        v = v[valid]
        z = z[valid]

        # --------------------------------------------------------
        # Back-project pixels to camera coordinates
        # --------------------------------------------------------

        x = (
            (u - cx)
            * z
            / fx
        )

        y = (
            -(v - cy)
            * z
            / fy
        )

        # R-MAP uses -Z as forward.
        z_camera = -z

        points_camera = np.column_stack(
            [
                x,
                y,
                z_camera
            ]
        ).astype(
            np.float32
        )

        # --------------------------------------------------------
        # Camera → world
        # --------------------------------------------------------

        points_world = (
            points_camera
            @ R.T
        ) + T

        # --------------------------------------------------------
        # RGB colors
        # --------------------------------------------------------

        rgb = cv2.cvtColor(
            rgb_img,
            cv2.COLOR_BGR2RGB
        )

        pixel_u = u.astype(
            np.int32
        )

        pixel_v = v.astype(
            np.int32
        )

        colors = rgb[
            pixel_v,
            pixel_u
        ].astype(
            np.float32
        ) / 255.0

        return (
            points_world,
            colors
        )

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

            raise ValueError(
                "Failed to extract 3D points "
                "from frames."
            )

        # --------------------------------------------------------
        # Merge point cloud
        # --------------------------------------------------------

        merged_vertices = np.vstack(
            all_vertices
        ).astype(
            np.float32
        )

        merged_colors = np.vstack(
            all_colors
        ).astype(
            np.float32
        )

        # --------------------------------------------------------
        # Remove non-finite points
        # --------------------------------------------------------

        finite_mask = np.isfinite(
            merged_vertices
        ).all(
            axis=1
        )

        merged_vertices = (
            merged_vertices[
                finite_mask
            ]
        )

        merged_colors = (
            merged_colors[
                finite_mask
            ]
        )

        # --------------------------------------------------------
        # Basic spatial outlier filtering
        # --------------------------------------------------------

        if len(merged_vertices) > 100:

            lower = np.percentile(
                merged_vertices,
                1,
                axis=0
            )

            upper = np.percentile(
                merged_vertices,
                99,
                axis=0
            )

            bounds_mask = (
                (merged_vertices[:, 0] >= lower[0])
                & (merged_vertices[:, 0] <= upper[0])
                & (merged_vertices[:, 1] >= lower[1])
                & (merged_vertices[:, 1] <= upper[1])
                & (merged_vertices[:, 2] >= lower[2])
                & (merged_vertices[:, 2] <= upper[2])
            )

            merged_vertices = (
                merged_vertices[
                    bounds_mask
                ]
            )

            merged_colors = (
                merged_colors[
                    bounds_mask
                ]
            )

        # --------------------------------------------------------
        # Calculate scene statistics
        # --------------------------------------------------------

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

            "total_points": int(
                len(merged_vertices)
            ),

            "total_faces": 0,

            "voxel_size": float(
                self.voxel_size
            ),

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

            "indices": [],

            # Spatial hazards detected/associated with this reconstruction.
            # Empty for offline video reconstructions (no gas/thermal sensors
            # exist on a plain camera). Live Mode B hazards are generated
            # separately by the telemetry layer (see mock_telemetry.py) and
            # rendered in the same 3D coordinate space by the frontend.
            "hazards": [],

            "created_at": time.time()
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