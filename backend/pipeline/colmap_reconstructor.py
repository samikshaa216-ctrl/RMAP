"""
R-MAP COLMAP Reconstructor
==========================
Correct pipeline:
  1. COLMAP feature extraction + matching + sparse SfM mapper
  2. Parse COLMAP binary model (cameras, images, 3D sparse points)
  3. For each registered frame: estimate monocular depth scale/shift by
     aligning Depth-Anything relative depth to COLMAP sparse 3D points
  4. Back-project depth pixels into COLMAP world coordinates using
     P_world = R_i^T (P_cam - t_i)
  5. Voxel-downsample + outlier removal
  6. Export scene.json + scene.ply

CRITICAL MATH (per frame i):
    COLMAP stores (R_i, t_i) such that:   X_cam = R_i * X_world + t_i
    Camera centre in world:               C_i   = -R_i^T * t_i
    Back-project pixel (u,v) at depth d:
        x_c = (u - cx) / fx * d
        y_c = (v - cy) / fy * d
        z_c = d
        P_world = R_i^T * [x_c, y_c, z_c] + C_i
"""

import os
import json
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np

from backend.config import SCENES_DIR, VOXEL_SIZE, MAX_DEPTH_METERS, MIN_DEPTH_METERS


# ──────────────────────────────────────────────────────────────────
# COLMAP binary file readers
# ──────────────────────────────────────────────────────────────────

def _rb(f, nb, fmt, e="<"):
    return struct.unpack(e + fmt, f.read(nb))


def _read_cameras_binary(path: Path) -> Dict[int, Dict[str, Any]]:
    cams = {}
    with open(path, "rb") as f:
        n = _rb(f, 8, "Q")[0]
        for _ in range(n):
            cid, mid, w, h = _rb(f, 24, "iiQQ")
            np2 = {0: 3, 1: 4, 2: 4, 3: 5, 4: 5, 5: 8, 6: 8, 7: 5, 8: 5, 9: 8, 10: 6}.get(mid, 4)
            params = list(_rb(f, 8 * np2, "d" * np2))
            cams[cid] = {"model_id": mid, "width": w, "height": h, "params": params}
    return cams


def _read_images_binary(path: Path) -> Dict[int, Dict[str, Any]]:
    imgs = {}
    with open(path, "rb") as f:
        n = _rb(f, 8, "Q")[0]
        for _ in range(n):
            iid = _rb(f, 4, "i")[0]
            qvec = _rb(f, 32, "dddd")
            tvec = _rb(f, 24, "ddd")
            cid  = _rb(f, 4, "i")[0]
            nb = b""
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                nb += c
            name  = nb.decode("utf-8")
            np3   = _rb(f, 8, "Q")[0]
            # Read 2D observations: each is (x, y, point3D_id)
            xys_and_ids = []
            for _ in range(np3):
                x, y = _rb(f, 16, "dd")
                pid  = _rb(f, 8, "q")[0]
                xys_and_ids.append((x, y, pid))

            qw, qx, qy, qz = qvec
            R = np.array([
                [1 - 2*(qy**2 + qz**2),  2*(qx*qy - qz*qw),    2*(qx*qz + qy*qw)],
                [2*(qx*qy + qz*qw),       1 - 2*(qx**2 + qz**2), 2*(qy*qz - qx*qw)],
                [2*(qx*qz - qy*qw),       2*(qy*qz + qx*qw),    1 - 2*(qx**2 + qy**2)]
            ], dtype=np.float64)
            imgs[iid] = {
                "name":      name,
                "R":         R,
                "t":         np.array(tvec, dtype=np.float64),
                "camera_id": cid,
                "xys_ids":   xys_and_ids,   # 2D observations with 3D point IDs
            }
    return imgs


def _read_points3D_binary(path: Path) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
    """Returns (Nx6 array of [x,y,z,r,g,b], dict {point3D_id -> xyz})."""
    rows = []
    id_to_xyz: Dict[int, np.ndarray] = {}
    with open(path, "rb") as f:
        n = _rb(f, 8, "Q")[0]
        for _ in range(n):
            pid  = _rb(f, 8, "Q")[0]
            xyz  = _rb(f, 24, "ddd")
            rgb  = _rb(f, 3, "BBB")
            _rb(f, 8, "d")          # error
            tl   = _rb(f, 8, "Q")[0]
            f.read(tl * 8)          # track list
            row = [xyz[0], xyz[1], xyz[2], rgb[0]/255.0, rgb[1]/255.0, rgb[2]/255.0]
            rows.append(row)
            id_to_xyz[pid] = np.array(xyz, dtype=np.float64)
    arr = np.array(rows, dtype=np.float32) if rows else np.zeros((0, 6), dtype=np.float32)
    return arr, id_to_xyz


def _intrinsics(cam: Dict[str, Any]) -> Tuple[float, float, float, float]:
    p = cam["params"]
    m = cam["model_id"]
    if m in (0, 1, 2):
        return p[0], p[0], p[1], p[2]
    return p[0], p[1], p[2], p[3]


# ──────────────────────────────────────────────────────────────────
# Geometry utilities
# ──────────────────────────────────────────────────────────────────

def _voxel_down(pts: np.ndarray, v: float) -> np.ndarray:
    if len(pts) == 0:
        return pts
    mn = pts[:, :3].min(0)
    idx = ((pts[:, :3] - mn) / v).astype(np.int64)
    keys = idx[:, 0] * 100_000_000 + idx[:, 1] * 10_000 + idx[:, 2]
    order = np.argsort(keys)
    keys_s = keys[order]
    pts_s  = pts[order]
    splits = np.where(np.diff(keys_s) != 0)[0] + 1
    groups = np.split(pts_s, splits)
    return np.array([g.mean(0) for g in groups], dtype=np.float32)


def _remove_outliers(pts: np.ndarray, cell_size: float = 0.15, min_pts: int = 4) -> np.ndarray:
    if len(pts) < min_pts:
        return pts
    xyz = pts[:, :3]
    coords = np.floor(xyz / cell_size).astype(np.int32)
    grid: Dict = {}
    for idx, c in enumerate(coords):
        key = (int(c[0]), int(c[1]), int(c[2]))
        grid.setdefault(key, []).append(idx)
    keep = []
    for idx, c in enumerate(coords):
        ix, iy, iz = int(c[0]), int(c[1]), int(c[2])
        count = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    count += len(grid.get((ix+dx, iy+dy, iz+dz), []))
        if count >= min_pts:
            keep.append(idx)
    return pts[keep] if keep else pts


def _export_ply(pts: np.ndarray, ply_path: Path):
    n = len(pts)
    rgb_u8 = np.clip(pts[:, 3:6] * 255.0, 0, 255).astype(np.uint8)
    with open(ply_path, "w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for i in range(n):
            f.write(f"{pts[i,0]:.4f} {pts[i,1]:.4f} {pts[i,2]:.4f} "
                    f"{rgb_u8[i,0]} {rgb_u8[i,1]} {rgb_u8[i,2]}\n")


# ──────────────────────────────────────────────────────────────────
# Error class
# ──────────────────────────────────────────────────────────────────

class ColmapError(RuntimeError):
    pass


# ──────────────────────────────────────────────────────────────────
# Main reconstructor
# ──────────────────────────────────────────────────────────────────

class ColmapReconstructor:

    def __init__(self):
        self.bin = "/usr/bin/colmap"
        if not Path(self.bin).exists():
            import shutil as sh
            f = sh.which("colmap")
            if f:
                self.bin = f
            else:
                raise ColmapError("colmap executable not found")

    def process(
        self,
        video_id: str,
        frame_infos: List[Dict[str, Any]],
        depth_maps: List[Dict[str, Any]],
        intrinsics: Dict[str, Any],
        progress_cb: Optional[Any] = None
    ) -> Dict[str, Any]:

        def cb(m):
            if progress_cb:
                progress_cb(m)
            print(f"[COLMAP] {m}")

        sid = f"scene_{video_id}"
        sd  = SCENES_DIR / sid
        sd.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory() as tmp:
            ws      = Path(tmp) / "ws"
            img_dir = ws / "images"
            sp      = ws / "sparse"
            db      = ws / "database.db"
            ws.mkdir()
            img_dir.mkdir()
            sp.mkdir()

            # Map frame filename → {fi, depth}
            cb(f"Copying {len(frame_infos)} frames")
            dbyi = {d.get("index", d.get("frame_index", 0)): d for d in depth_maps}
            fm: Dict[str, Dict] = {}
            for fi in frame_infos:
                nm  = Path(fi["path"]).name
                shutil.copy2(fi["path"], img_dir / nm)
                idx = fi.get("index", fi.get("frame_index", 0))
                fm[nm] = {"fi": fi, "depth": dbyi.get(idx)}

            cb("Feature extraction (SIFT)")
            self._run([
                "feature_extractor",
                "--database_path",              str(db),
                "--image_path",                 str(img_dir),
                "--ImageReader.single_camera",  "1",
                "--ImageReader.camera_model",   "SIMPLE_RADIAL",
                "--SiftExtraction.use_gpu",     "0",
                "--SiftExtraction.max_num_features", "4096",
            ])

            cb("Sequential matching")
            self._run([
                "sequential_matcher",
                "--database_path",              str(db),
                "--SiftMatching.use_gpu",       "0",
                "--SequentialMatching.overlap", "10",
                "--SequentialMatching.loop_detection", "0",
            ])

            cb("Sparse SfM mapper")
            self._run([
                "mapper",
                "--database_path",                      str(db),
                "--image_path",                         str(img_dir),
                "--output_path",                        str(sp),
                "--Mapper.num_threads",                 "4",
                "--Mapper.init_min_num_inliers",        "20",
                "--Mapper.abs_pose_min_num_inliers",    "15",
                "--Mapper.abs_pose_min_inlier_ratio",   "0.2",
                "--Mapper.max_reg_trials",              "5",
            ])

            rdirs = sorted(sp.glob("[0-9]*"))
            if not rdirs:
                raise ColmapError("No reconstruction produced by COLMAP mapper")

            rd = rdirs[0]
            cb(f"Parsing model {rd}")
            cams = _read_cameras_binary(rd / "cameras.bin")
            imgs = _read_images_binary(rd / "images.bin")
            cpts, id_to_xyz = _read_points3D_binary(rd / "points3D.bin")
            cb(f"{len(imgs)} registered images, {len(cpts)} sparse 3D points")

            if len(imgs) < 3:
                raise ColmapError(f"Only {len(imgs)} images registered — not enough for dense fusion")

            # Always include sparse COLMAP points (geometrically correct)
            all_pts = [cpts] if len(cpts) > 0 else []

            cb("Fusing depth maps with scale/shift alignment to COLMAP poses")
            fused_dense = self._fuse_with_scale(imgs, cams, fm, id_to_xyz, step=6)
            if len(fused_dense) > 0:
                all_pts.append(fused_dense)
                cb(f"Dense fusion produced {len(fused_dense)} points")
            else:
                cb("Dense fusion yielded 0 points — using sparse COLMAP cloud only")

            if not all_pts:
                raise ColmapError("No points produced from depth fusion or sparse SfM")

            fused = np.vstack(all_pts)
            cb(f"Raw combined points: {len(fused)} — downsampling & filtering")

            fused = _voxel_down(fused, VOXEL_SIZE)
            fused = _remove_outliers(fused, cell_size=0.15, min_pts=4)
            fused, cam_path = self._normalize(fused, imgs)
            cb(f"Final clean points: {len(fused)}")

            xyz    = fused[:, :3]
            bounds = {
                "min":      xyz.min(0).tolist(),
                "max":      xyz.max(0).tolist(),
                "centroid": xyz.mean(0).tolist(),
            }

            jp = sd / "scene.json"
            pp = sd / "scene.ply"

            meta = {
                "scene_id":              sid,
                "video_id":              video_id,
                "reconstruction_method": "COLMAP",
                "has_mesh":              False,
                "representation":        "point_cloud",
                "total_points":          len(fused),
                "total_faces":           0,
                "voxel_size":            VOXEL_SIZE,
                "bounds":                bounds,
                "camera_path":           cam_path,
                "positions":             fused[:, :3].flatten().tolist(),
                "colors":                fused[:, 3:6].flatten().tolist(),
                "indices":               [],
                "objects":               [],
                "elapsed_sec":           0,
                "json_path":             str(jp),
                "ply_path":              str(pp),
            }

            with open(jp, "w", encoding="utf-8") as f:
                json.dump(meta, f)

            _export_ply(fused, pp)
            cb(f"Scene exported: {len(fused)} correctly-aligned points → {jp}")
            return meta

    def _run(self, args: List[str]):
        r = subprocess.run(
            [self.bin] + args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if r.returncode != 0:
            tail = "\n".join(r.stdout.splitlines()[-30:])
            raise ColmapError(f"COLMAP {args[0]} failed:\n{tail}")

    def _fuse_with_scale(
        self,
        images:    Dict[int, Dict[str, Any]],
        cameras:   Dict[int, Dict[str, Any]],
        frame_map: Dict[str, Dict],
        id_to_xyz: Dict[int, np.ndarray],
        step:      int = 6,
    ) -> np.ndarray:
        """
        For each registered COLMAP frame:
          1. Load Depth-Anything relative depth map.
          2. Find pixels that correspond to COLMAP 3D sparse points.
          3. Fit a depth scale (s) and shift (b) such that:
                 d_colmap ≈ s * d_relative + b
             using least-squares over the correspondences.
          4. Apply scale/shift to the dense relative depth.
          5. Back-project using the EXACT COLMAP pose.

        Frames where <8 correspondences exist are SKIPPED (depth is unreliable).
        """
        all_pts: List[np.ndarray] = []

        for img in images.values():
            nm = img["name"]
            if nm not in frame_map:
                continue
            e  = frame_map[nm]
            di = e["depth"]
            if di is None:
                continue

            dp = di.get("raw_path") or di.get("depth_path") or di.get("path", "")
            fp = e["fi"]["path"]
            if not dp or not Path(dp).exists():
                continue

            # Load depth map
            dm = None
            try:
                if str(dp).endswith(".npz"):
                    with np.load(dp) as data:
                        dm = data["depth"].astype(np.float32)
                else:
                    dr = cv2.imread(dp, cv2.IMREAD_UNCHANGED)
                    if dr is not None:
                        dm = dr.astype(np.float32) / 1000.0 if dr.dtype == np.uint16 else dr.astype(np.float32)
            except Exception as ex:
                print(f"[COLMAP Fuse] Error reading depth {dp}: {ex}")
                continue

            if dm is None or dm.max() < 1e-6:
                continue

            # Load RGB
            bgr = cv2.imread(fp)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            h, w = bgr.shape[:2]

            if dm.shape[:2] != (h, w):
                dm = cv2.resize(dm, (w, h), interpolation=cv2.INTER_NEAREST)

            # Camera intrinsics
            cam = cameras.get(img["camera_id"])
            if cam is None:
                continue
            fx, fy, cx, cy = _intrinsics(cam)
            cw, ch = cam["width"], cam["height"]
            if cw != w or ch != h:
                fx *= w / cw; cx *= w / cw
                fy *= h / ch; cy *= h / ch

            R = img["R"]   # 3×3 rotation (world→cam)
            t = img["t"]   # 3-vector translation (world→cam)
            C = -R.T @ t   # camera centre in world

            # ── DEPTH SCALE ESTIMATION ──────────────────────────────
            # Collect 2D-3D correspondences from COLMAP observations
            d_rel_vals:    List[float] = []
            d_colmap_vals: List[float] = []

            for (u2d, v2d, pid) in img["xys_ids"]:
                if pid < 0:
                    continue  # unmatched point
                if pid not in id_to_xyz:
                    continue
                P_world = id_to_xyz[pid]
                # Project world point into camera to get its metric depth
                P_cam = R @ P_world + t   # 3D in camera frame
                z_metric = float(P_cam[2])
                if z_metric <= 0:
                    continue
                ui, vi = int(round(u2d)), int(round(v2d))
                if ui < 0 or ui >= w or vi < 0 or vi >= h:
                    continue
                z_rel = float(dm[vi, ui])
                if z_rel < 1e-4:
                    continue
                d_rel_vals.append(z_rel)
                d_colmap_vals.append(z_metric)

            if len(d_rel_vals) < 8:
                # Not enough correspondences — skip this frame entirely
                # to avoid adding unreliable depth into the world cloud
                print(f"[COLMAP Fuse] {nm}: only {len(d_rel_vals)} correspondences — SKIPPING")
                continue

            # Least-squares: d_colmap = scale * d_rel + shift
            A = np.column_stack([d_rel_vals, np.ones(len(d_rel_vals))])
            b_vec = np.array(d_colmap_vals)
            try:
                result, _, _, _ = np.linalg.lstsq(A, b_vec, rcond=None)
                scale, shift = float(result[0]), float(result[1])
            except Exception:
                continue

            # Validate scale (must be positive)
            if scale <= 0.0:
                print(f"[COLMAP Fuse] {nm}: negative depth scale {scale:.4f} — SKIPPING")
                continue

            # ── APPLY SCALE/SHIFT AND BACK-PROJECT ─────────────────
            ys = np.arange(0, h, step)
            xs = np.arange(0, w, step)
            u_grid, v_grid = np.meshgrid(xs, ys)
            u_flat = u_grid.flatten()
            v_flat = v_grid.flatten()

            d_rel_flat = dm[v_flat, u_flat]
            d_metric   = scale * d_rel_flat + shift

            ok = (d_metric >= MIN_DEPTH_METERS) & (d_metric <= MAX_DEPTH_METERS)
            u_ok = u_flat[ok]
            v_ok = v_flat[ok]
            d_ok = d_metric[ok]

            if len(d_ok) == 0:
                continue

            # Back-project pixels to camera coordinates
            xc = (u_ok - cx) / fx * d_ok
            yc = (v_ok - cy) / fy * d_ok
            zc = d_ok

            pts_cam = np.stack([xc, yc, zc], axis=-1)  # (N, 3) in camera space

            # Transform to world:  P_world = R^T * P_cam + C
            pts_world = (pts_cam @ R) + C[None, :]     # R^T = R.T; @ R is equiv for column-major

            col = rgb[v_ok, u_ok]
            chunk = np.concatenate([pts_world.astype(np.float32), col.astype(np.float32)], axis=-1)
            all_pts.append(chunk)
            print(f"[COLMAP Fuse] {nm}: scale={scale:.4f} shift={shift:.4f} → {len(d_ok)} pts")

        return np.vstack(all_pts) if all_pts else np.zeros((0, 6), dtype=np.float32)

    def _normalize(self, pts: np.ndarray, images: Dict[int, Dict[str, Any]]) -> Tuple[np.ndarray, List[List[float]]]:
        if len(pts) == 0:
            cam_path = [(-i["R"].T @ i["t"]).tolist() for i in sorted(images.values(), key=lambda x: x["name"])]
            return pts, cam_path
        xyz = pts[:, :3]
        cen = np.median(xyz, axis=0)
        xc  = xyz - cen
        d90 = np.percentile(np.linalg.norm(xc, axis=1), 90)
        scale = 4.0 / d90 if d90 > 0.01 else 1.0
        xc *= scale
        o = pts.copy()
        o[:, :3] = xc

        cam_path = []
        for i in sorted(images.values(), key=lambda x: x["name"]):
            C = -i["R"].T @ i["t"]
            C_norm = (C - cen) * scale
            cam_path.append(C_norm.tolist())

        return o, cam_path
