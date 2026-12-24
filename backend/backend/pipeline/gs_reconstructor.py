from pathlib import Path
import subprocess
import shutil
import cv2


class GaussianSplatReconstructor:
    """
    R-MAP Offline Gaussian Splatting Pipeline

    Local responsibilities:
        1. Accept uploaded video
        2. Extract reconstruction frames
        3. Prepare the scene directory
        4. Run/prepare COLMAP reconstruction
        5. Prepare data for Gaussian Splatting

    Heavy Gaussian Splatting training will run on a CUDA-capable
    machine/cloud GPU because this laptop uses Intel Arc graphics.
    """

    def __init__(self, project_root=None):

        if project_root is None:
            project_root = Path(__file__).resolve().parents[2]

        self.project_root = Path(project_root)

        self.scene_root = (
            self.project_root / "data" / "gaussian_scenes"
        )

        self.scene_root.mkdir(
            parents=True,
            exist_ok=True
        )

    # ============================================================
    # DEPENDENCY CHECK
    # ============================================================

    def check_dependencies(self):

        print("\n[R-MAP] Checking Gaussian reconstruction tools...")
        print("-" * 55)

        python_path = shutil.which("python")
        python3_path = shutil.which("python3")
        colmap_path = shutil.which("colmap")

        if python_path:
            print(f"[OK] Python: {python_path}")
        elif python3_path:
            print(f"[OK] Python3: {python3_path}")
        else:
            print("[MISSING] Python")

        if colmap_path:
            print(f"[OK] COLMAP: {colmap_path}")
        else:
            print("[MISSING] COLMAP")

        print("-" * 55)

        return {
            "python": python_path or python3_path,
            "colmap": colmap_path,
        }

    # ============================================================
    # CREATE SCENE
    # ============================================================

    def create_scene(self, scene_id):

        scene_dir = (
            self.scene_root / scene_id
        )

        images_dir = (
            scene_dir / "images"
        )

        sparse_dir = (
            scene_dir / "sparse"
        )

        database_dir = (
            scene_dir / "colmap"
        )

        output_dir = (
            scene_dir / "gaussian_model"
        )

        images_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        sparse_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        database_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        return {
            "scene": scene_dir,
            "images": images_dir,
            "sparse": sparse_dir,
            "database": database_dir,
            "output": output_dir,
        }

    # ============================================================
    # EXTRACT VIDEO FRAMES
    # ============================================================

    def extract_frames(
        self,
        video_path,
        scene_id,
        fps=5
    ):

        video_path = Path(video_path)

        if not video_path.exists():

            raise FileNotFoundError(
                f"Video not found: {video_path}"
            )

        paths = self.create_scene(
            scene_id
        )

        images_dir = paths["images"]

        cap = cv2.VideoCapture(
            str(video_path)
        )

        if not cap.isOpened():

            raise RuntimeError(
                f"Could not open video: {video_path}"
            )

        source_fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        if source_fps <= 0:

            source_fps = 30.0

        frame_interval = max(
            1,
            round(source_fps / fps)
        )

        frame_number = 0
        saved_frames = 0

        print("\n[R-MAP] Extracting frames...")
        print(
            f"[R-MAP] Source FPS: {source_fps:.2f}"
        )
        print(
            f"[R-MAP] Target FPS: {fps}"
        )

        while True:

            success, frame = cap.read()

            if not success:
                break

            if frame_number % frame_interval == 0:

                output_path = (
                    images_dir
                    / f"frame_{saved_frames:06d}.jpg"
                )

                cv2.imwrite(
                    str(output_path),
                    frame
                )

                saved_frames += 1

            frame_number += 1

        cap.release()

        print(
            f"[R-MAP] Extracted {saved_frames} frames."
        )

        return images_dir

    # ============================================================
    # COLMAP FEATURE EXTRACTION
    # ============================================================

    def run_colmap_features(
        self,
        scene_id
    ):

        dependencies = (
            self.check_dependencies()
        )

        if not dependencies["colmap"]:

            raise RuntimeError(
                "COLMAP is not installed or not available "
                "in PATH."
            )

        paths = self.create_scene(
            scene_id
        )

        database_path = (
            paths["database"]
            / "database.db"
        )

        command = [
            "colmap",
            "feature_extractor",
            "--database_path",
            str(database_path),
            "--image_path",
            str(paths["images"]),
            "--ImageReader.single_camera",
            "1",
        ]

        print(
            "\n[R-MAP] Running COLMAP feature extraction..."
        )

        subprocess.run(
            command,
            check=True
        )

        print(
            "[R-MAP] COLMAP feature extraction complete."
        )

        return database_path

    # ============================================================
    # COLMAP MATCHING
    # ============================================================

    def run_colmap_matching(
        self,
        scene_id
    ):

        dependencies = (
            self.check_dependencies()
        )

        if not dependencies["colmap"]:

            raise RuntimeError(
                "COLMAP is not installed or not available "
                "in PATH."
            )

        paths = self.create_scene(
            scene_id
        )

        database_path = (
            paths["database"]
            / "database.db"
        )

        command = [
            "colmap",
            "exhaustive_matcher",
            "--database_path",
            str(database_path),
        ]

        print(
            "\n[R-MAP] Matching video frames..."
        )

        subprocess.run(
            command,
            check=True
        )

        print(
            "[R-MAP] Feature matching complete."
        )

    # ============================================================
    # COLMAP MAPPING
    # ============================================================

    def run_colmap_mapper(
        self,
        scene_id
    ):

        dependencies = (
            self.check_dependencies()
        )

        if not dependencies["colmap"]:

            raise RuntimeError(
                "COLMAP is not installed or not available "
                "in PATH."
            )

        paths = self.create_scene(
            scene_id
        )

        database_path = (
            paths["database"]
            / "database.db"
        )

        command = [
            "colmap",
            "mapper",
            "--database_path",
            str(database_path),
            "--image_path",
            str(paths["images"]),
            "--output_path",
            str(paths["sparse"]),
        ]

        print(
            "\n[R-MAP] Reconstructing camera trajectory..."
        )

        subprocess.run(
            command,
            check=True
        )

        print(
            "[R-MAP] Camera trajectory reconstruction complete."
        )

        return paths["sparse"]

    # ============================================================
    # COMPLETE PREPARATION PIPELINE
    # ============================================================

    def prepare_scene(
        self,
        video_path,
        scene_id="rmap_offline_scene",
        fps=5
    ):

        print(
            "\n"
            + "=" * 60
        )

        print(
            "R-MAP OFFLINE GAUSSIAN SCENE PREPARATION"
        )

        print(
            "=" * 60
        )

        video_path = Path(
            video_path
        )

        if not video_path.exists():

            raise FileNotFoundError(
                f"Video does not exist:\n{video_path}"
            )

        # --------------------------------------------------------
        # 1. Create scene
        # --------------------------------------------------------

        paths = self.create_scene(
            scene_id
        )

        # --------------------------------------------------------
        # 2. Extract frames
        # --------------------------------------------------------

        self.extract_frames(
            video_path,
            scene_id,
            fps=fps
        )

        # --------------------------------------------------------
        # 3. Check tools
        # --------------------------------------------------------

        dependencies = (
            self.check_dependencies()
        )

        # --------------------------------------------------------
        # 4. COLMAP
        # --------------------------------------------------------

        if dependencies["colmap"]:

            self.run_colmap_features(
                scene_id
            )

            self.run_colmap_matching(
                scene_id
            )

            sparse_path = (
                self.run_colmap_mapper(
                    scene_id
                )
            )

        else:

            print(
                "\n[R-MAP] COLMAP is not installed."
            )

            print(
                "[R-MAP] Frames have still been prepared."
            )

            sparse_path = None

        print(
            "\n"
            + "=" * 60
        )

        print(
            "R-MAP SCENE PREPARATION COMPLETE"
        )

        print(
            "=" * 60
        )

        print(
            f"Scene: {paths['scene']}"
        )

        print(
            f"Images: {paths['images']}"
        )

        if sparse_path:

            print(
                f"COLMAP: {sparse_path}"
            )

        print(
            "\nNEXT:"
        )

        print(
            "Transfer the prepared scene to a CUDA GPU "
            "for Gaussian Splatting training."
        )

        return {
            "scene_id": scene_id,
            "scene_dir": str(
                paths["scene"]
            ),
            "images_dir": str(
                paths["images"]
            ),
            "sparse_dir": (
                str(sparse_path)
                if sparse_path
                else None
            ),
            "gaussian_output": str(
                paths["output"]
            ),
        }


# ================================================================
# TEST
# ================================================================

if __name__ == "__main__":

    print(
        "\nR-MAP Gaussian Splatting module"
    )

    reconstructor = (
        GaussianSplatReconstructor()
    )

    reconstructor.check_dependencies()