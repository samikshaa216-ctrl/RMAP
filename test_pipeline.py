import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend.pipeline.run_pipeline import pipeline_manager

if __name__ == "__main__":
    print("Testing R-MAP Pipeline...")
    res = pipeline_manager.process_video("demo/sample_room.mp4", "sample_test")
    print("\n--- PIPELINE EXECUTION SUMMARY ---")
    print(f"Scene ID:       {res['scene_id']}")
    print(f"Total Vertices: {res['total_points']}")
    print(f"Voxel Size:     {res['voxel_size']}m")
    print(f"3D Objects:     {len(res['objects'])}")
    for obj in res['objects']:
        print(f"  * {obj['name']} at pos={obj['position']}, dims={obj['dimensions']}")
    print(f"Elapsed Time:   {res['elapsed_sec']}s")
    print(f"JSON File:      {res['json_path']}")
    print(f"PLY File:       {res['ply_path']}")
    print("--- SUCCESS ---")
