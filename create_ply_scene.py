import struct
import json
import os

PLY = "data/scenes/rmap_scene.ply"
OUT_DIR = "data/scenes/scene_colmap_rmap"
OUT = os.path.join(OUT_DIR, "scene.json")

os.makedirs(OUT_DIR, exist_ok=True)

print("Reading:", PLY)

with open(PLY, "rb") as f:
    header = b""

    while b"end_header\n" not in header:
        line = f.readline()
        if not line:
            raise RuntimeError("Could not find end_header in PLY file.")
        header += line

    header_text = header.decode("ascii")

    vertex_count = 0

    for line in header_text.splitlines():
        if line.startswith("element vertex"):
            vertex_count = int(line.split()[2])

    if vertex_count == 0:
        raise RuntimeError("No vertices found in PLY header.")

    print("3D points:", vertex_count)

    positions = []
    colors = []

    record_size = 15

    for i in range(vertex_count):
        data = f.read(record_size)

        if len(data) != record_size:
            raise RuntimeError(
                f"PLY ended early at point {i}/{vertex_count}"
            )

        x, y, z, r, g, b = struct.unpack(
            "<fffBBB", data
        )

        positions.extend([x, y, z])

        colors.extend([
            r / 255.0,
            g / 255.0,
            b / 255.0
        ])

xs = positions[0::3]
ys = positions[1::3]
zs = positions[2::3]

min_xyz = [
    min(xs),
    min(ys),
    min(zs)
]

max_xyz = [
    max(xs),
    max(ys),
    max(zs)
]

scene = {
    "scene_id": "scene_colmap_rmap",

    "total_points": len(xs),
    "total_faces": 0,

    "voxel_size": 0.05,

    "positions": positions,
    "colors": colors,

    "indices": [],

    "camera_path": [],

    "objects": [],

    "bounds": {
        "min": min_xyz,
        "max": max_xyz
    }
}

with open(OUT, "w", encoding="utf-8") as f:
    json.dump(scene, f)

print()
print("=" * 60)
print("R-MAP SCENE CREATED")
print("=" * 60)
print("Scene:", OUT)
print("Points:", len(xs))
print()
print("Bounds:")
print("  MIN:", min_xyz)
print("  MAX:", max_xyz)
print("=" * 60)
