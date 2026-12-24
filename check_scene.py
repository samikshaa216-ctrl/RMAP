import urllib.request, json, sys

scene_id = sys.argv[1] if len(sys.argv) > 1 else "scene_recon_1788582734"
url = f"http://localhost:8000/api/scene/{scene_id}"
print(f"Fetching: {url}")
with urllib.request.urlopen(url) as r:
    d = json.load(r)

print(f"has_mesh:      {d.get('has_mesh')}")
print(f"total_points:  {d.get('total_points')}")
print(f"total_faces:   {d.get('total_faces')}")
print(f"positions len: {len(d.get('positions', []))}")
print(f"indices len:   {len(d.get('indices', []))}")
print(f"colors len:    {len(d.get('colors', []))}")
print(f"objects count: {len(d.get('objects', []))}")
print(f"bounds:        {d.get('bounds')}")
print(f"camera_path:   {len(d.get('camera_path', []))} points")
print("Objects:")
for o in d.get("objects", []):
    print(f"  - {o.get('name')} @ {o.get('position')}")
