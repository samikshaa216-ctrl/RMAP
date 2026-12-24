"""
Downloads the Depth-Anything-V2-Small ONNX model from HuggingFace.
Run once: wsl /usr/bin/python3 /mnt/c/Users/ADMIN/OneDrive/Documents/RMAP/download_depth_model.py
"""
import urllib.request
import os
from pathlib import Path

MODEL_DIR = Path("/mnt/c/Users/ADMIN/OneDrive/Documents/RMAP/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "depth_anything_v2_small.onnx"

# Depth-Anything-V2 Small ONNX from HuggingFace
# This is ~49MB
MODEL_URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"

def download_with_progress(url, dest):
    print(f"Downloading: {url}")
    print(f"Destination: {dest}")
    
    def reporthook(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(downloaded / total_size * 100, 100)
            mb_done = downloaded / 1024 / 1024
            mb_total = total_size / 1024 / 1024
            print(f"\r  {pct:.1f}% ({mb_done:.1f}/{mb_total:.1f} MB)", end="", flush=True)
        else:
            print(f"\r  {downloaded / 1024 / 1024:.1f} MB downloaded", end="", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook)
    print(f"\nDone! Saved to {dest}")

if MODEL_PATH.exists():
    size_mb = MODEL_PATH.stat().st_size / 1024 / 1024
    print(f"Model already exists: {MODEL_PATH} ({size_mb:.1f} MB)")
else:
    download_with_progress(MODEL_URL, MODEL_PATH)

print(f"\nModel size: {MODEL_PATH.stat().st_size / 1024 / 1024:.1f} MB")
print("Ready for use in depth_estimator.py")
