# R-MAP: Tactical 3D Spatial Reconstruction & Hazard Visualization

**R-MAP** is an operational tactical system for robotic reconnaissance, high-fidelity 3D spatial scene reconstruction from arbitrary video, and real-time robotic telemetry & multi-hazard environmental sensing (LiDAR, gas PPM, and thermal imaging).

---

## 🎯 Key Operational Modes

### 1. Mode A: Offline Reconnaissance & 3D Spatial Reconstruction
- **Arbitrary Video Ingestion**: Supports uploading MP4, AVI, or MOV files from UAVs, handheld devices, or ground robots.
- **Sharp Keyframe Extraction**: Laplacian variance filtering selects sharp, informative keyframes while discarding motion blur.
- **AI Monocular Depth**: Utilizes **Depth-Anything V2** (ONNX Runtime CPU optimized) to infer high-resolution metric depth maps without requiring a GPU or CUDA.
- **Structure-from-Motion (SfM) via COLMAP**:
  - Automatically extracts SIFT features, runs sequential feature matching, and solves bundle-adjusted camera poses \((R, t)\).
  - Normalizes coordinate frames and fuses dense depth maps directly in world coordinates.
  - Voxel downsampling (5 cm resolution) and 3D spatial hash outlier filtering ensure crisp, noise-free point clouds.
  - Automatically exports standard `scene.json` and ASCII `scene.ply` formats.
- **Robust Fallback**: If SfM fails or video has low baseline movement, the pipeline automatically falls back to an ORB feature matching and triangulation pipeline.
- **3D Object Grounding**: Identifies key tactical objects (chairs, desks, doors, obstacles) with 3D bounding boxes.

### 2. Mode B: Live Robot Telemetry & Multi-Hazard Sensor Streaming
- **Real-Time Telemetry**: 5 Hz Server-Sent Events (SSE) stream simulating ROS 2 robotic nodes (`/robot_base`, `/lidar_node`, `/gas_sensor`, `/thermal_cam`).
- **Tactical Navigation**: Heading, pitch, roll compass, battery levels, speed, and real-time live coordinate updates.
- **Atmospheric Gas Hazard**: Real-time parts-per-million (PPM) monitoring with dynamic threat thresholds (Safe, Elevated, Critical).
- **Thermal Imaging Matrix**: 8x8 sensor array visualization tracking localized hotspots and fire hazards.
- **Spatial Collision Warnings**: Real-time distance proximity tracking with alert feeds.

---

## 🏗️ Architecture & Pipeline

```
[ Video Upload / Demo Room ]
             │
             ▼
   [ Frame Extractor ] ──▶ Laplacian Sharpness Filter
             │
             ▼
   [ Depth Estimator ] ──▶ Depth-Anything V2 ONNX (Metric Depth)
             │
             ├────────────────────────────────┐
             ▼                                ▼
[ COLMAP SfM Reconstructor ]       [ Fallback ORB Reconstructor ]
(SIFT + Sequential Match + Mapper)    (ORB + Triangulation)
             │                                │
             └────────────────────────────────┘
                             │
                             ▼
                 [ 3D RGB-D Fusion & Filtering ]
                 - Back-projection via Camera Poses
                 - Voxel Grid Downsampling (0.05m)
                 - 3D Grid Spatial Outlier Culling
                 - Centroid & Coordinate Normalization
                             │
                             ▼
                 [ 3D Semantic Object Detection ]
                             │
                             ▼
             [ Three.js Tactical HUD / Viewer ]
             - First-Person (WASD + Mouse Lock)
             - Orbit Inspection Camera
             - Solid Mesh / Dense Point Cloud
             - Scene Selector Dropdown
```

---

## 🚀 Quick Start Guide

### Prerequisites
- **Operating System**: Windows 10/11 with WSL2 (Ubuntu 20.04/22.04).
- **Python**: Python 3.10+ in WSL (`/usr/bin/python3`).
- **COLMAP**: Installed in WSL (`sudo apt-get install colmap`).
- **Dependencies**: `fastapi`, `uvicorn`, `opencv-python-headless`, `onnxruntime`, `numpy`.

### Starting the System

Double-click `run.bat` in the project root:
```cmd
run.bat
```
This automatically starts the backend Uvicorn server on `http://localhost:8000` and launches your default web browser to the tactical HUD.

Or start manually via WSL terminal:
```bash
wsl bash -c "cd /mnt/c/Users/ADMIN/OneDrive/Documents/RMAP && /usr/bin/python3 -m uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload"
```

---

## 🎮 Web Console Controls

| Control | Action |
|---|---|
| **⚡ LOAD DEMO ROOM** | Instantly generates and loads the synthetic demonstration 3D room. |
| **📤 UPLOAD VIDEO** | Uploads an arbitrary video (`.mp4`, `.mov`, `.avi`) and triggers the 3D reconstruction pipeline. |
| **Scene Dropdown** | Switch between previously reconstructed 3D tactical scenes. |
| **🏛️ RENDER STYLE** | Toggle between Solid 3D Mesh and Colored Dense Point Cloud. |
| **🎥 VIEW MODE** | Toggle between First-Person Tactical Walkthrough and Orbit Camera. |
| **W, A, S, D** | Move camera forward, left, backward, right (First-Person mode). |
| **Space / Shift** | Ascend / Descend elevation. |
| **Mouse Drag** | Rotate viewpoint (Click canvas to lock pointer for FPS control). |
| **MODE SWITCH** | Toggle between Mode A (Offline 3D Scene) and Mode B (Live Robot HUD). |

---

## 📡 API Endpoints

- `GET /` — Serves tactical HTML5/Three.js frontend.
- `POST /api/upload` — Upload video for 3D reconstruction.
- `POST /api/process/{video_id}` — Trigger background pipeline reconstruction.
- `GET /api/status/{video_id}` — Poll progress percentage and stage message.
- `GET /api/scenes` — List all reconstructed scenes sorted newest first.
- `GET /api/scene/{scene_id}` — Retrieve full 3D point cloud, camera trajectory, bounds, and detected objects.
- `GET /api/demo/run` — Retrieve or generate the instant demo room.
- `GET /api/telemetry/stream` — SSE stream of live robot telemetry ticks.
