import os
import json
import time
import asyncio
from pathlib import Path
from typing import Dict, Any
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from backend.config import BASE_DIR, DATA_DIR, UPLOAD_DIR, SCENES_DIR, DEMO_DIR
from backend.pipeline.run_pipeline import pipeline_manager
from backend.mock_telemetry import mock_telemetry_stream
from demo.generate_sample_video import generate_sample_room_video

app = FastAPI(title="R-MAP Tactical Operator System", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Job status tracker
processing_jobs: Dict[str, Dict[str, Any]] = {}

def run_pipeline_task(video_path: str, video_id: str):
    processing_jobs[video_id] = {"status": "processing", "progress": 0, "message": "Initializing..."}
    try:
        def callback(pct: int, msg: str):
            processing_jobs[video_id]["progress"] = pct
            processing_jobs[video_id]["message"] = msg

        scene_meta = pipeline_manager.process_video(video_path, video_id, progress_callback=callback)
        processing_jobs[video_id]["status"] = "completed"
        processing_jobs[video_id]["scene_id"] = scene_meta["scene_id"]
    except Exception as e:
        import traceback
        traceback.print_exc()
        processing_jobs[video_id]["status"] = "failed"
        processing_jobs[video_id]["error"] = str(e)

@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    """Receives uploaded MP4 video for 3D reconstruction."""
    video_id = f"recon_{int(time.time())}"
    dest_path = UPLOAD_DIR / f"{video_id}_{file.filename}"
    
    with open(dest_path, "wb") as f:
        content = await file.read()
        f.write(content)

    return {
        "video_id": video_id,
        "filename": file.filename,
        "path": str(dest_path),
        "size_bytes": len(content)
    }

@app.post("/api/process/{video_id}")
async def process_video(video_id: str, background_tasks: BackgroundTasks):
    """Triggers background reconstruction for an uploaded video."""
    # Find matching file in UPLOAD_DIR
    matched = list(UPLOAD_DIR.glob(f"{video_id}_*"))
    if not matched:
        raise HTTPException(status_code=404, detail="Uploaded video not found.")
    
    video_path = str(matched[0])
    background_tasks.add_task(run_pipeline_task, video_path, video_id)
    return {"video_id": video_id, "status": "processing"}

@app.get("/api/status/{video_id}")
async def get_job_status(video_id: str):
    """Returns current progress and stage of processing job."""
    if video_id not in processing_jobs:
        return {"status": "not_found", "progress": 0}
    return processing_jobs[video_id]

@app.get("/api/demo/run")
async def run_demo_reconstruction():
    """Generates synthetic room video if needed and runs full 3D pipeline synchronously."""
    demo_video = DEMO_DIR / "sample_room.mp4"
    if not demo_video.exists():
        generate_sample_room_video(str(demo_video))

    video_id = "sample_room"
    scene_dir = SCENES_DIR / f"scene_{video_id}"
    scene_json = scene_dir / "scene.json"

    # If already processed, return cached scene metadata
    if scene_json.exists():
        with open(scene_json, "r", encoding="utf-8") as f:
            scene_data = json.load(f)
        return {"status": "cached", "scene_id": f"scene_{video_id}", "scene": scene_data}

    # Otherwise process synchronously
    scene_data = pipeline_manager.process_video(str(demo_video), video_id)
    return {"status": "success", "scene_id": f"scene_{video_id}", "scene": scene_data}

def _normalize_scene_dict(d: Dict[str, Any], scene_dir_name: str) -> Dict[str, Any]:
    """
    Fills in defaults for keys that may be absent on older or externally
    generated scene.json files (e.g. a manually converted COLMAP export),
    so the frontend can always rely on these keys existing. Never
    overwrites or fabricates real data - only supplies safe empty defaults.
    """
    d.setdefault("scene_id", scene_dir_name)
    d.setdefault("camera_path", [])
    d.setdefault("objects", [])
    d.setdefault("hazards", [])
    d.setdefault("total_faces", 0)
    d.setdefault("has_mesh", bool(d.get("indices")))
    return d


@app.get("/api/scene/{scene_id}")
async def get_scene(scene_id: str):
    """Returns 3D point cloud, camera trajectory, hazards, and detected 3D bounding objects."""
    scene_path = SCENES_DIR / scene_id / "scene.json"
    if not scene_path.exists():
        raise HTTPException(status_code=404, detail="Scene not found.")
    with open(scene_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return _normalize_scene_dict(data, scene_id)

@app.get("/api/scenes")
async def list_scenes():
    """
    Lists all available reconstructed 3D scenes (demo scenes, uploaded-video
    reconstructions, and externally-imported scenes such as scene_colmap_rmap),
    newest first by file modification time. Scenes are never deleted or
    overwritten by this endpoint - each processed video keeps its own
    scene_{video_id} folder indefinitely.
    """
    scenes = []
    for p in SCENES_DIR.glob("scene_*/scene.json"):
        try:
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
        except (json.JSONDecodeError, OSError):
            # Skip a corrupt/partially-written scene rather than failing the whole list
            continue

        scene_dir_name = p.parent.name
        d = _normalize_scene_dict(d, scene_dir_name)
        scenes.append({
            "scene_id": d.get("scene_id"),
            "total_points": d.get("total_points"),
            "total_faces": d.get("total_faces"),
            "has_mesh": d.get("has_mesh"),
            "objects_count": len(d.get("objects", [])),
            "hazards_count": len(d.get("hazards", [])),
            "bounds": d.get("bounds"),
            "mtime": p.stat().st_mtime
        })

    # Newest reconstruction first. glob() order is filesystem-dependent and
    # was the root cause of the "wrong scene loads" bug - always sort explicitly.
    scenes.sort(key=lambda s: s["mtime"], reverse=True)
    return scenes

@app.get("/api/telemetry/live")
async def get_live_telemetry():
    """Single tick snapshot of live robot sensors (LiDAR, Gas, Thermal IR)."""
    return mock_telemetry_stream.get_telemetry_tick()

@app.get("/api/telemetry/stream")
async def stream_live_telemetry():
    """Server-Sent Events (SSE) streaming live robot telemetry at 5 Hz."""
    async def event_generator():
        while True:
            tick = mock_telemetry_stream.get_telemetry_tick()
            yield f"data: {json.dumps(tick)}\n\n"
            await asyncio.sleep(0.2) # 5 Hz

    return StreamingResponse(event_generator(), media_type="text/event-stream")

# Mount data directory for previews/assets
app.mount("/data", StaticFiles(directory=str(DATA_DIR)), name="data")

# Mount frontend directory
frontend_dir = BASE_DIR / "frontend"
app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")
