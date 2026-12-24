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

app = FastAPI(title="R-MAP Tactical Operator System", version="2.0.0")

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
    processing_jobs[video_id] = {"status": "processing", "progress": 0, "message": "Initialising..."}
    try:
        def callback(pct: int, msg: str):
            processing_jobs[video_id]["progress"] = pct
            processing_jobs[video_id]["message"]  = msg

        scene_meta = pipeline_manager.process_video(video_path, video_id, progress_callback=callback)
        processing_jobs[video_id]["status"]   = "completed"
        processing_jobs[video_id]["scene_id"] = scene_meta["scene_id"]
    except Exception as e:
        import traceback
        traceback.print_exc()
        processing_jobs[video_id]["status"] = "failed"
        processing_jobs[video_id]["error"]  = str(e)


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    """Receives uploaded video for 3D reconstruction."""
    video_id  = f"recon_{int(time.time())}"
    dest_path = UPLOAD_DIR / f"{video_id}_{file.filename}"
    with open(dest_path, "wb") as f:
        content = await file.read()
        f.write(content)
    return {
        "video_id":   video_id,
        "filename":   file.filename,
        "path":       str(dest_path),
        "size_bytes": len(content),
    }


@app.post("/api/process/{video_id}")
async def process_video(video_id: str, background_tasks: BackgroundTasks):
    """Triggers background reconstruction for an uploaded video."""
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
    """Generates synthetic room video if needed and runs full 3D pipeline."""
    demo_video = DEMO_DIR / "sample_room.mp4"
    if not demo_video.exists():
        generate_sample_room_video(str(demo_video))

    video_id  = "sample_room"
    scene_dir = SCENES_DIR / f"scene_{video_id}"
    scene_json = scene_dir / "scene.json"

    if scene_json.exists():
        with open(scene_json, "r", encoding="utf-8") as f:
            scene_data = json.load(f)
        return {"status": "cached", "scene_id": f"scene_{video_id}", "scene": scene_data}

    scene_data = pipeline_manager.process_video(str(demo_video), video_id)
    return {"status": "success", "scene_id": f"scene_{video_id}", "scene": scene_data}


@app.get("/api/scene/{scene_id}")
async def get_scene(scene_id: str):
    """Returns 3D point cloud, camera trajectory, and detected 3D bounding objects."""
    scene_path = SCENES_DIR / scene_id / "scene.json"
    if not scene_path.exists():
        raise HTTPException(status_code=404, detail="Scene not found.")
    with open(scene_path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/scenes")
async def list_scenes():
    """Lists all available reconstructed 3D scenes, newest first."""
    scenes = []
    for p in SCENES_DIR.glob("scene_*/scene.json"):
        try:
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            # Extract timestamp from scene_id (scene_recon_XXXXXXXXXX)
            sid   = d.get("scene_id", "")
            mtime = p.stat().st_mtime
            scenes.append({
                "scene_id":             sid,
                "total_points":         d.get("total_points", 0),
                "objects_count":        len(d.get("objects", [])),
                "bounds":               d.get("bounds"),
                "reconstruction_method": d.get("reconstruction_method", "unknown"),
                "created_at":           mtime,
            })
        except Exception:
            pass
    # Sort newest first
    scenes.sort(key=lambda x: x["created_at"], reverse=True)
    return scenes


@app.get("/api/telemetry/live")
async def get_live_telemetry():
    return mock_telemetry_stream.get_telemetry_tick()


@app.get("/api/telemetry/stream")
async def stream_live_telemetry():
    """SSE streaming live robot telemetry at 5 Hz."""
    async def event_generator():
        while True:
            tick = mock_telemetry_stream.get_telemetry_tick()
            yield f"data: {json.dumps(tick)}\n\n"
            await asyncio.sleep(0.2)
    return StreamingResponse(event_generator(), media_type="text/event-stream")


# Static mounts
app.mount("/data",     StaticFiles(directory=str(DATA_DIR)),                name="data")
app.mount("/",         StaticFiles(directory=str(BASE_DIR / "frontend"), html=True), name="frontend")
