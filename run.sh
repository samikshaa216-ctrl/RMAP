#!/usr/bin/env bash
echo "========================================================"
echo "  R-MAP: ROBOTIC 3D SPATIAL MAPPING & HAZARD CONSOLE"
echo "========================================================"
echo "Starting backend server on http://localhost:8000 ..."
python3 -m uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
