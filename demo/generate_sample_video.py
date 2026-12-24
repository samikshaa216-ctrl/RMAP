import sys
import math
from pathlib import Path
import cv2
import numpy as np

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import DEMO_DIR

def generate_sample_room_video(output_path: str = None, duration_sec: int = 5, fps: int = 24):
    """
    Synthesizes a realistic 5-second camera walkthrough inside a virtual room containing
    a floor, walls, an office chair, a computer desk/monitor, and an entrance door.
    """
    if output_path is None:
        output_path = str(DEMO_DIR / "sample_room.mp4")

    width, height = 640, 480
    total_frames = duration_sec * fps

    # FourCC codec
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"[R-MAP Demo] Generating {total_frames} frames of synthetic room video to: {output_path}...")

    for f in range(total_frames):
        t = f / float(total_frames)
        img = np.zeros((height, width, 3), dtype=np.uint8)

        # Camera position: moves smoothly forward into the room with subtle handheld bob
        cam_forward = t * 3.5 # walks forward 3.5m
        bob_y = int(math.sin(f * 0.4) * 6)
        bob_x = int(math.cos(f * 0.2) * 4)

        # Perspective rendering of the room
        # Horizon line
        horizon = height // 2 + bob_y

        # Ceiling (dark slate)
        img[0:horizon, :] = (45, 40, 35)

        # Floor (warm industrial concrete / tiles)
        img[horizon:height, :] = (70, 75, 80)

        # Draw perspective floor tile grid lines
        for x_line in range(-4, 5):
            x_base = width // 2 + int(x_line * 70)
            x_top = width // 2 + int(x_line * 20)
            cv2.line(img, (x_top + bob_x, horizon), (x_base * 2 - width // 2 + bob_x, height), (90, 95, 100), 1)

        # Back Wall
        wall_scale = max(0.2, min(1.0, 0.4 + t * 0.6))
        w_top = int(horizon - (height * 0.35 * wall_scale))
        w_bottom = int(horizon + (height * 0.35 * wall_scale))
        w_left = int(width // 2 - (width * 0.45 * wall_scale) + bob_x)
        w_right = int(width // 2 + (width * 0.45 * wall_scale) + bob_x)

        # Fill back wall (tactical beige / gray)
        cv2.rectangle(img, (w_left, w_top), (w_right, w_bottom), (140, 150, 155), -1)
        cv2.rectangle(img, (w_left, w_top), (w_right, w_bottom), (100, 110, 115), 2)

        # Draw an entrance door on the left wall
        door_x = w_left + int(40 * wall_scale)
        door_w = int(60 * wall_scale)
        door_h = int(140 * wall_scale)
        door_y = w_bottom - door_h
        cv2.rectangle(img, (door_x, door_y), (door_x + door_w, w_bottom), (50, 70, 100), -1)
        cv2.rectangle(img, (door_x, door_y), (door_x + door_w, w_bottom), (30, 40, 60), 2)
        # Door handle
        cv2.circle(img, (door_x + door_w - 6, door_y + door_h // 2), 3, (200, 200, 200), -1)
        cv2.putText(img, "DOOR", (door_x + 5, door_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * wall_scale, (40, 50, 70), 1)

        # Draw an office chair in center-right
        chair_scale = max(0.3, min(1.2, 0.5 + t * 0.7))
        chair_cx = int(width * 0.6 + bob_x)
        chair_cy = int(horizon + (height * 0.25 * chair_scale))
        cw = int(50 * chair_scale)
        ch = int(70 * chair_scale)
        # Chair back
        cv2.rectangle(img, (chair_cx - cw // 2, chair_cy - ch), (chair_cx + cw // 2, chair_cy - ch // 3), (30, 30, 140), -1)
        # Chair seat
        cv2.rectangle(img, (chair_cx - cw // 2, chair_cy - ch // 3), (chair_cx + cw // 2, chair_cy), (20, 20, 110), -1)
        # Chair legs
        cv2.line(img, (chair_cx, chair_cy), (chair_cx, chair_cy + int(25 * chair_scale)), (50, 50, 50), 3)
        cv2.line(img, (chair_cx, chair_cy + int(25 * chair_scale)), (chair_cx - int(20 * chair_scale), chair_cy + int(35 * chair_scale)), (50, 50, 50), 2)
        cv2.line(img, (chair_cx, chair_cy + int(25 * chair_scale)), (chair_cx + int(20 * chair_scale), chair_cy + int(35 * chair_scale)), (50, 50, 50), 2)
        cv2.putText(img, "CHAIR", (chair_cx - 25, chair_cy - ch - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4 * chair_scale, (30, 30, 180), 1)

        # Draw a desk on the right
        desk_x = chair_cx + int(45 * chair_scale)
        desk_w = int(90 * chair_scale)
        desk_y = chair_cy - int(20 * chair_scale)
        desk_h = int(35 * chair_scale)
        cv2.rectangle(img, (desk_x, desk_y), (desk_x + desk_w, desk_y + 10), (90, 60, 40), -1)
        cv2.rectangle(img, (desk_x + 5, desk_y + 10), (desk_x + 15, desk_y + desk_h), (40, 40, 40), -1)
        cv2.rectangle(img, (desk_x + desk_w - 15, desk_y + 10), (desk_x + desk_w - 5, desk_y + desk_h), (40, 40, 40), -1)

        # Draw computer monitor on desk
        mon_w = int(40 * chair_scale)
        mon_h = int(30 * chair_scale)
        mon_x = desk_x + 20
        mon_y = desk_y - mon_h
        cv2.rectangle(img, (mon_x, mon_y), (mon_x + mon_w, desk_y), (20, 20, 20), -1)
        cv2.rectangle(img, (mon_x + 3, mon_y + 3), (mon_x + mon_w - 3, desk_y - 6), (180, 160, 100), -1)

        # HUD overlay timestamp
        cv2.putText(img, f"REC [CAM-01] FRAME {f:04d} T={t*duration_sec:.2f}s", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        out.write(img)

    out.release()
    print(f"[R-MAP Demo] Successfully synthesized video to {output_path}")
    return output_path

if __name__ == "__main__":
    generate_sample_room_video()
