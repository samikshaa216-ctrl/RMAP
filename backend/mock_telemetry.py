import math
import time
import random
from typing import Dict, Any, List

class MockRobotTelemetry:
    """
    Simulates physical robot ROS 2 streams (LiDAR, Encoders/Odom, MQ-2 Gas, AMG8833 Thermal IR).
    Allows end-to-end testing of the Live Operator UI before physical robot hardware arrives.
    """

    def __init__(self):
        self.start_time = time.time()
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.battery = 94.0

    def get_telemetry_tick(self) -> Dict[str, Any]:
        """Generates a complete telemetry frame representing one clock cycle of the live robot."""
        t = time.time() - self.start_time

        # Simulate robot patrolling an exploratory loop
        radius = 2.5
        speed = 0.3
        self.x = round(radius * math.cos(speed * t), 3)
        self.z = round(-radius * math.sin(speed * t) - 3.0, 3) # Z is forward/back
        self.y = 0.0 # ground height
        self.yaw = round((speed * t + math.pi / 2) % (2 * math.pi), 2)
        
        # Slowly deplete battery
        self.battery = max(15.0, round(94.0 - (t * 0.02), 1))

        # Gas sensor telemetry (MQ-2 PPM)
        # Spike gas concentration when robot enters "Zone 03" (x > 1.2, z < -3.5)
        in_gas_zone = (self.x > 1.0 and self.z < -2.8)
        if in_gas_zone:
            gas_ppm = round(680.0 + 90.0 * math.sin(t * 2) + random.uniform(-15, 15), 1)
            gas_status = "DANGER"
        else:
            gas_ppm = round(210.0 + 25.0 * math.sin(t * 0.5) + random.uniform(-5, 5), 1)
            gas_status = "NORMAL"

        # Thermal IR Telemetry: 8x8 array (AMG8833 Grid-EYE simulation)
        # Ambient temp ~25-27 C, with a distinct thermal hotspot (e.g. fire ember or human body) in quadrant
        thermal_matrix = []
        hotspot_present = (self.x < -1.0)
        for row in range(8):
            row_data = []
            for col in range(8):
                ambient = 26.0 + random.uniform(-0.8, 0.8)
                if hotspot_present and (2 <= row <= 5) and (3 <= col <= 6):
                    # Elevated hotspot up to 58.5 C
                    hotspot_val = ambient + 32.0 * math.exp(-((row - 3.5)**2 + (col - 4.5)**2) / 3.0)
                    row_data.append(round(hotspot_val, 1))
                else:
                    row_data.append(round(ambient, 1))
            thermal_matrix.append(row_data)

        max_temp = max(max(r) for r in thermal_matrix)
        avg_temp = round(sum(sum(r) for r in thermal_matrix) / 64.0, 1)

        # 360-degree LiDAR 2D scan simulated against virtual rectangular room (6m x 8m)
        # Generates (X, Y, Z) point coordinates in world space
        lidar_points = []
        room_x_min, room_x_max = -3.5, 3.5
        room_z_min, room_z_max = -6.5, 0.5

        num_beams = 180 # 2-degree increments for efficiency
        for i in range(num_beams):
            angle = (i * (2 * math.pi / num_beams)) + self.yaw
            dx = math.cos(angle)
            dz = math.sin(angle)

            # Raycast against room boundary
            t_candidates = []
            if dx > 0:
                t_candidates.append((room_x_max - self.x) / dx)
            elif dx < 0:
                t_candidates.append((room_x_min - self.x) / dx)
            
            if dz > 0:
                t_candidates.append((room_z_max - self.z) / dz)
            elif dz < 0:
                t_candidates.append((room_z_min - self.z) / dz)

            t_hit = min([t for t in t_candidates if t > 0] or [5.0])
            # Add small sensor measurement noise
            t_hit += random.gauss(0, 0.02)
            
            px = round(self.x + t_hit * dx, 2)
            pz = round(self.z + t_hit * dz, 2)
            py = 0.25 # sensor height 25cm
            lidar_points.extend([px, py, pz])

        # Active Alerts
        alerts = []
        if gas_status == "DANGER":
            alerts.append({
                "severity": "CRITICAL",
                "message": f"COMBUSTIBLE GAS SPIKE: {gas_ppm} PPM [ZONE 03]"
            })
        if max_temp > 45.0:
            alerts.append({
                "severity": "WARNING",
                "message": f"THERMAL SIGNATURE DETECTED: {max_temp}°C [SECTOR B]"
            })

        return {
            "timestamp": time.time(),
            "robot_pose": {
                "x": self.x,
                "y": self.y,
                "z": self.z,
                "yaw_deg": round(math.degrees(self.yaw), 1)
            },
            "status": {
                "ros2_node": "ONLINE",
                "lidar_state": "ACTIVE (10 Hz)",
                "imu_state": "CALIBRATED",
                "battery_pct": self.battery
            },
            "gas": {
                "ppm": gas_ppm,
                "status": gas_status,
                "threshold_danger": 600.0
            },
            "thermal": {
                "matrix_8x8": thermal_matrix,
                "max_celsius": max_temp,
                "avg_celsius": avg_temp,
                "status": "HOTSPOT" if max_temp > 45.0 else "NORMAL"
            },
            "alerts": alerts,
            "lidar_points": lidar_points # Flattened [x, y, z, x, y, z, ...]
        }

# Global singleton instance
mock_telemetry_stream = MockRobotTelemetry()
