import json
import os
import uuid
from datetime import datetime, timezone
import numpy as np


def generate_peg_in_hole_session(
    robot_id: str = "robot_alpha_01", task_id: str = "task_peg_in_hole_402"
) -> dict:
    """Generates realistic, asynchronous multimodal telemetry for a 10-second

    Peg-in-a-Hole robotic manipulation task.
    """
    session_id = str(uuid.uuid4())
    start_time = datetime.now(timezone.utc)
    base_timestamp = start_time.timestamp()  # Epoch float in seconds

    duration_sec = 10.0

    # ==========================================
    # 1. FORCE / TORQUE SENSOR (100 Hz -> 1000 samples)
    # ==========================================
    ft_freq = 100
    ft_samples = int(duration_sec * ft_freq)
    ft_timestamps = [base_timestamp + (i / ft_freq) for i in range(ft_samples)]

    # Simulate physics forces (in Newtons) across task phases
    # Phase 1: Free Air (0-3s) -> ~0N force
    # Phase 2: Contact/Align (3-6s) -> High force spikes & noise
    # Phase 3: Insertion (6-10s) -> Steady downward Z force, moderate X/Y friction
    x_force = np.concatenate(
        [
            np.random.normal(0, 0.1, 300),
            np.random.normal(5, 1.5, 300),
            np.random.normal(1.2, 0.3, 400),
        ]
    )
    y_force = np.concatenate(
        [
            np.random.normal(0, 0.1, 300),
            np.random.normal(-4, 1.2, 300),
            np.random.normal(-0.8, 0.2, 400),
        ]
    )
    z_force = np.concatenate(
        [
            np.random.normal(0, 0.05, 300),
            np.random.normal(-15, 3.0, 300),
            np.random.normal(-25, 0.8, 400),
        ]
    )

    ft_records = []
    for ts, x, y, z in zip(ft_timestamps, x_force, y_force, z_force):
        ft_records.append(
            {
                "timestamp": round(ts, 4),
                "x_force": round(float(x), 3),
                "y_force": round(float(y), 3),
                "z_force": round(float(z), 3),
            }
        )

    # ==========================================
    # 2. TACTILE SENSORS (50 Hz -> 500 samples)
    # ==========================================
    tactile_freq = 50
    tactile_samples = int(duration_sec * tactile_freq)
    tactile_timestamps = [
        base_timestamp + (j / tactile_freq) for j in range(tactile_samples)
    ]

    tactile_records = []
    for j, ts in enumerate(tactile_timestamps):
        # Inject intentional missing packets (simulate hardware dropout)
        if np.random.rand() < 0.02:  # 2% packet loss rate
            continue

        time_offset = j / tactile_freq
        # Micro slips occur mostly during contact & insertion phase (3s - 8s)
        in_contact = 3.0 <= time_offset <= 8.0
        micro_slip = bool(in_contact and (np.random.rand() < 0.25))

        pressure = (
            float(np.random.uniform(15.0, 45.0))
            if in_contact
            else float(np.random.uniform(0.0, 1.0))
        )

        tactile_records.append(
            {
                "timestamp": round(ts, 4),
                "micro_slip_detected": micro_slip,
                "pressure_value": round(pressure, 2),
            }
        )

    # ==========================================
    # 3. VISION METADATA (30 Hz -> 300 samples)
    # ==========================================
    vision_freq = 30
    vision_samples = int(duration_sec * vision_freq)
    vision_timestamps = [
        base_timestamp + (k / vision_freq) for k in range(vision_samples)
    ]

    vision_records = []
    for k, ts in enumerate(vision_timestamps):
        frame_id = f"frame_{k:04d}.png"
        s3_path = f"s3://perceptyne-raw-data/{robot_id}/{session_id}/camera_wrist/{frame_id}"

        # Bounding box coordinates [ymin, xmin, ymax, xmax] tracking the socket hole
        bbox = [
            round(0.45 + np.random.normal(0, 0.002), 4),
            round(0.30 + np.random.normal(0, 0.002), 4),
            round(0.55 + np.random.normal(0, 0.002), 4),
            round(0.40 + np.random.normal(0, 0.002), 4),
        ]

        vision_records.append(
            {
                "timestamp": round(ts, 4),
                "camera_id": "wrist_mounted_rgb",
                "frame_s3_path": s3_path,
                "bounding_box": bbox,
            }
        )

    # Construct complete payload
    payload = {
        "robot_id": robot_id,
        "task_id": task_id,
        "session_id": session_id,
        "session_timestamp": start_time.isoformat(),
        "date": start_time.strftime("%Y-%m-%d"),
        "telemetry": {
            "force_torque": ft_records,
            "tactile": tactile_records,
            "vision": vision_records,
        },
    }

    return payload


if __name__ == "__main__":
    output_dir = "./data/raw"
    os.makedirs(output_dir, exist_ok=True)

    # Generate 3 execution sessions to simulate batch intake
    for i in range(1, 4):
        data = generate_peg_in_hole_session(
            robot_id="robot_alpha_01", task_id=f"task_peg_in_hole_10{i}"
        )

        filename = (
            f"{output_dir}/session_{data['robot_id']}_{data['session_id']}.json"
        )
        with open(filename, "w") as f:
            json.dump(data, f, indent=2)

        print(f"Generated raw session log: {filename}")