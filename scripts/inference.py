"""Run trained BC policy on the real SO101 robot.

Usage (from the project root):
    python scripts/inference.py --port COM3 --camera-index 0

Arguments:
    --port          Serial port for the SO101 follower arm (e.g. COM3, COM4)
    --camera-index  OpenCV camera index for the front camera (usually 0 or 1)
    --robot-id      Calibrated robot id (default: toasty_follower)
    --model-dir     Path to training output dir (default: latest in outputs/)
    --fps           Control frequency (default: 15 — smoother than 30 for BC)
    --episode-time  Seconds to run per episode (default: 30)
    --episodes      Number of episodes to run (default: 1)
    --max-delta     Max joint movement per step in degrees, safety limit (default: 20)
    --smoothing     EMA smoothing factor 0.0–1.0. Lower = smoother but slower.
                    0.0 = fully smooth (no change), 1.0 = no smoothing. (default: 0.5)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from robotics_policy_bc_pickplace import PickPlaceBCConfig, PickPlaceBCModel
from robotics_policy_bc_pickplace.processor_pickplace_bc import NormStats

# Joint order must match the dataset feature order
JOINT_KEYS = [
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
]


def find_latest_model_dir(base: str = "outputs/bc_pickplace") -> Path:
    runs = sorted(Path(base).iterdir(), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise FileNotFoundError(f"No training runs found in {base}")
    return runs[-1]


def load_model_and_stats(model_dir: Path, device: torch.device):
    with open(model_dir / "config.json") as f:
        cfg_dict = json.load(f)
    with open(model_dir / "norm_stats.json") as f:
        ns = json.load(f)

    config = PickPlaceBCConfig(**{k: v for k, v in cfg_dict.items()})
    model = PickPlaceBCModel(config).to(device)
    model.load_state_dict(torch.load(model_dir / "best_model.pt", map_location=device))
    model.eval()

    norm_stats = {
        "state":  NormStats(torch.tensor(ns["state_mean"]),  torch.tensor(ns["state_std"])),
        "action": NormStats(torch.tensor(ns["action_mean"]), torch.tensor(ns["action_std"])),
    }
    return model, norm_stats


def obs_to_tensors(obs: dict, norm_stats: dict, device: torch.device):
    """Convert robot observation dict to normalised model inputs."""
    # Image: numpy uint8 (H, W, 3) → float32 (1, 3, H, W) in [0, 1]
    img = obs["front"]                                  # (H, W, 3) uint8
    img_t = torch.from_numpy(img).float() / 255.0      # (H, W, 3) [0,1]
    img_t = img_t.permute(2, 0, 1).unsqueeze(0)        # (1, 3, H, W)

    # State: collect joints in the correct order
    state = torch.tensor([obs[k] for k in JOINT_KEYS], dtype=torch.float32)
    state_n = norm_stats["state"].normalize(state).unsqueeze(0)  # (1, 6)

    return img_t.to(device), state_n.to(device)


def action_tensor_to_dict(action_t: torch.Tensor, norm_stats: dict) -> dict:
    """Denormalise model output tensor → robot action dict."""
    action = norm_stats["action"].denormalize(action_t.squeeze(0).cpu())
    return {k: action[i].item() for i, k in enumerate(JOINT_KEYS)}


def gpu_warmup(model: PickPlaceBCModel, device: torch.device):
    """Run one dummy forward pass so step 1 is not slow."""
    dummy_img   = torch.zeros(1, 3, 480, 640, device=device)
    dummy_state = torch.zeros(1, 6, device=device)
    with torch.no_grad():
        model(dummy_img, dummy_state)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--port",         required=True,                         help="Serial port, e.g. COM3")
    p.add_argument("--camera-index", type=int,   default=0,                 help="OpenCV camera index")
    p.add_argument("--robot-id",     type=str,   default="toasty_follower", help="Calibrated robot id")
    p.add_argument("--model-dir",    type=str,   default=None,              help="Path to training output dir")
    p.add_argument("--fps",          type=int,   default=15,                help="Control Hz (15 is smoother for BC)")
    p.add_argument("--episode-time", type=float, default=30.0,              help="Seconds per episode")
    p.add_argument("--episodes",     type=int,   default=1)
    p.add_argument("--max-delta",    type=float, default=20.0,              help="Max joint change per step (degrees)")
    p.add_argument("--smoothing",    type=float, default=0.5,
                   help="EMA smoothing 0.0–1.0. Lower=smoother/slower, higher=more responsive. (default: 0.5)")
    return p.parse_args()


def main():
    args = parse_args()

    if not (0.0 <= args.smoothing <= 1.0):
        raise ValueError("--smoothing must be between 0.0 and 1.0")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load model ──────────────────────────────────────────────────────────
    model_dir = Path(args.model_dir) if args.model_dir else find_latest_model_dir()
    print(f"Loading model from: {model_dir}")
    model, norm_stats = load_model_and_stats(model_dir, device)

    print("Warming up GPU...")
    gpu_warmup(model, device)
    print(f"Model ready. FPS={args.fps}  smoothing={args.smoothing}  max-delta={args.max_delta}°")

    # ── Connect to robot ────────────────────────────────────────────────────
    from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    camera_config = {
        "front": OpenCVCameraConfig(
            index_or_path=args.camera_index,
            width=640, height=480, fps=args.fps,
        )
    }
    robot_config = SO101FollowerConfig(
        port=args.port,
        id=args.robot_id,
        cameras=camera_config,
        max_relative_target=args.max_delta,
    )
    robot = SO101Follower(robot_config)

    print(f"Connecting to robot on {args.port} (id={args.robot_id})...")
    robot.connect()
    print("Robot connected.")

    dt = 1.0 / args.fps
    alpha = args.smoothing   # EMA: smoothed = alpha*new + (1-alpha)*prev

    try:
        for episode in range(1, args.episodes + 1):
            print(f"\n=== Episode {episode}/{args.episodes} ===")
            print("Starting in 3 seconds... position the pen now.")
            time.sleep(3.0)

            step = 0
            smoothed_action: dict | None = None   # EMA state, reset each episode
            t_start = time.perf_counter()

            while (time.perf_counter() - t_start) < args.episode_time:
                t_step = time.perf_counter()

                # 1. Get observation from robot
                obs = robot.get_observation()

                # 2. Preprocess → tensors
                img_t, state_t = obs_to_tensors(obs, norm_stats, device)

                # 3. Run model
                with torch.no_grad():
                    action_t = model(img_t, state_t)

                # 4. Denormalise → degrees
                raw_action = action_tensor_to_dict(action_t, norm_stats)

                # 5. EMA smoothing — reduces per-frame jitter
                if smoothed_action is None:
                    smoothed_action = raw_action          # first step: no history
                else:
                    smoothed_action = {
                        k: alpha * raw_action[k] + (1.0 - alpha) * smoothed_action[k]
                        for k in JOINT_KEYS
                    }

                # 6. Send to robot
                robot.send_action(smoothed_action)

                step += 1

                # 7. Sleep remainder of timestep
                elapsed = time.perf_counter() - t_step
                sleep_time = dt - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
                elif step > 1:   # skip warning for step 1 (camera init)
                    print(f"  [warn] step {step} over budget by {-sleep_time*1000:.1f}ms")

            print(f"Episode {episode} complete ({step} steps).")

            if episode < args.episodes:
                input("Press Enter to start next episode...")

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        robot.disconnect()
        print("Robot disconnected.")


if __name__ == "__main__":
    main()
