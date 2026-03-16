# Adaptive Palletizing Physical AI — Run Commands

## Quick Start

### 1. Start the Docker Container
```bash
# Allow X11 display access for GUI mode
xhost +local:docker

# Start Isaac Sim container
docker run --rm -it -d \
  --name isaac-sim \
  --gpus all \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v $HOME/Documents/adaptive_palletizing:/root/project \
  -e ACCEPT_EULA=Y \
  --shm-size=4g \
  nvcr.io/nvidia/isaac-sim:4.2.0 bash
```

### 2. Install LeRobot Dependencies (required each container start with --rm)
```bash
docker exec isaac-sim bash /root/project/scripts/install_lerobot.sh
```

### 3. Run AI Inference (LeRobot policy drives the UR10)
```bash
# GUI mode (default) — see the robot move in Isaac Sim viewport
docker exec isaac-sim /isaac-sim/python.sh \
  /root/project/scripts/final_ur10_sdg_brain.py \
  --episodes 1 --max-steps 200

# Headless mode — faster, no GUI window
docker exec isaac-sim /isaac-sim/python.sh \
  /root/project/scripts/final_ur10_sdg_brain.py \
  --headless --episodes 1 --max-steps 200

# Specify a different model
docker exec isaac-sim /isaac-sim/python.sh \
  /root/project/scripts/final_ur10_sdg_brain.py \
  --model lerobot/act_aloha_sim_insertion_human \
  --episodes 3 --max-steps 500
```

### 4. Collect Training Data (scripted pick-and-place)
```bash
docker exec isaac-sim /isaac-sim/python.sh \
  /root/project/scripts/final_ur10_sdg_brain.py \
  --mode collect --headless --episodes 10
```

---

## CLI Reference

| Flag | Default | Description |
|------|---------|-------------|
| `--mode` | `infer` | `infer` = AI policy drives robot; `collect` = scripted data recording |
| `--model` | `lerobot/act_aloha_sim_insertion_human` | HuggingFace model repo ID |
| `--gui` | `True` | Run with Isaac Sim GUI (default) |
| `--headless` | `False` | Run without GUI (overrides --gui) |
| `--episodes` | `3` | Number of episodes to run |
| `--max-steps` | `3000` | Maximum simulation steps per episode |
| `--output` | `/root/project/data` | Output directory for recorded datasets |

---

## How It Works

### Inference Mode (`--mode infer`)
1. Loads a pre-trained LeRobot policy (ACT or Diffusion) from HuggingFace
2. Each simulation step:
   - Reads wrist camera image (640×480 RGB)
   - Reads UR10 joint positions (6 joints)
   - Feeds both to the AI policy → gets target joint positions
   - Applies `robot.set_joint_positions(target_joints)` to drive the UR10
3. Records all data to npz/hdf5 for analysis

### Collect Mode (`--mode collect`)
1. Runs a scripted pick-and-place state machine
2. Records joint positions, velocities, actions, images per frame
3. Saves LeRobot-compatible datasets for training custom policies

---

## Compatible Models

| Model | Type | Joints | Notes |
|-------|------|--------|-------|
| `lerobot/act_aloha_sim_insertion_human` | ACT | 14 (ALOHA dual-arm) | Default, maps first 6 to UR10 |
| `lerobot/diffusion_pusht` | Diffusion | 2 (PushT) | 2D pusher, maps to first 2 joints |

> **Note**: These pre-trained models were trained on different tasks. The robot
> will move but won't perform meaningful palletizing until you train a custom
> policy on collected data from `--mode collect`.

---

## Output Data Structure

```
data/
├── dataset_info.json
├── episode_0000/
│   ├── data.npz (or data.hdf5)
│   └── metadata.json
├── episode_0001/
│   ├── data.npz
│   └── metadata.json
└── ...
```

Each episode contains:
- `observation.state` — joint positions (N×6 float32)
- `observation.velocity` — joint velocities (N×6 float32)
- `observation.image` — wrist camera frames (N×480×640×3 uint8)
- `action` — joint targets sent to robot (N×6 float32)
- `observation.gripper` — gripper state (N×1 float32)
- `timestamp` — timestamps (N float64)

---

## Technical Notes

- **GPU**: RTX 5070 (sm_120) is not supported by PyTorch 2.4.0+cu118 in the
  container. AI inference runs on **CPU** (still achieves 40-64 fps).
- **Isaac Sim GPU rendering** works fine — only PyTorch inference uses CPU.
- **SSL**: Docker container uses SSL workaround for HuggingFace downloads.
- **Memory**: GUI mode needs ~12GB RAM. Use `--headless` for lower memory.

---

## Tested Results

```
[Ep 1] frame     0 | joints[0:3]=[2.115e-06 4.467e-03 2.851e-04]  (home)
[Ep 1] frame    50 | joints[0:3]=[ 0.278  0.320 -0.550]           (moving)
[Ep 1] frame   100 | joints[0:3]=[ 0.271  0.358 -0.622]           (moving)
[Ep 1] frame   150 | joints[0:3]=[ 0.559  0.479 -1.025]           (moving)
[Ep 1] Done: 200 steps in 4.8s (42 fps)                           (GUI mode)
```
