# Adaptive Palletizing Physical AI

> **UR10 robot palletizing in NVIDIA Isaac Sim 4.2.0 with LeRobot AI inference + NVIDIA Replicator SDG**

A high-fidelity palletizing simulation featuring a Universal Robots arm (UR10) that picks and stacks bins onto a pallet. The system supports scripted IK-based data collection, AI-driven inference using pre-trained LeRobot policies, and contact-triggered Synthetic Data Generation (SDG) using NVIDIA Replicator for annotated training datasets.

![Isaac Sim](https://img.shields.io/badge/Isaac_Sim-4.2.0-76B900?logo=nvidia)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python)
![LeRobot](https://img.shields.io/badge/LeRobot-0.4.3-FF6F00)
![Replicator](https://img.shields.io/badge/NVIDIA_Replicator-SDG-76B900?logo=nvidia)
![License](https://img.shields.io/badge/License-MIT-blue)

---

## Features

| Feature | Details |
|---------|---------|
| **Renderer** | RayTracedLighting at 30 FPS cap (FXAA, OptiX disabled for RTX 5070) |
| **Robot (UR10)** | 6-DOF with NVIDIA BinStacking Cortex controller + LeRobot AI override |
| **Gripper** | Low-level `Surface_Gripper` API |
| **Wrist Camera** | 512×512 Replicator render product on `tool0/wrist_camera` for policy inference |
| **SDG Pipeline** | PhysX `overlap_box` contact detection → path-traced snapshot (16 SPP, 4 rt_subframes) |
| **Annotations** | RGB + instance segmentation masks + JSON semantic mappings per contact event |
| **AI** | LeRobot ACT/Diffusion policy inference (CPU-only, compatible with RTX 5070 sm\_120) |
| **Data Recording** | LeRobot-compatible episode dataset (joint states, images, actions) |

---

## Project Structure

```
adaptive_palletizing/
├── README.md                       # This file
├── RUN_COMMANDS.md                 # Detailed CLI reference
├── scripts/
│   ├── install_lerobot.sh          # Script to install LeRobot dependencies
│   ├── palletizing_sdg.py          # UR10 Replicator SDG demo
│   └── final_ur10_sdg_brain.py     # ★ Integrated UR10 + LeRobot + SDG pipeline
└── sdg_samples/                    # Sample outputs from SDG scripts
    ├── README.md                   # SDG Samples info
    ├── palletizing_demo/           # SDG output from palletizing_sdg.py
    └── ur10_brain/                 # SDG output from final_ur10_sdg_brain.py
```

---

## Prerequisites

- **NVIDIA GPU** with driver ≥ 535 (tested on RTX 5070, 12 GB VRAM)
- **Docker** with NVIDIA Container Toolkit
- **Isaac Sim 4.2.0** Docker image: `nvcr.io/nvidia/isaac-sim:4.2.0`
- **X11** for GUI mode (`xhost +local:docker`)

---

## Quick Start

### 1. Start the Docker Container

```bash
xhost +local:docker

docker run -d \
  --name isaac-sim \
  --gpus all \
  --network host \
  -e DISPLAY=:1 \
  -e OMNI_KIT_ALLOW_ROOT=1 \
  -e ACCEPT_EULA=Y \
  -v /home/urk24cs1059/Documents/adaptive_palletizing:/root/project \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  --entrypoint bash \
  nvcr.io/nvidia/isaac-sim:4.2.0 \
  -c "tail -f /dev/null"
```

### 2. (Optional) Copy nvoptix.bin for OptiX support

```bash
docker exec isaac-sim mkdir -p /usr/share/nvidia
docker cp /usr/share/nvidia/nvoptix.bin isaac-sim:/usr/share/nvidia/nvoptix.bin
```

### 3. Run the Integrated UR10 SDG Brain (headless — recommended)

```bash
docker exec -d isaac-sim bash -c 'cd /root/project && \
  OMNI_KIT_ALLOW_ROOT=1 /isaac-sim/isaac-sim.sh --headless --no-window \
  --allow-root --exec /root/project/scripts/final_ur10_sdg_brain.py \
  > /root/project/brain_run.log 2>&1; echo "EXIT:$?" >> /root/project/brain_run.log'
```

### 4. Run with GUI

```bash
xhost +local:docker
docker exec -d isaac-sim bash -c 'cd /root/project && DISPLAY=:1 \
  OMNI_KIT_ALLOW_ROOT=1 /isaac-sim/isaac-sim.sh --allow-root \
  --exec /root/project/scripts/final_ur10_sdg_brain.py \
  > /root/project/brain_gui.log 2>&1; echo "EXIT:$?" >> /root/project/brain_gui.log'
```

### 5. Monitor Progress

```bash
# Live log tail
strings /root/project/brain_run.log | grep -E "\[SDG\]|\[Main\]|\[UR10\]" | tail -20

# Check SDG output files
ls _out_ur10_sdg_brain/
```

### 6. Install LeRobot (for AI inference mode)

```bash
docker exec isaac-sim bash /root/project/scripts/install_lerobot.sh
```

---

## How It Works

### UR10 Integrated SDG Brain (`final_ur10_sdg_brain.py`)

```
BinStacking loads → UR10 Controller init → Wrist Camera init
  → SDG Pipeline starts (PhysX overlap_box tick subscription)
  → [bin contact detected] → timeline pause → path-traced snapshot
  → material restore → timeline resume → next bin
```

1. Loads the official NVIDIA **BinStacking** palletizing stage (12 bins)
2. **SDG contact detection** — `overlap_box` query fires every physics tick; pauses sim on bin-pallet/bin-bin contact
3. **Two snapshot scenarios**:
   - **Bin-flip**: randomised sphere lights + camera positions (4 RGB + 4 segmentation frames)
   - **Pallet**: material randomisation on bins/pallet + BasicWriter (4 RGB + instance seg + JSON mappings)
4. **LeRobot AI** — loads ACT or Diffusion policy from HuggingFace; drives UR10 joints live (falls back to Cortex if no policy)
5. All captures written to `_out_ur10_sdg_brain/`

### AI Inference (`--mode infer`)

1. Loads a pre-trained **LeRobot** policy (ACT or Diffusion) from HuggingFace
2. Each step: 512×512 wrist camera image + 7 joint positions → policy → target joints
3. Runs on **CPU** (RTX 5070 sm\_120 incompatible with PyTorch 2.4.0+cu118)

---

## CLI Reference

### `final_ur10_sdg_brain.py`

| Flag | Default | Description |
|------|---------|-------------|
| `--mode` | `infer` | `infer` = LeRobot AI drives UR10, `collect` = record dataset |
| `--model` | `lerobot/act_aloha_sim_insertion_human` | HuggingFace model repo ID |
| `--episodes` | `3` | Number of episodes to record (collect mode) |
| `--max-steps` | `2000` | Max simulation steps per run |
| `--captures` | `12` | Max SDG snapshots to capture |
| `--output` | `/root/project/data` | Dataset output directory |

### `palletizing_sdg.py`

| Flag | Default | Description |
|------|---------|-------------|
| `--headless` | `False` | Run without GUI |

---

## Key Technical Decisions

### SDG Contact Detection (PhysX overlap_box)

A `overlap_box` query fires every physics tick against the active bin's bounding box. When it hits the pallet mesh or another placed bin, the timeline pauses and a Replicator snapshot coroutine is `asyncio.ensure_future()`'d:

```python
get_physx_scene_query_interface().overlap_box(
    carb.Float3(extent),
    carb.Float3(origin),
    carb.Float4(quat),
    self._on_overlap_hit,
    False,
)
```

### RTX 5070 Compatibility

- **GPU rendering**: Works perfectly (Isaac Sim uses its own renderer)
- **OptiX denoiser**: Disabled — `sm_120` missing from nvoptix.bin index
- **PyTorch CUDA**: Fatal crash — `sm_120` not supported by `cu118`. All inference hardcoded to `device="cpu"`
- **Path-tracing SDG**: 16 SPP, 4 rt_subframes (reduced from 64/32 to avoid OOM kill on 12 GB VRAM)

---

## SDG Output Format

### Bin-flip scenario (`annot_bin_N/`)

| File | Description |
|------|-------------|
| `rgb_0.png … rgb_N.png` | Path-traced RGB (512×512 RGBA) |
| `is_0.png … is_N.png` | Colorised instance segmentation mask |
| `is_info_N.json` | Semantic mapping JSON |

### Pallet scenario (`writer_bin_N/`)

| File | Description |
|------|-------------|
| `rgb_0000.png … rgb_000N.png` | Path-traced RGB (512×512) |
| `instance_segmentation_000N.png` | Colorised instance segmentation |
| `instance_segmentation_mapping_000N.json` | Instance ID → prim path |
| `instance_segmentation_semantics_mapping_000N.json` | Instance ID → semantic label |
| `metadata.txt` | Replicator writer metadata |

## Output Data Format (LeRobot episodes)

Each recorded episode contains:

| Key | Shape | Type | Description |
|-----|-------|------|-------------|
| `observation.state` | N×6 | float32 | Joint positions (rad) |
| `observation.velocity` | N×6 | float32 | Joint velocities |
| `observation.image` | N×512×512×3 | uint8 | Wrist camera RGB |
| `action` | N×7 | float32 | Target joint positions |
| `observation.gripper` | N×1 | float32 | Gripper state (0/1) |
| `timestamp` | N | float64 | Simulation timestamps |

---

## Tested Results

### UR10 SDG Brain (`final_ur10_sdg_brain.py`) — headless

```
[RTX]  Performance settings applied (OptiX off, 30 FPS cap, ROS2 off)
[UR10] Initialized — 6 DOF at /World/Ur10Table/ur10
[Camera] Wrist camera ready at /World/Ur10Table/ur10/tool0/wrist_camera
[SDG]  Found bin_0 at /World/Ur10Table/bins/bin_0
[SDG]  Bin extent: (0.099, 0.148, 0.080)
[SDG]  Pipeline started ✔
[SDG]  Bin-flip snapshot — bin 0       ← triggered at bin-flip contact
[SDG]  Pallet snapshot — bin 0         ← triggered at pallet contact
[SDG]  Restoring material on /World/Ur10Table/pallet/Xform/Mesh_015
[SDG]  Moving to bin 1
[Main] Done.  Total SDG captures: 2
```

**Output**: `_out_ur10_sdg_brain/annot_bin_0/` (6 files) + `_out_ur10_sdg_brain/writer_bin_0/` (13 files)

---

## Team

**25KIDS631** — Adaptive Palletization  
Karunya Institute of Technology and Sciences

## License

MIT
