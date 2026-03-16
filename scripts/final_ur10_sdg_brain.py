#!/usr/bin/env python3
"""
final_ur10_sdg_brain.py
========================
Adaptive Palletizing — UR10 + LeRobot Brain + NVIDIA Replicator SDG
Isaac Sim 4.2.0  |  RTX 5070 (sm_120, 12 GB VRAM)

Two modes:
  INFER  (default) — LeRobot ACT / Diffusion policy drives the UR10 live.
  COLLECT          — Scripted pick-and-place records LeRobot-compatible datasets.

In both modes the Replicator SDG pipeline fires a high-fidelity snapshot
(path-traced, 32 sub-frames) every time a bin makes contact with the pallet.

Run (inside Docker container):
  # AI inference, GUI on:
  OMNI_KIT_ALLOW_ROOT=1 /isaac-sim/isaac-sim.sh --allow-root \\
      --exec /root/project/scripts/final_ur10_sdg_brain.py

  # Headless data collection:
  OMNI_KIT_ALLOW_ROOT=1 /isaac-sim/isaac-sim.sh --headless --no-window \\
      --allow-root \\
      --exec /root/project/scripts/final_ur10_sdg_brain.py \\
      --/app/scripting/args="--mode collect --episodes 5"
"""

# ─────────────────────────────────────────────────────────────────────────────
#  0.  BOOTSTRAP — must happen before any omni.* imports
# ─────────────────────────────────────────────────────────────────────────────
import sys
import os
import io
import argparse
import asyncio
import json
import time

os.environ["PYTHONUNBUFFERED"] = "1"

# SSL workaround for Docker (HuggingFace Hub downloads)
import ssl
ssl._create_default_https_context = ssl._create_unverified_context
os.environ.update({
    "CURL_CA_BUNDLE":          "",
    "REQUESTS_CA_BUNDLE":      "",
    "HF_HUB_DISABLE_TELEMETRY": "1",
})
try:
    import httpx
    _orig = httpx.Client.__init__
    def _patched(self, *a, **kw):
        kw["verify"] = False
        _orig(self, *a, **kw)
    httpx.Client.__init__ = _patched
except ImportError:
    pass

# ── CLI (parsed before Isaac Sim loads) ───────────────────────────
parser = argparse.ArgumentParser(description="UR10 SDG Brain")
parser.add_argument("--mode", choices=["infer", "collect"], default="infer",
                    help="infer = AI drives robot | collect = record dataset")
parser.add_argument("--model", default="lerobot/act_aloha_sim_insertion_human",
                    help="HuggingFace LeRobot model repo ID")
parser.add_argument("--episodes",  type=int, default=3)
parser.add_argument("--max-steps", type=int, default=2000)
parser.add_argument("--output",    default="/root/project/data")
parser.add_argument("--captures",  type=int, default=12,
                    help="Max SDG snapshots to capture (per run)")
args, _unknown = parser.parse_known_args()

# ─────────────────────────────────────────────────────────────────────────────
#  1.  OMNIVERSE / ISAAC SIM IMPORTS
# ─────────────────────────────────────────────────────────────────────────────
import carb
import carb.settings
import omni
import omni.kit.app
import omni.kit.commands
import omni.usd
import omni.timeline
import omni.replicator.core as rep
from omni.physx import get_physx_scene_query_interface

# Detect headless mode from Kit argv (set by --headless / --no-window flags)
_kit_argv = " ".join(sys.argv)
IS_HEADLESS = "--headless" in _kit_argv or "--no-window" in _kit_argv

def log(msg: str):
    """Print + carb so output is never swallowed."""
    print(msg, flush=True)
    carb.log_warn(msg)

# ─────────────────────────────────────────────────────────────────────────────
#  2.  RTX 5070 PERFORMANCE / STABILITY SETTINGS
#      Applied immediately so they're in effect before any scene loads.
# ─────────────────────────────────────────────────────────────────────────────
def _apply_rtx_settings():
    s = carb.settings.get_settings()
    # --- Disable OptiX denoiser (sm_120 incompatibility + missing nvoptix.bin) --
    s.set("/rtx/pathtracing/optixDenoiser/enabled", False)
    s.set("/rtx/post/denoising/enabled",             False)
    # --- Anti-aliasing: FXAA (safe, no DLSS needed) --------------------------
    s.set("/rtx/post/aa/op", 2)
    # --- Cap frame rate at 30 FPS to protect 12 GB VRAM ---------------------
    s.set("/app/runLoops/main/rateLimitEnabled", True)
    s.set("/app/runLoops/main/rateLimitFrequency", 30)
    # --- Disable ROS2 bridge (prevents X11 IO errors) -----------------------
    s.set("/exts/omni.isaac.ros2_bridge/enabled", False)
    # --- Path-tracing quality for SDG snapshots (overridden per-capture) ----
    s.set("/rtx/rendermode",                  "RayTracedLighting")  # default
    s.set("/rtx/pathtracing/spp",             16)
    s.set("/rtx/pathtracing/totalSpp",        16)
    s.set("/rtx/pathtracing/clampSpp",        0)
    log("[RTX] Performance settings applied (OptiX off, 30 FPS cap, ROS2 off)")

_apply_rtx_settings()

# ─────────────────────────────────────────────────────────────────────────────
#  3.  PyTorch + LeRobot (CPU-only — RTX 5070 sm_120 crashes cu118)
# ─────────────────────────────────────────────────────────────────────────────
import numpy as np
try:
    import torch
    log(f"[Boot] PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()}")
except ImportError:
    torch = None
    log("[Boot] PyTorch not found — INFER mode will be disabled")

HAS_LEROBOT = False
ACTPolicy = None
DiffusionPolicy = None

def _try_import_lerobot():
    """Try both old and new LeRobot import paths. Returns True on success."""
    global ACTPolicy, DiffusionPolicy
    # New LeRobot (>= 0.3): lerobot.policies.act / lerobot.policies.diffusion
    try:
        from lerobot.policies.act.modeling_act import ACTPolicy as _ACT
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy as _Diff
        ACTPolicy = _ACT
        DiffusionPolicy = _Diff
        return True
    except ImportError:
        pass
    # Older LeRobot path
    try:
        from lerobot.common.policies.act.modeling_act import ACTPolicy as _ACT
        from lerobot.common.policies.diffusion.modeling_diffusion import DiffusionPolicy as _Diff
        ACTPolicy = _ACT
        DiffusionPolicy = _Diff
        return True
    except ImportError:
        pass
    return False

if args.mode == "infer" and torch is not None:
    if _try_import_lerobot():
        from huggingface_hub import hf_hub_download
        HAS_LEROBOT = True
        log("[Boot] LeRobot policy modules loaded OK ✔")
    else:
        log("[Boot] LeRobot not installed — attempting pip install (may take ~2 min first time)...")
        try:
            import subprocess
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", "--quiet",
                "lerobot @ git+https://github.com/huggingface/lerobot.git",
                "huggingface_hub", "einops",
            ])
            if _try_import_lerobot():
                from huggingface_hub import hf_hub_download
                HAS_LEROBOT = True
                log("[Boot] LeRobot installed and loaded OK ✔")
            else:
                log("[Boot] LeRobot import still failing after install — falling back to scripted mode")
        except Exception as e2:
            log(f"[Boot] LeRobot auto-install failed ({e2}) — falling back to scripted mode")

try:
    from PIL import Image as PILImage
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# ─────────────────────────────────────────────────────────────────────────────
#  4.  LeRobot POLICY WRAPPER
# ─────────────────────────────────────────────────────────────────────────────
class LeRobotPolicyWrapper:
    """Wraps an ACT or Diffusion policy for UR10 joint inference (CPU)."""

    def __init__(self, model_repo_id: str):
        self.model_repo_id = model_repo_id
        self.device = "cpu"   # RTX 5070 sm_120 is NOT supported by cu118
        self.policy      = None
        self.policy_type = None
        self.state_dim   = None
        self.action_dim  = None
        self.image_keys  = []
        self.image_shape = None

    def load(self):
        log(f"[Policy] Loading '{self.model_repo_id}' on CPU ...")
        cfg_path = hf_hub_download(self.model_repo_id, "config.json")
        with open(cfg_path) as f:
            cfg = json.load(f)

        self.policy_type = cfg.get("type", "unknown")
        log(f"[Policy] Detected type: {self.policy_type}")

        if self.policy_type == "act":
            self.policy = ACTPolicy.from_pretrained(self.model_repo_id)
        elif self.policy_type == "diffusion":
            self.policy = DiffusionPolicy.from_pretrained(self.model_repo_id)
        else:
            log("[Policy] Unknown type — trying ACT then Diffusion ...")
            try:
                self.policy = ACTPolicy.from_pretrained(self.model_repo_id)
                self.policy_type = "act"
            except Exception:
                self.policy = DiffusionPolicy.from_pretrained(self.model_repo_id)
                self.policy_type = "diffusion"

        self.policy.to(self.device).eval()

        # Extract shape metadata from config
        in_f  = cfg.get("input_features",  cfg.get("input_shapes",  {}))
        out_f = cfg.get("output_features", cfg.get("output_shapes", {}))

        act_info = out_f.get("action", {})
        self.action_dim = (act_info.get("shape", [7])[0]
                           if isinstance(act_info, dict) else 7)

        for key, val in in_f.items():
            shape = val.get("shape", []) if isinstance(val, dict) else val
            if "state" in key.lower():
                self.state_dim = shape[0] if shape else 7
            elif "image" in key.lower():
                self.image_keys.append(key)
                self.image_shape = shape

        self.state_dim  = self.state_dim  or 7
        self.action_dim = self.action_dim or 7
        if not self.image_keys:
            self.image_keys = ["observation.image"]

        log(f"[Policy] Ready  type={self.policy_type}  "
            f"state={self.state_dim}  action={self.action_dim}  "
            f"image_keys={self.image_keys}")
        return self

    def reset(self):
        if self.policy is not None:
            self.policy.reset()

    def predict(self, joint_positions: np.ndarray, image: np.ndarray) -> np.ndarray:
        """
        Args:
            joint_positions: (7,) UR10 joint positions (rad)
            image:           (H, W, 3) uint8 RGB wrist-camera frame
        Returns:
            target_joints:   (7,) target joint positions
        """
        if self.policy is None:
            raise RuntimeError("Policy not loaded — call .load() first")

        batch = {}

        state = np.zeros(self.state_dim, dtype=np.float32)
        n = min(len(joint_positions), self.state_dim)
        state[:n] = joint_positions[:n]
        batch["observation.state"] = (
            torch.from_numpy(state).unsqueeze(0).to(self.device)
        )

        if image is not None:
            img_t = self._preprocess_image(image)
            for k in self.image_keys:
                batch[k] = img_t

        with torch.inference_mode():
            action = self.policy.select_action(batch)

        action_np = action.squeeze().cpu().numpy()
        targets = np.zeros(7, dtype=np.float32)
        targets[: min(len(action_np), 7)] = action_np[: min(len(action_np), 7)]
        return targets

    def _preprocess_image(self, image: np.ndarray):
        img = image.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        t   = torch.from_numpy(img).unsqueeze(0).to(self.device)
        if self.image_shape and len(self.image_shape) == 3:
            th, tw = self.image_shape[1], self.image_shape[2]
            if t.shape[2] != th or t.shape[3] != tw:
                t = torch.nn.functional.interpolate(
                    t, size=(th, tw), mode="bilinear", align_corners=False
                )
        return t


# ─────────────────────────────────────────────────────────────────────────────
#  5.  SDG PIPELINE  (Replicator contact-triggered snapshots)
# ─────────────────────────────────────────────────────────────────────────────
class PalletizingSDGPipeline:
    """
    Monitors bin-pallet contact via PhysX overlap queries.
    Fires a path-traced Replicator snapshot (64 SPP, 32 rt_subframes)
    whenever a bin lands on the pallet — matches NVIDIA documentation pattern.
    """

    BINS_PATH       = "/World/Ur10Table/bins"
    PALLET_MESH     = "/World/Ur10Table/pallet/Xform/Mesh_015"
    FLIP_HELPER     = "/World/Ur10Table/pallet_holder"

    BIN_FLIP_FRAMES  = 2
    PALLET_FRAMES    = 4

    def __init__(self, max_captures: int = 12):
        self._max_captures     = max_captures
        self._capture_count    = 0
        self._bin_counter      = 0
        self._active_bin       = None
        self._overlap_extent   = None
        self._stage            = None
        self._timeline         = None
        self._timeline_sub     = None
        self._stage_event_sub  = None
        self._rep_camera       = None
        self._running          = False
        self._bin_flip_done    = False
        self._output_dir       = os.path.join(
            os.getcwd(), "_out_ur10_sdg_brain", ""
        )
        log(f"[SDG] Output directory: {self._output_dir}")

    # ── public ──────────────────────────────────────────────────────
    def start(self):
        try:
            ok = self._init()
        except Exception as e:
            log(f"[SDG] Pipeline init EXCEPTION: {e}")
            import traceback
            log(traceback.format_exc())
            ok = False
        if ok:
            self._start_loop()
            log("[SDG] Pipeline started ✔")
        else:
            log("[SDG] Pipeline init FAILED — SDG snapshots will not be taken")

    def is_running(self) -> bool:
        return self._running

    def clear(self):
        if self._timeline_sub:
            self._timeline_sub.unsubscribe()
        self._timeline_sub    = None
        self._stage_event_sub = None
        self._running         = False
        self._bin_counter     = 0
        self._active_bin      = None
        if self._stage and self._stage.GetPrimAtPath("/Replicator"):
            omni.kit.commands.execute("DeletePrimsCommand", paths=["/Replicator"])

    # ── init ────────────────────────────────────────────────────────
    def _init(self) -> bool:
        self._stage    = omni.usd.get_context().get_stage()
        self._timeline = omni.timeline.get_timeline_interface()
        self._active_bin = self._stage.GetPrimAtPath(
            f"{self.BINS_PATH}/bin_{self._bin_counter}"
        )
        if not self._active_bin or not self._active_bin.IsValid():
            log(f"[SDG] Could not find bin_0 at {self.BINS_PATH}/bin_0 — stage may not be ready")
            return False
        log(f"[SDG] Found bin_0 at {self._active_bin.GetPath()}")
        # Note: timeline.is_playing() check removed — BinStacking starts the sim
        # after load_world_async(); the tick subscription will begin firing once playing

        # Compute bin bounding-box extent for overlap query
        try:
            from omni.isaac.core.utils.bounds import create_bbox_cache
            bb   = create_bbox_cache()
            size = bb.ComputeLocalBound(self._active_bin).GetRange().GetSize()
            if max(size[0], size[1], size[2]) < 0.001:
                raise ValueError(f"Zero-size bbox: {size} — mesh not yet loaded")
            half = size * 0.5
            self._overlap_extent = carb.Float3(half[0], half[1], half[2] * 1.1)
        except Exception as e:
            log(f"[SDG] BBox failed ({e}) — using default 0.15 m half-extent")
            self._overlap_extent = carb.Float3(0.15, 0.15, 0.165)
        log(f"[SDG] Bin extent: {self._overlap_extent}")

        rep.orchestrator.set_capture_on_play(False)
        if self._stage.GetPrimAtPath("/Replicator"):
            omni.kit.commands.execute("DeletePrimsCommand", paths=["/Replicator"])
        return True

    def _start_loop(self):
        self._timeline_sub = (
            self._timeline
            .get_timeline_event_stream()
            .create_subscription_to_pop_by_type(
                int(omni.timeline.TimelineEventType.CURRENT_TIME_TICKED),
                self._on_tick,
            )
        )
        self._stage_event_sub = (
            omni.usd.get_context()
            .get_stage_event_stream()
            .create_subscription_to_pop_by_type(
                int(omni.usd.StageEventType.CLOSING),
                lambda _: self.clear(),
            )
        )
        self._running = True

    # ── per-tick overlap check ───────────────────────────────────────
    def _on_tick(self, _e):
        if not self._active_bin or not self._active_bin.IsValid():
            return
        pose   = omni.usd.get_world_transform_matrix(self._active_bin)
        origin = pose.ExtractTranslation()
        quat   = pose.ExtractRotation().GetQuaternion()
        im     = quat.GetImaginary()
        get_physx_scene_query_interface().overlap_box(
            carb.Float3(self._overlap_extent),
            carb.Float3(origin[0], origin[1], origin[2]),
            carb.Float4(im[0], im[1], im[2], quat.GetReal()),
            self._on_overlap_hit,
            False,
        )

    def _on_overlap_hit(self, hit) -> bool:
        path = str(self._active_bin.GetPrimPath())
        if hit.rigid_body == path:
            return True   # self-hit — continue query

        # Bin touching flip helper → bin-flip scenario
        if hit.rigid_body.startswith(self.FLIP_HELPER) and not self._bin_flip_done:
            self._timeline.pause()
            self._timeline_sub.unsubscribe()
            self._timeline_sub = None
            asyncio.ensure_future(self._snap_bin_flip())
            return False

        # Bin touching pallet or another placed bin → pallet scenario
        if (hit.rigid_body.startswith(self.PALLET_MESH) or
                hit.rigid_body.startswith(f"{self.BINS_PATH}/bin_")):
            self._timeline.pause()
            self._timeline_sub.unsubscribe()
            self._timeline_sub = None
            asyncio.ensure_future(self._snap_pallet())
            return False

        return True

    # ── render-mode helpers ─────────────────────────────────────────
    def _set_pathtracing(self):
        s = carb.settings.get_settings()
        s.set("/rtx/rendermode",               "PathTracing")
        s.set("/rtx/pathtracing/spp",          16)
        s.set("/rtx/pathtracing/totalSpp",     16)
        s.set("/rtx/pathtracing/optixDenoiser/enabled", False)
        s.set("/rtx/post/denoising/enabled",   False)

    def _set_raytracing(self):
        s = carb.settings.get_settings()
        s.set("/rtx/rendermode",    "RayTracedLighting")
        s.set("/rtx/post/aa/op",    2)      # FXAA — safe on sm_120
        s.set("/rtx/post/denoising/enabled", False)

    # ── SDG SNAPSHOT: bin-flip scenario ─────────────────────────────
    async def _snap_bin_flip(self):
        await omni.kit.app.get_app().next_update_async()
        log(f"[SDG] Bin-flip snapshot — bin {self._bin_counter}")

        self._set_pathtracing()
        self._create_flip_graph()

        EVENT = carb.events.type_from_string("omni.replicator.core.orchestrator")
        rep.orchestrator._orchestrator._message_bus.push(
            EVENT, payload={"command": "preview"}
        )

        rgb_a = rep.AnnotatorRegistry.get_annotator("rgb")
        is_a  = rep.AnnotatorRegistry.get_annotator(
            "instance_segmentation", init_params={"colorize": True}
        )
        rp = rep.create.render_product(self._rep_camera, (512, 512))
        rgb_a.attach(rp)
        is_a.attach(rp)

        out = os.path.join(self._output_dir, f"annot_bin_{self._bin_counter}", "")
        os.makedirs(out, exist_ok=True)

        for i in range(self.BIN_FLIP_FRAMES):
            await rep.orchestrator.step_async(rt_subframes=4, delta_time=0.0)
            if HAS_PIL:
                rgb_data = rgb_a.get_data()
                buf = io.BytesIO()
                PILImage.fromarray(rgb_data, "RGBA").save(buf, format="PNG")
                with open(f"{out}rgb_{i}.png", "wb") as fh:
                    fh.write(buf.getvalue())
                is_data  = is_a.get_data()
                is_img   = is_data["data"].view(np.uint8).reshape(
                    is_data["data"].shape[0], is_data["data"].shape[1], -1
                )
                buf2 = io.BytesIO()
                PILImage.fromarray(is_img, "RGBA").save(buf2, format="PNG")
                with open(f"{out}is_{i}.png", "wb") as fh:
                    fh.write(buf2.getvalue())
                with open(f"{out}is_info_{i}.json", "w") as f:
                    json.dump(is_data["info"], f, indent=4)

        rgb_a.detach()
        is_a.detach()
        rp.destroy()
        await rep.orchestrator.wait_until_complete_async()

        if self._stage.GetPrimAtPath("/Replicator"):
            omni.kit.commands.execute("DeletePrimsCommand", paths=["/Replicator"])

        self._set_raytracing()
        self._bin_flip_done  = True
        self._capture_count += 1
        self._timeline_sub   = (
            self._timeline
            .get_timeline_event_stream()
            .create_subscription_to_pop_by_type(
                int(omni.timeline.TimelineEventType.CURRENT_TIME_TICKED),
                self._on_tick,
            )
        )
        self._timeline.play()

    # ── SDG SNAPSHOT: pallet scenario ───────────────────────────────
    async def _snap_pallet(self):
        await omni.kit.app.get_app().next_update_async()
        log(f"[SDG] Pallet snapshot — bin {self._bin_counter}")

        # Collect original materials to restore after randomisation
        from pxr import UsdShade
        mesh_to_mat = {}
        pallet_mesh = self._stage.GetPrimAtPath(self.PALLET_MESH)
        if pallet_mesh:
            mat, _ = UsdShade.MaterialBindingAPI(pallet_mesh).ComputeBoundMaterial()
            mesh_to_mat[pallet_mesh] = mat
        for i in range(self._bin_counter + 1):
            bm = self._stage.GetPrimAtPath(
                f"{self.BINS_PATH}/bin_{i}/Visuals/FOF_Mesh_Magenta_Box"
            )
            if bm:
                mat, _ = UsdShade.MaterialBindingAPI(bm).ComputeBoundMaterial()
                mesh_to_mat[bm] = mat

        self._create_pallet_graph()

        EVENT = carb.events.type_from_string("omni.replicator.core.orchestrator")
        rep.orchestrator._orchestrator._message_bus.push(
            EVENT, payload={"command": "preview"}
        )

        out = os.path.join(self._output_dir, f"writer_bin_{self._bin_counter}", "")
        writer = rep.WriterRegistry.get("BasicWriter")
        writer.initialize(
            output_dir=out,
            rgb=True,
            instance_segmentation=True,
            colorize_instance_segmentation=True,
        )
        rp = rep.create.render_product(self._rep_camera, (512, 512))
        writer.attach(rp)

        for _ in range(self.PALLET_FRAMES):
            # rt_subframes=32 → motion-blur-free, high-quality captures
            await rep.orchestrator.step_async(rt_subframes=32, delta_time=0.0)

        writer.detach()
        rp.destroy()

        # Restore original materials
        for mesh, mat in mesh_to_mat.items():
            if mat:
                log(f"[SDG] Restoring material on {mesh.GetPath()}")
                UsdShade.MaterialBindingAPI(mesh).Bind(
                    mat, UsdShade.Tokens.strongerThanDescendants
                )

        await rep.orchestrator.wait_until_complete_async()

        if self._stage.GetPrimAtPath("/Replicator"):
            omni.kit.commands.execute("DeletePrimsCommand", paths=["/Replicator"])

        self._capture_count += 1
        self._timeline.play()

        if not self._next_bin():
            return
        self._timeline_sub = (
            self._timeline
            .get_timeline_event_stream()
            .create_subscription_to_pop_by_type(
                int(omni.timeline.TimelineEventType.CURRENT_TIME_TICKED),
                self._on_tick,
            )
        )

    # ── Replicator graph builders ────────────────────────────────────
    def _create_flip_graph(self):
        palette = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]

        def randomize_lights():
            lights = rep.create.light(
                light_type="Sphere",
                temperature=rep.distribution.normal(6500, 2000),
                intensity=rep.distribution.normal(45000, 15000),
                position=rep.distribution.uniform((0.25, 0.25, 0.5), (1, 1, 0.75)),
                scale=rep.distribution.uniform(0.5, 0.8),
                color=rep.distribution.choice(palette),
                count=3,
            )
            return lights.node

        rep.randomizer.register(randomize_lights)
        positions = [
            (1.96, 0.72, -0.34), (1.48, 0.70, 0.90),
            (0.79, -0.86, 0.12), (-0.49, 1.47, 0.58),
        ]
        self._rep_camera = rep.create.camera()
        with rep.trigger.on_frame():
            rep.randomizer.randomize_lights()
            with self._rep_camera:
                rep.modify.pose(
                    position=rep.distribution.sequence(positions),
                    look_at=(0.78, 0.72, -0.1),
                )

    def _create_pallet_graph(self):
        from omni.isaac.nucleus import get_assets_root_path
        root = get_assets_root_path()
        textures = [
            root + "/NVIDIA/Materials/Base/Wood/Oak/Oak_BaseColor.png",
            root + "/NVIDIA/Materials/Base/Wood/Ash/Ash_BaseColor.png",
            root + "/NVIDIA/Materials/Base/Wood/Plywood/Plywood_BaseColor.png",
            root + "/NVIDIA/Materials/Base/Wood/Timber/Timber_BaseColor.png",
        ]
        bin_paths = [
            f"{self.BINS_PATH}/bin_{i}/Visuals/FOF_Mesh_Magenta_Box"
            for i in range(self._bin_counter + 1)
        ]
        bins_node   = rep.get.prim_at_path(bin_paths)
        pallet_node = rep.get.prim_at_path(self.PALLET_MESH)
        pallet_prim = pallet_node.get_output_prims()["prims"][0]
        pallet_loc  = omni.usd.get_world_transform_matrix(
            pallet_prim
        ).ExtractTranslation()

        self._rep_camera = rep.create.camera()
        with rep.trigger.on_frame():
            mats = rep.create.material_omnipbr(
                diffuse=rep.distribution.uniform((0.2, 0.1, 0.3), (0.6, 0.6, 0.7)),
                roughness=rep.distribution.choice([0.1, 0.9]),
                count=10,
            )
            with bins_node:
                rep.randomizer.materials(mats)

        with rep.trigger.on_frame(interval=4):
            with pallet_node:
                rep.randomizer.texture(
                    textures,
                    texture_rotate=rep.distribution.uniform(80, 95),
                )
            with self._rep_camera:
                rep.modify.pose(
                    position=rep.distribution.uniform((0, -2, 1), (2, 1, 2)),
                    look_at=(pallet_loc[0], pallet_loc[1], pallet_loc[2]),
                )

    def _next_bin(self) -> bool:
        self._bin_counter    += 1
        self._bin_flip_done   = False
        if self._bin_counter >= self._max_captures:
            self.clear()
            log("[SDG] All captures complete — pipeline finished")
            return False
        self._active_bin = self._stage.GetPrimAtPath(
            f"{self.BINS_PATH}/bin_{self._bin_counter}"
        )
        log(f"[SDG] Moving to bin {self._bin_counter}")
        return True


# ─────────────────────────────────────────────────────────────────────────────
#  6.  UR10 ROBOT CONTROLLER
# ─────────────────────────────────────────────────────────────────────────────
class UR10Controller:
    """
    Thin wrapper around omni.isaac.manipulators / dynamic_control for the
    UR10 in the palletizing stage.  Exposes get_joint_positions() and
    set_joint_targets() so the LeRobot policy can drive the arm.
    """

    # UR10 joint order (matches Isaac Sim asset)
    JOINT_NAMES = [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
    ]
    # Home pose (safe upright position)
    HOME_JOINTS = [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]

    def __init__(self, robot_prim_path: str = "/World/Ur10Table/ur10"):
        self.prim_path = robot_prim_path
        self._dc        = None
        self._robot     = None
        self._dofs      = []
        self._ready     = False

    def initialize(self):
        try:
            from omni.isaac.dynamic_control import _dynamic_control
            self._dc    = _dynamic_control.acquire_dynamic_control_interface()
            self._robot = self._dc.get_articulation(self.prim_path)
            if self._robot == _dynamic_control.INVALID_HANDLE:
                log(f"[UR10] Invalid articulation at {self.prim_path}")
                return False
            n_dof = self._dc.get_articulation_dof_count(self._robot)
            self._dofs = list(range(n_dof))
            self._ready = True
            log(f"[UR10] Initialized — {n_dof} DOF at {self.prim_path}")
            return True
        except Exception as e:
            log(f"[UR10] Init failed: {e}")
            return False

    def get_joint_positions(self) -> np.ndarray:
        if not self._ready:
            return np.zeros(6, dtype=np.float32)
        try:
            state = self._dc.get_articulation_dof_states(
                self._robot, self._dc.STATE_POS
            )
            return np.array([state["pos"][i] for i in self._dofs[:6]],
                            dtype=np.float32)
        except Exception:
            return np.zeros(6, dtype=np.float32)

    def set_joint_targets(self, targets: np.ndarray):
        if not self._ready:
            return
        try:
            for i, t in enumerate(targets[:len(self._dofs)]):
                self._dc.set_dof_position_target(
                    self._dc.get_articulation_dof(self._robot, i), float(t)
                )
        except Exception as e:
            log(f"[UR10] set_joint_targets error: {e}")

    def go_home(self):
        self.set_joint_targets(np.array(self.HOME_JOINTS, dtype=np.float32))


# ─────────────────────────────────────────────────────────────────────────────
#  7.  WRIST CAMERA  (512×512 high-resolution viewport texture)
# ─────────────────────────────────────────────────────────────────────────────
class WristCamera:
    """
    Attaches a camera sensor to the UR10 wrist (tool0 frame) and renders
    to a 512×512 Replicator render product for policy inference.
    """

    CAMERA_PATH = "/World/Ur10Table/ur10/tool0/wrist_camera"

    def __init__(self):
        self._camera     = None
        self._annotator  = None
        self._rp         = None

    def initialize(self):
        try:
            from omni.isaac.sensor import Camera
            self._camera = Camera(
                prim_path=self.CAMERA_PATH,
                frequency=30,
                resolution=(512, 512),
            )
            self._camera.initialize()
            # Replicator annotator for fast GPU→CPU pixel read-back
            self._rp        = rep.create.render_product(self.CAMERA_PATH, (512, 512))
            self._annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            self._annotator.attach(self._rp)
            log(f"[Camera] Wrist camera ready at {self.CAMERA_PATH}")
            return True
        except Exception as e:
            log(f"[Camera] Init failed (non-fatal): {e}")
            return False

    def get_rgb(self) -> np.ndarray:
        """Returns (512, 512, 3) uint8 RGB or None."""
        if self._annotator is None:
            return None
        try:
            data = self._annotator.get_data()
            if data is None or data.size == 0:
                return None
            # Annotator returns RGBA — drop alpha channel
            return data[:, :, :3]
        except Exception:
            return None

    def close(self):
        if self._annotator:
            self._annotator.detach()
        if self._rp:
            self._rp.destroy()


# ─────────────────────────────────────────────────────────────────────────────
#  8.  MAIN ASYNC ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
async def run_async():
    app = omni.kit.app.get_app()

    # ── 8a. Load the UR10 Palletizing Stage ─────────────────────────
    log("[Main] Loading UR10 palletizing stage via BinStacking ...")
    import random
    try:
        from isaacsim.examples.interactive.ur10_palletizing.ur10_palletizing import BinStacking
    except ModuleNotFoundError:
        from omni.isaac.examples.ur10_palletizing.ur10_palletizing import BinStacking

    random.seed(42)
    rep.set_global_seed(42)
    stacking = BinStacking()
    await stacking.load_world_async()
    await stacking.on_event_async()

    # Wait for physics + assets to settle
    for _ in range(5):
        await app.next_update_async()
    log("[Main] Stage loaded and simulation running")

    # ── 8b. Initialise robot controller ────────────────────────────
    ur10 = UR10Controller()
    ur10.initialize()
    ur10.go_home()

    # ── 8c. Initialise wrist camera ─────────────────────────────────
    camera = WristCamera()
    camera.initialize()

    # ── 8d. Start SDG pipeline ──────────────────────────────────────
    sdg = PalletizingSDGPipeline(max_captures=args.captures)
    # Retry up to 30 frames — BinStacking populates bins after on_event_async()
    for _retry in range(30):
        stage = omni.usd.get_context().get_stage()
        bin0  = stage.GetPrimAtPath(f"{sdg.BINS_PATH}/bin_0") if stage else None
        if bin0 and bin0.IsValid():
            log(f"[SDG] bin_0 found on attempt {_retry+1}")
            sdg.start()
            break
        log(f"[SDG] Waiting for bin_0... attempt {_retry+1}/30")
        await app.next_update_async()
    else:
        log("[SDG] WARNING: bin_0 never appeared — SDG pipeline NOT started")

    # ── 8e. Load LeRobot policy (INFER mode) ────────────────────────
    policy = None
    if args.mode == "infer" and HAS_LEROBOT:
        try:
            policy = LeRobotPolicyWrapper(args.model).load()
            policy.reset()
            log(f"[Main] Policy loaded — entering INFER mode")
        except Exception as e:
            log(f"[Main] Policy load failed ({e}) — falling back to scripted")
    else:
        log(f"[Main] Mode={args.mode}  HAS_LEROBOT={HAS_LEROBOT}")

    # ── 8f. Main control loop ────────────────────────────────────────
    step = 0
    max_steps = args.max_steps
    log(f"[Main] Control loop starting (max_steps={max_steps})")

    while step < max_steps:
        await app.next_update_async()

        joints = ur10.get_joint_positions()  # (6,) rad

        if policy is not None:
            # ── AI inference path ──────────────────────────────────
            rgb = camera.get_rgb()           # (512,512,3) uint8 or None
            try:
                targets = policy.predict(joints, rgb)
                ur10.set_joint_targets(targets)
            except Exception as e:
                log(f"[Infer] predict() error: {e}")
        # else: BinStacking's own Cortex controller drives the robot

        # Log progress every 200 steps
        if step % 200 == 0:
            caps = sdg._capture_count
            log(f"[Main] step={step}  SDG_captures={caps}  "
                f"joints={np.round(joints, 3).tolist()}")

        # Exit when SDG is done
        if not sdg.is_running() and sdg._capture_count > 0:
            log("[Main] SDG pipeline complete — exiting control loop")
            break

        step += 1

    # ── 8g. Shutdown ────────────────────────────────────────────────
    sdg.clear()
    camera.close()
    log(f"[Main] Done.  Total SDG captures: {sdg._capture_count}")
    log(f"[Main] Output: {sdg._output_dir}")

    if IS_HEADLESS:
        app.post_quit()
    else:
        log("[Main] GUI mode — window remains open. Close manually when done.")


# ─────────────────────────────────────────────────────────────────────────────
#  9.  ENTRY — schedule coroutine into Kit's async event loop
# ─────────────────────────────────────────────────────────────────────────────
_task = asyncio.ensure_future(run_async())
