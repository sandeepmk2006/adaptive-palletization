# SDG Sample Images

Synthetic Data Generation output from NVIDIA Replicator — path-traced (16 SPP) contact-triggered snapshots.

## palletizing_demo/
One RGB image per bin from `palletizing_sdg.py` (12 bins × 2 scenarios = up to 19 samples).
- `annot_bin_N_rgb.png` — bin-flip scenario (randomised lights + camera)
- `writer_bin_N_rgb.png` — pallet-placement scenario (material/texture randomised)

## ur10_brain/
All RGB captures from `final_ur10_sdg_brain.py` (bin 0 only — 2 captures, 7 images).
- `rgb_N.png` — bin-flip annotator output (512×512)
- `rgb_000N.png` — pallet BasicWriter output (512×512)

Full dataset (454 images + JSON annotations) is not tracked in git due to size (~152 MB).
Re-generate by running:
```bash
docker exec -d isaac-sim bash -c 'OMNI_KIT_ALLOW_ROOT=1 /isaac-sim/isaac-sim.sh \
  --headless --no-window --allow-root \
  --exec /root/project/scripts/final_ur10_sdg_brain.py \
  > /root/project/brain_run.log 2>&1'
```
