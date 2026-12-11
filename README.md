# Antenna classifier on the Kria KV260: CPU vs DPU vs custom logic (FPGA)

Recognizes in real time which antenna type (A, B, C, D) a hand is holding (E = empty hand) using a USB camera, and compares three ways of running the classifier on the same board: the **CPU (ARM)**, the Xilinx **DPU** (INT8 accelerator) and **custom logic in the PL** (an HLS kernel), all in a single bitstream.

```
camera (Logitech C920, 640x480, MJPG)
  → MediaPipe Hands (CPU)         detects the hand (knows nothing about antennas)
  → hand crop
  → CLASSIFIER                    ConvNeXt-S (extractor, 224x224x3 → 64 values)  +  64→32→5 head
  → sliding window → web UI (MJPEG)
```

The ConvNeXt-S extractor (~49.5 M parameters) is a distilled student (BatchNorm + ReLU, DPU-friendly). It runs on the **DPU B4096 INT8**; the head (≈2 k MACs) runs on the CPU (numpy) or on a **custom HLS kernel** in the PL (AXI-lite access through `/dev/mem`).

## Results (measured on the board)

| Configuration | Extractor | Head | App backend |
|---|---|---|---|
| CPU only | CPU float32 (ONNX Runtime) | CPU | (benchmark only) |
| DPU + head on CPU | DPU INT8 | CPU (numpy) | `split_dpu` |
| DPU + head on FPGA | DPU INT8 | custom HLS kernel | `split_dpu_fpga` |

| Measurement | Value |
|---|---|
| Extractor on CPU (4 threads, float32) | 1443 ms |
| Extractor on DPU (B4096, 275/550 MHz) | 35.6 ms (**40.7× faster**) |
| Full classification per crop (DPU + head + pre/post) | 41.6 ms (with fast preprocessing; 50.6 ms without it) |
| Incremental energy per inference (whole board) | CPU 1706 mJ · DPU ≈105 mJ (**≈16×** less) |
| Head on FPGA vs numpy | same class in 100 % of 3000 samples; ~110 µs (without packing) vs ~104 µs in numpy |
| Accuracy of the real chain on the Kria (681 test images) | **85.61 %** (583/681); identical with the head on CPU and on FPGA |
| Accuracy of the float model (PyTorch) | 89.13 % → INT8 quantization costs ~3.5 points |
| Full cycle with a hand | ~170 ms (~5.9 FPS); MediaPipe is ≈66 % of the cycle |

Conclusions: the DPU provides the speed and the energy savings; the head on the FPGA is correct but not faster than numpy from Python (the bottleneck is register access), so its value here is integration, not performance. All tables, confusion matrices, Vivado utilization, limits and how each figure was measured are in [`docs/project_data.txt`](docs/project_data.txt).

## Repository layout

| Folder | Contents | Where it runs |
|---|---|---|
| `app/` | Full app for the Kria (mirror of `~/antenas`): MediaPipe + backends + web UI + benchmarks and evaluation | Kria |
| `training/` | Distillation to a DPU-friendly ConvNeXt-S, embedding dump, ONNX export | Cluster / PC with a GPU (PyTorch) |
| `dpu/` | Quantization (Vitis AI 2.5), compilation to `.xmodel`, operator probes, `arch.json` | Vitis AI 2.5 container |
| `fpga/hls4ml/` | Conversion of the head to HLS (hls4ml) | Cluster |
| `fpga/head_kernel/` | HLS kernel of the head (AXI-lite), `.xo` and link configuration with the DPU | Cluster (Vitis 2024.1) |
| `fpga/platform/` | Scripts to create the Vitis platform (`.xpfm`) headless (Vitis Python API + fake Xvfb/xlsclients) | Cluster (Vitis 2024.1) |
| `fpga/firmware/` | `arch.json`, `ip_layout`, timing report of the final bitstream | — |
| `fpga/legacy_pynq_head/` | Legacy code (CPU extractor + head on FPGA via PYNQ and an HTTP server); kept for reference, not validated with the current model | legacy |
| `docs/` | Project data and a guide to reproduce everything | — |
| `scripts/` | Download of weights/bitstream (release assets) and firmware installation | Kria |

## Quick start on the Kria KV260

Requirements: KV260 with Ubuntu (PYNQ/Vitis AI runtime with `vart` and `xir`), USB camera, Python 3.

```bash
# 1. Copy the app to ~/antenas and create the environment
git clone <REPO_URL> ~/antenas_repo && cp -r ~/antenas_repo/app ~/antenas && cd ~/antenas
bash setup_venv.sh                                   # creates ~/hand_demo_venv (mediapipe 0.10.14)
source ~/hand_demo_venv/bin/activate && pip install -r requirements-kria.txt
sed -i 's/include-system-site-packages = false/include-system-site-packages = true/' ~/hand_demo_venv/pyvenv.cfg   # so the venv sees vart/xir
cp .env.example .env

# 2. Download weights and firmware from the release (see ASSETS.md) and install the DPU+head bitstream
bash ~/antenas_repo/scripts/fetch_assets.sh ~/antenas          # xmodel in compiled/b4096_cnx_ft/ + firmware
sudo bash ~/antenas_repo/scripts/install_firmware.sh            # copies to /lib/firmware/xilinx/antena-dpu-head/

# 3. Load the design (only one PL design at a time; no reboot) and run
sudo xmutil unloadapp; sudo xmutil loadapp antena-dpu-head
bash run_split_dpu_fpga.sh                                      # DPU + head on FPGA
# or:  bash run_split_dpu.sh                                    # DPU + head on CPU
```

The UI is served at `http://<KRIA_IP>:8000`. Without a camera: `CAMERA_SOURCE=path/to/image_or_video bash run_split_dpu.sh`.

Notes:
- The head on the FPGA is driven through `/dev/mem` (at `0xA0020000`; the DPU at `0xA0010000`), which is why the scripts use `sudo -E`.
- The camera's dynamic exposure can lower the fps; `run_split_dpu.sh` and `run_split_dpu_fpga.sh` already run `v4l2-ctl -d /dev/video0 --set-ctrl=exposure_dynamic_framerate=0`.
- `run_kria.sh`, `run_onnx.sh` and `run_split.sh` are legacy backends kept for reference (whole model on the DPU, CPU with ONNX Runtime, and CPU extractor + head on FPGA via PYNQ); they are not needed for the final system and are not validated with the current model.
- Fast preprocessing (uint8→int8 table, bit-exact result) is enabled by default; `FAST_PREPROCESS=0` goes back to the original path.
- Several hands (all optional, off by default): `CLASSIFY_ALL_HANDS=1` classifies every hand of the frame (up to `MAX_NUM_HANDS`) instead of accumulating `BATCH_SIZE` crops over several frames; `ASYNC_CLASSIFY=1` runs the classifier in its own thread; `HAND_DISCOVERY_PERIOD=1.0` enables "discovery + tracking" (every frame goes through a MediaPipe instance sized to the hands already found, and a background thread looks for new hands once per period; a new hand can take up to about one period to appear). Overlapping duplicate hands returned by MediaPipe are removed. Example: `MAX_NUM_HANDS=3 CLASSIFY_ALL_HANDS=1 ASYNC_CLASSIFY=1 HAND_DISCOVERY_PERIOD=1.0 bash run_split_dpu_fpga.sh`.
  Informal samples on the KV260 (a few readings each, not a systematic benchmark; MediaPipe time per frame): 1 hand ~110-160 ms and 2 hands ~220-250 ms with discovery enabled; ~340 ms with 2 as maximum and no discovery. With 3 or more hands in view the time grows by roughly 100 ms per hand.
- `DECOUPLE_VIDEO=1` (the default in `run_split_dpu*.sh`) serves the video at camera rate and moves the hand skeleton between detections with optical flow; the skeleton can lag slightly behind the hand. `DECOUPLE_VIDEO=0` draws MediaPipe on the same frame (skeleton always aligned) but the video then runs at the detection rate.
- Demo mode in the web UI uses a clean stream (`/video_feed_clean`) published at camera rate; the annotated stream is only encoded while a page is requesting it.

## Measuring and reproducing

Measurements on the Kria (latency, power, per-stage breakdown, real accuracy): see section 10 of `docs/project_data.txt` and `docs/REPRODUCE.md`. Training, quantization, compilation, HLS and Vivado: `docs/REPRODUCE.md`.

## Data and privacy

The dataset (video frames with people) is **not** included. Expected format: `images/{train,val,test}/{A,B,C,D,E}/*.jpg` (ImageFolder). File names follow `CLASS__SESSION__fNNNNNN.jpg` to separate sessions (`training/make_sets.py`).

## Origin

Part of `app/` (capture, MediaPipe, cropping, sliding window, web UI) comes from the [`xuangea2/mediapipe_jetson`](https://github.com/xuangea2/mediapipe_jetson) project.
