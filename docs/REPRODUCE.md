# Reproducing the project end to end

Each step says **where** it runs. Steps 1–2 are done on a cluster or a PC with PyTorch; 3, in the Vitis AI 2.5 container; 4–5, with Vitis/Vivado 2024.1; 6, on the Kria.
The scripts carry more detail in their opening docstring.

## 0. Data

Layout `images/{train,val,test}/{A,B,C,D,E}/*.jpg` (ImageFolder). File names `CLASS__SESSION__fNNNNNN.jpg` to separate sessions.
`training/make_sets.py` creates the calibration and validation sets splitting by session (validation sessions are never in calibration). The dataset is not published.

## 1. Teacher and student (cluster / PC with PyTorch)

The teacher is a torchvision ConvNeXt-S trained on the 5 classes (`models/train_convnext_small_3/best.pt`, it comes from the original project, it is distributed with the binary files, see ASSETS.md). The student is a "DPU-friendly" ConvNeXt-S (LayerNorm→BatchNorm, GELU→ReLU, no LayerScale; `training/convnext_dpu.py`), initialized from the teacher (`convnext_init.py`) and distilled with the 64-value vector simulated in steps of 1/16 in [0, 6].

```bash
# folder with images/, models/ and the scripts of training/; environment with torch + torchvision
python distill_convnext.py --teacher models/train_convnext_small_3/best.pt --data images --out embed_cnx --epochs 15
# or with Slurm (see the header of run_distill_cnx.sh; edit the 'source ~/ft_env/bin/activate' line to your environment)
CORES=16 bash run_distill_cnx.sh
```

Output in `embed_cnx/`: `best.pt`, `dpu_part.pth` (for Vitis AI), `head_float.pth` and `head_weights.npz` (for hls4ml/CPU). `sweep_cnx.sh` tries variants (`--feat-weight 0`, `--emb 256 --hid 128`, `--lr 3e-4`).

The earlier scripts (`distill_student.py`, `distill_embed.py`, `finetune_mobilenet.py`) are the MobileNetV3 and ResNet-50 variants (kept for reference), and `distill_convnext.py` reuses some of their functions; keep them in the same folder.

## 2. Float references (cluster)

```bash
python dump_embeddings_cnx.py --ckpt embed_cnx/best.pt --data images --split test --out embed_cnx/emb_test.npz   # reference vectors and logits
python export_onnx_cnx.py --ckpt embed_cnx/best.pt --out embed_cnx/extractor_cnx.onnx                            # float32 extractor for the CPU benchmark
```

## 3. Quantization and compilation (Vitis AI 2.5 container, `vitis-ai-pytorch` env)

Copy to `~/vai_work`: `dpu/*.py`, `dpu/compile.sh`, `embed_cnx/dpu_part.pth`, `embed_cnx/head_float.pth`, `training/convnext_dpu.py`, and the `calib_big/` and `images/test` folders.

```bash
python quantize_embed.py --mode calib --part dpu_part.pth --head head_float.pth --calib-dir calib_big --num-calib 200 --batch 4 --finetune --output-dir quantize_result_cnx_ft
python quantize_embed.py --mode test  --part dpu_part.pth --head head_float.pth --calib-dir calib_big --val-dir images/test --batch 4 --output-dir quantize_result_cnx_ft   # simulated accuracy
python quantize_embed.py --mode test --deploy --part dpu_part.pth --head head_float.pth --calib-dir calib_big --output-dir quantize_result_cnx_ft                         # exports the .xmodel (batch 1)
ARCH_FILE=/opt/vitis_ai/compiler/arch/DPUCZDX8G/KV260/arch.json EXPECTED_TARGET=DPUCZDX8G_ISA1_B4096 bash compile.sh quantize_result_cnx_ft b4096_cnx_ft
```

- Plain PTQ without `--finetune` gives ~31 % accuracy (useless); with `fast_finetune` ~85.8 % simulated.
- The commands above follow the docstring of `quantize_embed.py`; the number of calibration images and the use of `--finetune` for the published model should be confirmed by the author (the compilation log is in `dpu/compiled_info/b4096_cnx_ft/compile.log`).
- `dpu/arch_0x101000016010407.json` is the `arch.json` of the DPU B4096 at 275/550 MHz (the clock does not change the fingerprint, so the `.xmodel` files work without recompiling). `arch_0x101000016010406.json` is the one of the B3136 of `kv260-smartcam` (earlier phase).
- `quantize_convnext.py` and `probe_*.py` were feasibility tests (does everything land on the DPU?) with random weights.
- The `.xmodel` output is int8 with `fix_point=3` (step 1/8); the app clips it to [0, 6] and rounds to 1/16 for the head.

Result: `compiled/b4096_cnx_ft/{b4096_cnx_ft.xmodel, meta.json, md5sum.txt, head_weights.npz}` → to `app/compiled/b4096_cnx_ft/` on the Kria.

## 4. Head in the PL (cluster, Vitis/Vivado 2024.1)

```bash
python fpga/hls4ml/convert_head_hls.py --head embed_cnx/head_float.pth --emb embed_cnx/emb_test.npz     # hls4ml==0.8.1 → hls_prj_head/firmware
# copy fpga/hls4ml/hls_config.cfg and fpga/head_kernel/hls_krnl.cfg to hls_prj_head/ (hls_krnl.cfg uses -I./firmware)
cp fpga/head_kernel/antena_head_krnl.cpp hls_prj_head/firmware/
vitis -s fpga/head_kernel/build_hls_krnl.py                                                            # synthesis at 100 MHz + IP
vivado -mode batch -source fpga/head_kernel/gen_head_xo.tcl -tclargs <ip.zip> antena_head_krnl.xo fpga/head_kernel/kernel.xml
```

The kernel exposes AXI-lite (`s_axi_control`): `0x00` control (bit0 start, bit1 done, bit2 idle), `0x20–0x33` five int32 logits (logit = value/1024), `0x40–0x77` 14 input words (64 values of 7 bits = value·16, value *k* in bits [7k, 7k+6]). HLS estimates 121–123 cycles (~1.2 µs at 100 MHz), 37 DSP, 18 BRAM_18K.

## 5. Combined DPU + head bitstream (Vitis 2024.1, platform `kv260_ispMipiRx_vcu_DP`)

Full build flow (platform, DPU at 275/550 MHz, head kernel, link): see **`docs/BUILD_PLATFORM.md`**.

It starts from the `benchmark` example of `kria-vitis-platforms` (DPU B4096), with the DPU at **275/550 MHz** (at 300/600 it does not close timing: WNS −0.051 ns) and the head as a second kernel. The link step is equivalent to:

```
v++ --link --target hw --platform kv260_ispMipiRx_vcu_DP.xpfm \
    --config prj_config_1dpu_head \
    --input_files binary_container_1/dpu.xo --input_files binary_container_2/antena_head_krnl.xo \
    --output binary_container_2/dpu_head.xclbin --save-temps
```

with `fpga/head_kernel/prj_config_1dpu_head` (DPU clocks, head on the 100 MHz clock id=2, memory ports, `Performance_NetDelay_low` strategy). Result in `fpga/firmware/`: `ip_layout.txt` (DPU at `0xA0010000`, head at `0xA0020000`), `wns.txt`, `arch.json`. Utilization and timing summary: `python3 fpga/vivado_summary.py <binary_container_N>` (reports in `…/reports/link/imp/`).

With the `.xclbin`/`.bit`/`.hwh` the `antena-dpu-head` application folder (`antena-dpu-head.bin`, `.dtbo`, `.xclbin` and `shell.json`) is created and installed in `/lib/firmware/xilinx/` (`scripts/install_firmware.sh`).

## 6. Measurements on the Kria (app stopped, `antena-dpu-head` firmware loaded; folder `~/antenas`, venv `~/hand_demo_venv`)

```bash
sudo xmutil unloadapp; sudo xmutil loadapp antena-dpu-head
sudo -E $(which python) bench_dpu.py compiled/b4096_cnx_ft/b4096_cnx_ft.xmodel 50                 # DPU latency, subgraphs
sudo -E $(which python) bench_head.py --weights compiled/b4096_cnx_ft/head_weights.npz --base 0xa0020000   # head: numpy vs FPGA
~/hand_demo_venv/bin/python bench_extractor_cpu.py extractor_cnx.onnx                              # extractor on CPU (1-4 threads)
~/hand_demo_venv/bin/python bench_power_cpu.py extractor_cnx.onnx                                  # CPU energy (hwmon sensor, whole board)
sudo -E $(which python) profile_classifier.py --backend fpga                                       # per-stage breakdown (or --backend split)
FAST_PREPROCESS=0 sudo -E $(which python) profile_classifier.py --backend fpga                     # original path, for comparison
sudo -E $(which python) eval_e2e.py --data ~/antenas_test/test --backend fpga --out ~/preds_fpga.csv   # real end-to-end accuracy
```

(`extractor_cnx.onnx` comes from step 2 and is an optional file (see ASSETS.md); `~/antenas_test/test` is the test set in ImageFolder format.) Power sensor: `/sys/class/hwmon/hwmon2/power1_input` (µW, whole board; the `hwmonN` number may vary, check with `cat /sys/class/hwmon/hwmon*/name`).

## Known issues

- **Only one PL design at a time**: switch with `xmutil unloadapp` / `loadapp`, without rebooting.
- **The camera loses its setting** on reboot or reconnection: `v4l2-ctl -d /dev/video0 --set-ctrl=exposure_dynamic_framerate=0`.
- **The Kria USB hub can hang** (the camera disappears and `lsusb` only shows root hubs): full power off and remove the 12 V supply for ~15 s.
- MediaPipe is pinned to `0.10.14`: later versions remove the `mp.solutions` API that the app uses.
- The head on the FPGA is not faster than numpy from Python (the bottleneck is access through `/dev/mem` and the packing): its value is integration. To win, a C driver, DMA or batch processing would be needed.
