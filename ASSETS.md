# Release assets (not in git)

They are published as attachments of a GitHub *release* (`scripts/fetch_assets.sh` downloads them and verifies `SHA256SUMS`).

## Required to run on the Kria

| File | Destination | What for | SHA-256 |
|---|---|---|---|
| `b4096_cnx_ft.xmodel` | `~/antenas/compiled/b4096_cnx_ft/` | ConvNeXt-S extractor quantized to INT8 for the DPU B4096 | `9ec7b73cde43eb401e90e57e00c27ec2739cf3b459043a880e7d55f48d288086` |
| `antena-dpu-head_firmware.tgz` | `/lib/firmware/xilinx/antena-dpu-head/` (with `scripts/install_firmware.sh`) | Application folder of the DPU + head bitstream (`.bin`, `pl.dtbo`, `shell.json`) | `e0e8b37f526da8bd6124265ca7228ade714da8dd26146dd703d254d45d789290` |

## Optional

| File | What for | SHA-256 |
|---|---|---|
| `antena-dpu-head.bin` | Combined bitstream (7.5 MB; already inside the tgz) | `84cf6b73f87cf6d3e2d0841e2a1a6d02418888112f4b662b83ac70b9fdbd638f` |
| `kv260_ispMipiRx_vcu_DP.hwh` | Hardware description of the final design | `d6fd37ec1c2de8d12c3a1edbaed53755bc895c4c199a2eb62460504eca8a8836` |
| `extractor_cnx.onnx` | Float32 extractor for the CPU benchmark (~200 MB) | (compute) |
| `train_convnext_small_3_best.pt` | ConvNeXt-S teacher (torchvision) | (compute) |
| `embed_cnx_best.pt`, `dpu_part.pth`, `head_float.pth` | Distilled student and its parts (to re-quantize / re-synthesize) | (compute) |
| `emb_test_cnx.npz` | Reference embeddings and logits of the test set | (compute) |

To generate `SHA256SUMS`: copy the files into a folder and run `bash scripts/make_sha256sums.sh` inside it.
