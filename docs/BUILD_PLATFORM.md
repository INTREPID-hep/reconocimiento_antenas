# Building the platform and the DPU + head bitstream (Vitis / Vivado 2024.1)

This is how the provided firmware (`antena-dpu-head`) was built, from the KV260 platform to the `.xclbin`.
Everything runs on a Linux machine with Vivado/Vitis **2024.1** (we used a cluster; no GPU needed).
Only needed if you want to **regenerate** the bitstream; to just run the system, use the provided firmware.

Reliability of each step: **[RUN]** = commands taken from the logs of the real build; **[INFERRED]** = reconstructed from
the files, not re-run; **[MISSING]** = was done but the exact commands were not kept.

## 0. Inputs
- `kria-vitis-platforms` (AMD/Xilinx, Apache-2.0), folder `kv260/`: `platforms/` (Makefile `PFM_VER = 202210_1`) and `overlays/examples/benchmark/` (DPU B4096 kernel, `dpu_conf.vh`, `prj_conf/prj_config_1dpu`).   The commit used was `5780bec2519950702df773f3c742ecbe5ee40863` (`git clone https://github.com/Xilinx/kria-vitis-platforms && git -C kria-vitis-platforms checkout 5780bec`), with a single locally modified file, `kv260/overlays/examples/benchmark/prj_conf/prj_config_1dpu`: the two clock lines are `freqHz=275000000:DPUCZDX8G_1.aclk` and `freqHz=550000000:DPUCZDX8G_1.ap_clk_2` instead of 300000000 and 600000000 (see section 3).
- Head kernel: `fpga/head_kernel/` (see `docs/REPRODUCE.md`, section 4; produces the HLS IP `.zip`).

Environment (we ran them in a shell with Vivado/Vitis 2024.1 in the PATH): `XILINX_VITIS`, `XILINX_VIVADO`.

## 1. Platform `.xsa` (Vivado) [INFERRED]
The platform Makefile builds it:

```
cd kria-vitis-platforms/kv260/platforms
make -C vivado/kv260_ispMipiRx_vcu_DP xsa JOBS=<n>
# result: vivado/kv260_ispMipiRx_vcu_DP/project/kv260_ispMipiRx_vcu_DP.xsa
```

## 2. Vitis platform (`.xpfm`), headless [RUN scripts, invocation INFERRED]
The upstream flow uses `xsct` (`make` in `platforms/`). On the cluster there was no display, so the platform was created with the
Vitis 2024.1 **Python API** instead. Vitis' launcher wants an X server, so two fake programs are put first in the `PATH`
(`fpga/platform/fakebin/`: `Xvfb` just sleeps, `xlsclients` exits 0).

```
export PATH=$PWD/fpga/platform/fakebin:$PATH       # copy fakebin/ to ~/fakebin if you prefer
vitis -s fpga/platform/t_vitis.py                  # smoke test: must print "hola desde vitis"
vitis -s fpga/platform/pfm_create.py               # creates ~/vitis_ws_pfm/kv260_ispMipiRx_vcu_DP from the .xsa and builds it
vitis -s fpga/platform/pfm_build.py                # generate_bif + set_boot_dir(~/pfm_boot) + build -> exports the .xpfm
```

(`pfm_create.py` / `pfm_build.py` were called `pfm_py.py` / `pfm_py2.py`.) Paths are the ones used: the `.xsa` of step 1
under `~/kria-vitis-platforms/...`, workspace `~/vitis_ws_pfm`, boot folder `~/pfm_boot`. What `~/pfm_boot` contained
(boot files of the stock platform) was not recorded **[MISSING]**; it is needed by `set_boot_dir`.

Result used by the next steps:
`~/vitis_ws_pfm/kv260_ispMipiRx_vcu_DP/export/kv260_ispMipiRx_vcu_DP/kv260_ispMipiRx_vcu_DP.xpfm`.

## 3. DPU kernel (`dpu.xo`) and DPU alone at 275/550 MHz [RUN]
In `kria-vitis-platforms/kv260/overlays/examples/benchmark/`:

1. Edit `prj_conf/prj_config_1dpu`: change the DPU clocks from 300/600 to **275/550 MHz**
   (at 300/600 timing fails, WNS −0.051 ns):
   ```
   [clock]
   freqHz=275000000:DPUCZDX8G_1.aclk
   freqHz=550000000:DPUCZDX8G_1.ap_clk_2
   ```
   The rest of the file is the stock one (`Performance_NetDelay_low`, same `[connectivity]`). `dpu_conf.vh` is the stock B4096 one.
2. Build (this is what the example Makefile runs, taken from the log):
   ```
   vivado -mode batch -source scripts/gen_dpu_xo.tcl -tclargs binary_container_1/dpu.xo DPUCZDX8G hw mpsoc
   v++ -t hw --platform <path>/kv260_ispMipiRx_vcu_DP.xpfm --save-temps \
       --config prj_conf/prj_config_1dpu  -l --temp_dir binary_container_1 --log_dir binary_container_1/logs \
       --remote_ip_cache binary_container_1/ip_cache -o binary_container_1/dpu.xclbin binary_container_1/dpu.xo
   ```
   (equivalent: `make all PLATFORM=<path>/kv260_ispMipiRx_vcu_DP.xpfm` in that folder). This gives the firmware `antena-dpu275`.
   The `-j`/job count was not recorded **[MISSING]**; it is an ordinary long-running job (hours) and does not need a GPU.

## 4. Head kernel (`antena_head_krnl.xo`) [RUN]
The HLS IP of the head (`docs/REPRODUCE.md`, section 4) is packaged as a kernel with `fpga/head_kernel/gen_head_xo.tcl`
and `kernel.xml`, from the same folder as step 3:

```
vivado -mode batch -source scripts/gen_head_xo.tcl -tclargs <head_ip>.zip binary_container_2/antena_head_krnl.xo kernel.xml
```
(copy `gen_head_xo.tcl` to `scripts/` of the example first; the log shows it was run as `source scripts/gen_head_xo.tcl`.)

## 5. Link DPU + head → `dpu_head.xclbin` [RUN]
Same folder; `fpga/head_kernel/prj_config_1dpu_head` goes in `prj_conf/`. The options recorded by v++ in the final binary
(`fpga/firmware/ip_layout.txt`) are:

```
v++ -t hw --platform <path>/kv260_ispMipiRx_vcu_DP.xpfm --save-temps --config prj_conf/prj_config_1dpu_head -l \
    --temp_dir binary_container_2 --log_dir binary_container_2/logs --remote_ip_cache binary_container_2/ip_cache \
    -o binary_container_2/dpu_head.xclbin  binary_container_1/dpu.xo  binary_container_2/antena_head_krnl.xo
```
(the exact command line, apart from the file list, is the one in `ip_layout.txt`: clocks 275/550 MHz for the DPU, `--clock.id 2:head_1.ap_clk`
(100 MHz platform clock for the head), `--connectivity.nk antena_head_krnl:1:head_1`, the three DPU `sp=` ports, `--optimize 0`.)
Outputs: `binary_container_2/dpu_head.xclbin`, `binary_container_2/link/int/system.bit`, the `.hwh` and the reports in
`binary_container_2/reports/link/imp/` (`python3 fpga/vivado_summary.py binary_container_2`). The link of 2026-11-30 (log we kept) took 2 h 5 min in total, almost all in the `vpl` step (Vivado synthesis/implementation).

## 6. Firmware folder for the Kria [outputs from the packaging log; commands INFERRED]
The folder installed in `/lib/firmware/xilinx/antena-dpu-head/` has `antena-dpu-head.bin` (bitstream), `antena-dpu-head.dtbo`, `antena-dpu-head.xclbin` and `shell.json` (see `ASSETS.md`; the provided `antena-dpu-head_firmware.tgz` is that folder). `fpga/firmware/x.bif` is the BIF used to convert the `.bit` of step 5 (`binary_container_2/link/int/system.bit`) with `bootgen`.
**The exact `bootgen` command and how the .dtbo, the .xclbinof the folder andshell.json were produced were `kv260-**`antena-dpu-head.dtbo` and `shell.json`** are not produced by the build: they are byte-identical to the ones of the stock application `kv260-benchmark-b4096` in `/lib/firmware/xilinx/` on the Kria **[MEASURED 2026-12-15]**: same md5 of the `.dtbo` (`33e89c693f55bf66d890898c183b8d1d`, 1,780 bytes) and same `shell.json` (57 bytes, `XRT_FLAT`, 1 slot). Copy them next to the two generated files, renaming the `.dtbo`:

```
cd /lib/firmware/xilinx && sudo mkdir -p antena-dpu-head && sudo cp kv260-benchmark-b4096/shell.json antena-dpu-head/ && sudo cp kv260-benchmark-b4096/kv260-benchmark-b4096.dtbo antena-dpu-head/antena-dpu-head.dtbo
```

(`antena-dpu-head.bin` and `antena-dpu-head.xclbin` go in the same folder; the stock ones differ: 7,807,932 and 38,898 bytes.)
`scripts/install_firmware.sh` does the whole installation from the provided `antena-dpu-head_firmware.tgz`.

## What this document does not reproduce
- The contents of `~/pfm_boot` and the exact `bootgen`/`xclbinutil` commands of section 6 (inferred from the packaging log, marked **[INFERRED]**).
