#!/usr/bin/env python
"""
HLS synthesis of the antena_head_krnl wrapper with Vitis 2024.1 (the SAME version as the DPU and the platform).

Runs on the CLUSTER, in the folder dataset_models/ (where hls_prj_head/ with firmware/ is):
  cp antena_head_krnl.cpp hls_prj_head/firmware/
  vitis -s build_hls_krnl.py

Creates hls_prj_head/vitis_ws_krnl/ (its own workspace, it does not touch the 2025.2 one), synthesizes at 10 ns (100 MHz: the
platform 100 MHz clock; the head closed at 5 ns with 3.5 ns of slack) and packages the IP (ip_catalog).
Output: hls_prj_head/vitis_ws_krnl/antena_head_krnl_hls/antena_head_krnl_hls/hls/impl/ip/xilinx_com_hls_antena_head_krnl_1_0.zip
"""
import os
import shutil
import sys

import vitis

HLS_PRJ_DIR = "hls_prj_head"
WORKSPACE_DIR = os.path.join(HLS_PRJ_DIR, "vitis_ws_krnl")
COMPONENT = "antena_head_krnl_hls"
TOP = "antena_head_krnl"
PART = "xck26-sfvc784-2LV-c"
CLOCK = "10"
FW = os.path.join(HLS_PRJ_DIR, "firmware")

for f in ("antena_head.cpp", "antena_head.h", "defines.h", "parameters.h", "antena_head_krnl.cpp"):
    if not os.path.exists(os.path.join(FW, f)):
        sys.exit("Missing %s/%s (copy antena_head_krnl.cpp to firmware/)" % (FW, f))
if os.path.exists(WORKSPACE_DIR):
    shutil.rmtree(WORKSPACE_DIR)

cfg = os.path.abspath(os.path.join(HLS_PRJ_DIR, "hls_krnl.cfg"))
with open(cfg, "w") as fh:
    fh.write("""part=%s

[hls]
flow_target=vivado
package.output.format=ip_catalog
package.output.syn=true
syn.top=%s
syn.file=antena_head_krnl.cpp
syn.file=antena_head.cpp
syn.cflags=-I%s
clock=%sns
""" % (PART, TOP, os.path.abspath(FW), CLOCK))

client = vitis.create_client()
client.set_workspace(path=os.path.abspath(WORKSPACE_DIR))
comp = client.create_hls_component(name=COMPONENT, cfg_file=[cfg], template="empty_hls_component")
abs_fw = os.path.abspath(FW)
comp.import_files(from_loc=abs_fw, files=["antena_head.cpp", "antena_head.h", "defines.h", "parameters.h",
                                          "antena_head_krnl.cpp"])
comp.import_files(from_loc=abs_fw, files=["nnet_utils", "weights", "ap_types"])
print("Sintesis (5-15 min)...")
comp.run(operation="SYNTHESIS")
comp.run(operation="PACKAGE")
print("DONE. IP in %s/%s/%s/hls/impl/ip/" % (WORKSPACE_DIR, COMPONENT, COMPONENT))
client.close()
