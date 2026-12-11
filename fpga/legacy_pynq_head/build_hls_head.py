#!/usr/bin/env python
"""
Script for Vitis 2025.2 (antenna classifier head) that:
  1. Creates a new workspace in vitis_workspace/
  2. Generates a configuration file hls_config.cfg
  3. Creates an HLS component with that file
  4. Imports the sources of the hls4ml project (antena_head)
  5. Runs C -> RTL synthesis
  6. Packages the IP to import into Vivado

Uso:
  vitis -s build_hls.py
"""

import os
import shutil
import sys

import vitis

# -- Configuracion ------------------------------------------------------------

HLS_PRJ_DIR    = "hls_prj_head"
WORKSPACE_DIR  = os.path.join(HLS_PRJ_DIR, "vitis_workspace")
COMPONENT_NAME = "antena_head_hls"
PROJECT_NAME   = "antena_head"
PART           = "xck26-sfvc784-2LV-c"
CLOCK_PERIOD   = "5"
TOP_FUNCTION   = "antena_head"

FIRMWARE_DIR   = os.path.join(HLS_PRJ_DIR, "firmware")
TOP_SRC        = os.path.join(FIRMWARE_DIR, f"{PROJECT_NAME}.cpp")
TEST_SRC       = os.path.join(HLS_PRJ_DIR, f"{PROJECT_NAME}_test.cpp")

# -- Preparacion --------------------------------------------------------------

print("=" * 70)
print("  Build HLS - Vitis 2025.2 unificado")
print("=" * 70)
print(f"  HLS project dir : {HLS_PRJ_DIR}")
print(f"  Workspace       : {WORKSPACE_DIR}")
print(f"  Component       : {COMPONENT_NAME}")
print(f"  Top function    : {TOP_FUNCTION}")
print(f"  Part            : {PART}")
print(f"  Clock           : {CLOCK_PERIOD} ns")
print("=" * 70)

if not os.path.exists(HLS_PRJ_DIR):
    print(f"\nERROR: {HLS_PRJ_DIR} does not exist. Run first: python convert_head_hls.py")
    sys.exit(1)

if not os.path.exists(TOP_SRC):
    print(f"\nERROR: top file not found: {TOP_SRC}")
    sys.exit(1)

if os.path.exists(WORKSPACE_DIR):
    print(f"\nLimpiando workspace anterior: {WORKSPACE_DIR}")
    shutil.rmtree(WORKSPACE_DIR)
# Do NOT create the workspace: Vitis 2025.2 creates it itself and complains if it already exists

# -- Generate HLS configuration file -------------------------------------------

# In Vitis 2025.2, the configuration is passed through a .cfg file
# All the parameters (top, part, clock, includes) go there

# Put the .cfg OUTSIDE the workspace (Vitis manages it internally)
CFG_PATH = os.path.abspath(os.path.join(HLS_PRJ_DIR, "hls_config.cfg"))

# Absolute paths for the includes
abs_firmware  = os.path.abspath(FIRMWARE_DIR)
abs_hls_root  = os.path.abspath(HLS_PRJ_DIR)

cfg_content = f"""# Vitis HLS configuration for {PROJECT_NAME}
part={PART}

[hls]
flow_target=vivado
package.output.format=ip_catalog
package.output.syn=true
syn.top={TOP_FUNCTION}
syn.file={PROJECT_NAME}.cpp
clock={CLOCK_PERIOD}ns
"""

with open(CFG_PATH, "w") as f:
    f.write(cfg_content)

print(f"\n[1/3] Configuration file generated:")
print(f"      {CFG_PATH}")

# -- Cliente Vitis ------------------------------------------------------------

print("\n[2/3] Creando componente HLS...")

client = vitis.create_client()
client.set_workspace(path=os.path.abspath(WORKSPACE_DIR))

comp = client.create_hls_component(
    name     = COMPONENT_NAME,
    cfg_file = [CFG_PATH],
    template = "empty_hls_component",
)

print(f"      Componente '{COMPONENT_NAME}' creado")

# -- Import source files into the component ----------------------------

print("\n      Importing sources of the hls4ml project...")

# Main file
comp.import_files(
    from_loc = abs_firmware,
    files    = [f"{PROJECT_NAME}.cpp", f"{PROJECT_NAME}.h", "defines.h", "parameters.h"],
)

# Utility folders (nnet_utils, weights, ap_types)
comp.import_files(
    from_loc = abs_firmware,
    files    = ["nnet_utils", "weights", "ap_types"],
)

# Testbench opcional
if os.path.exists(TEST_SRC):
    comp.import_files(
        from_loc = abs_hls_root,
        files    = [f"{PROJECT_NAME}_test.cpp"],
    )

print(f"      Fuentes importadas")

# List the files in the component for debugging
comp_dir = os.path.join(WORKSPACE_DIR, COMPONENT_NAME)
print(f"\n      Component structure in {comp_dir}:")
for root, dirs, files in os.walk(comp_dir):
    level = root.replace(comp_dir, '').count(os.sep)
    indent = '        ' + '  ' * level
    print(f"{indent}{os.path.basename(root)}/")
    subindent = '        ' + '  ' * (level + 1)
    for f in files[:10]:  # only the first 10 per folder
        print(f"{subindent}{f}")
    if len(files) > 10:
        print(f"{subindent}... and {len(files)-10} more")

# -- Sintesis y Package -------------------------------------------------------

print(f"\n[3/3] Running SYNTHESIS + PACKAGE (5-15 min)...")
comp.run(operation="SYNTHESIS")
print("      Synthesis completed")

comp.run(operation="PACKAGE")
print("      IP empaquetado")

# -- Resumen ------------------------------------------------------------------

ip_zip = os.path.join(WORKSPACE_DIR, COMPONENT_NAME, COMPONENT_NAME,
                      "hls", "impl", "ip",
                      f"xilinx_com_hls_{PROJECT_NAME}_1_0.zip")

print("\n" + "=" * 70)
print("  HLS BUILD COMPLETED")
print("=" * 70)
if os.path.exists(ip_zip):
    size_mb = os.path.getsize(ip_zip) / (1024 * 1024)
    print(f"\n  IP generated: {ip_zip}")
    print(f"  Size       : {size_mb:.2f} MB")
    print(f"\n  Next step:")
    print(f"    vivado -mode batch -source build_vivado_head.tcl")
else:
    print(f"\n  WARN: IP not found in the expected path")
    print(f"        Look in: {WORKSPACE_DIR}")

client.close()