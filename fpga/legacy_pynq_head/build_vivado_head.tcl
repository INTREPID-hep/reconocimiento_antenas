# ============================================================================
# Vivado 2025.2 - Block design for Kria KV260 with the antena_head HLS IP
# (64 -> 32 -> 5 head of the antenna classifier)
# ============================================================================
# Same pattern as the usual HLS-IP + AXI GPIO design (ap_vld IP + AXI GPIO), adapted to 64 inputs:
#
#   Input   : input_1 is 64 values x 7 bits (ap_ufixed<7,3>) = 448 bits.
#             It is split across 14 32-bit AXI GPIOs (14 x 32 = 448) -> xlconcat -> input_1.
#             The CPU packs the 64 7-bit codes into 14 words (see head_pynq.py).
#   Output  : 5 logits ap_fixed<24,14>. hls4ml splits the output with ARRAY_PARTITION, so the IP
#             has 5 ports layer4_out_0 .. layer4_out_4 (24 bits each), each one to an input AXI GPIO.
#   Control : 1 dual AXI GPIO: channel 1 (out) ap_start; channel 2 (in) ap_done/ap_idle/ap_ready.
#   SmartConnect: 14 + 1 + 5 = 20 slaves.
#
# Usage:  vivado -mode batch -source build_vivado_head.tcl      (after: vitis -s build_hls_head.py)
# (remember: export LC_ALL=C LANG=C before launching Vivado on the cluster)
# ============================================================================

set project_name    "antena_head"
set project_dir     "vivado_prj_head"
set part            "xck26-sfvc784-2LV-c"
set board_part      "xilinx.com:kv260_som:part0:1.4"
set ip_zip          "hls_prj_head/vitis_workspace/antena_head_hls/antena_head_hls/hls/impl/ip/xilinx_com_hls_antena_head_1_0.zip"
set ip_dir          "hls_ip_head"
set bd_name         "design_1"
set top_name        "antena_head"
set n_in            14      ;# input GPIOs (32 bits each = 448 bits = 64 x 7)
set in_width        32
set n_out           5       ;# logits (one per class)
set out_width       24
set n_slaves        [expr {$n_in + 1 + $n_out}]

puts "============================================================"
puts "  Vivado 2025.2 - antena_head build for Kria KV260"
puts "  Inputs : $n_in GPIO x $in_width bit (448 bit)  |  Outputs: $n_out GPIO x $out_width bit"
puts "  AXI slaves: $n_slaves"
puts "============================================================"

if {![file exists $ip_zip]} {
    puts "ERROR: HLS IP not found. Run first: vitis -s build_hls_head.py"
    exit 1
}

# -- Extract HLS IP ----------------------------------------------------------
puts "\n\[1/6\] Extracting HLS IP..."
if {[file exists $ip_dir]} { file delete -force $ip_dir }
file mkdir $ip_dir
exec unzip -o $ip_zip -d $ip_dir

# -- Create project ----------------------------------------------------------
puts "\n\[2/6\] Creating Vivado project..."
if {[file exists $project_dir]} { file delete -force $project_dir }
create_project $project_name $project_dir -part $part -force
set_property board_part $board_part [current_project]
set_property ip_repo_paths [file normalize $ip_dir] [current_project]
update_ip_catalog

# -- Block design ------------------------------------------------------------
puts "\n\[3/6\] Creating block design and adding components..."
create_bd_design $bd_name

create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:3.5 zynq_ultra_ps_e_0
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
    -config {apply_board_preset "1"} [get_bd_cells zynq_ultra_ps_e_0]
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__S_AXI_GP2 {0} \
] [get_bd_cells zynq_ultra_ps_e_0]

# ---- IP HLS ---------------------------------------------------------------
create_bd_cell -type ip -vlnv xilinx.com:hls:${top_name}:1.0 ${top_name}_0

# ---- 14 input AXI GPIOs (outputs towards the IP) ---------------------------
puts "        Creating $n_in input AXI GPIOs..."
for {set i 0} {$i < $n_in} {incr i} {
    set g [format "axi_gpio_in_%02d" $i]
    create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio:2.0 $g
    set_property -dict [list \
        CONFIG.C_GPIO_WIDTH  $in_width \
        CONFIG.C_ALL_OUTPUTS {1} \
        CONFIG.C_IS_DUAL     {0} \
    ] [get_bd_cells $g]
}

# ---- xlconcat of 14 x 32 -> 448 bits -> input_1 -----------------------------
create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat:2.1 xlconcat_in
set_property -dict [list CONFIG.NUM_PORTS $n_in] [get_bd_cells xlconcat_in]
for {set i 0} {$i < $n_in} {incr i} {
    set_property CONFIG.IN${i}_WIDTH $in_width [get_bd_cells xlconcat_in]
}
for {set i 0} {$i < $n_in} {incr i} {
    connect_bd_net [get_bd_pins [format "axi_gpio_in_%02d" $i]/gpio_io_o] [get_bd_pins xlconcat_in/In$i]
}
connect_bd_net [get_bd_pins xlconcat_in/dout] [get_bd_pins ${top_name}_0/input_1]

# ---- xlconstant '1' -> input_1_ap_vld ---------------------------------------
create_bd_cell -type ip -vlnv xilinx.com:ip:xlconstant:1.1 xlconstant_vld
set_property -dict [list CONFIG.CONST_WIDTH {1} CONFIG.CONST_VAL {1}] [get_bd_cells xlconstant_vld]
connect_bd_net [get_bd_pins xlconstant_vld/dout] [get_bd_pins ${top_name}_0/input_1_ap_vld]

# ---- control AXI GPIO (dual) -------------------------------------------
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio:2.0 axi_gpio_ctrl
set_property -dict [list \
    CONFIG.C_IS_DUAL       {1} \
    CONFIG.C_GPIO_WIDTH    {1} \
    CONFIG.C_GPIO2_WIDTH   {3} \
    CONFIG.C_ALL_OUTPUTS   {1} \
    CONFIG.C_ALL_INPUTS_2  {1} \
] [get_bd_cells axi_gpio_ctrl]
connect_bd_net [get_bd_pins axi_gpio_ctrl/gpio_io_o] [get_bd_pins ${top_name}_0/ap_start]

create_bd_cell -type ip -vlnv xilinx.com:ip:xlconcat:2.1 xlconcat_status
set_property -dict [list CONFIG.NUM_PORTS {3}] [get_bd_cells xlconcat_status]
connect_bd_net [get_bd_pins ${top_name}_0/ap_done]  [get_bd_pins xlconcat_status/In0]
connect_bd_net [get_bd_pins ${top_name}_0/ap_idle]  [get_bd_pins xlconcat_status/In1]
connect_bd_net [get_bd_pins ${top_name}_0/ap_ready] [get_bd_pins xlconcat_status/In2]
connect_bd_net [get_bd_pins xlconcat_status/dout]   [get_bd_pins axi_gpio_ctrl/gpio2_io_i]

# ---- Output: layer4_out_0..4 (24 bits) -> 5 input AXI GPIOs ----------------
set out_pins [lsort [get_bd_pins -quiet -filter {NAME !~ *_ap_vld} ${top_name}_0/layer4_out*]]
if {[llength $out_pins] != $n_out} {
    puts "ERROR: expected $n_out ports layer4_out_N and found [llength $out_pins]: $out_pins"
    puts "       IP pins: [get_bd_pins ${top_name}_0/*]"
    puts "       (if the IP has ONE wide layer4_out port of 120 bits, it must be sliced with xlslice)"
    exit 1
}
puts "        Output ports: $out_pins"
for {set k 0} {$k < $n_out} {incr k} {
    set g [format "axi_gpio_out_%d" $k]
    create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio:2.0 $g
    set_property -dict [list \
        CONFIG.C_GPIO_WIDTH $out_width \
        CONFIG.C_ALL_INPUTS {1} \
        CONFIG.C_IS_DUAL    {0} \
    ] [get_bd_cells $g]
    connect_bd_net [lindex $out_pins $k] [get_bd_pins $g/gpio_io_i]
}

# ---- Reset and SmartConnect ---------------------------------------------------
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:5.0 proc_sys_reset_0
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:1.0 smartconnect_0
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI $n_slaves CONFIG.NUM_CLKS {1}] [get_bd_cells smartconnect_0]

# -- Clocks and resets -----------------------------------------------------------
puts "\n\[4/6\] Connecting clocks and resets..."
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]     [get_bd_pins proc_sys_reset_0/slowest_sync_clk]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0]  [get_bd_pins proc_sys_reset_0/ext_reset_in]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]     [get_bd_pins zynq_ultra_ps_e_0/maxihpm0_fpd_aclk]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]     [get_bd_pins ${top_name}_0/ap_clk]
connect_bd_net [get_bd_pins proc_sys_reset_0/peripheral_reset] [get_bd_pins ${top_name}_0/ap_rst]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]     [get_bd_pins smartconnect_0/aclk]
connect_bd_net [get_bd_pins proc_sys_reset_0/peripheral_aresetn] [get_bd_pins smartconnect_0/aresetn]

set gpios {}
for {set i 0} {$i < $n_in} {incr i}  { lappend gpios [format "axi_gpio_in_%02d" $i] }
lappend gpios axi_gpio_ctrl
for {set k 0} {$k < $n_out} {incr k} { lappend gpios [format "axi_gpio_out_%d" $k] }
foreach g $gpios {
    connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]           [get_bd_pins $g/s_axi_aclk]
    connect_bd_net [get_bd_pins proc_sys_reset_0/peripheral_aresetn] [get_bd_pins $g/s_axi_aresetn]
}

# -- AXI connections ------------------------------------------------------------
puts "\n\[5/6\] Connecting AXI SmartConnect to the slaves..."
connect_bd_intf_net [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM0_FPD] [get_bd_intf_pins smartconnect_0/S00_AXI]
set idx 0
foreach g $gpios {
    connect_bd_intf_net [get_bd_intf_pins smartconnect_0/M[format "%02d" $idx]_AXI] [get_bd_intf_pins $g/S_AXI]
    incr idx
}

puts "        Assigning address map..."
assign_bd_address
puts "        Validating block design..."
validate_bd_design
save_bd_design

# -- Wrapper and build -----------------------------------------------------------
puts "\n\[6/6\] Generating wrapper, synthesis, implementation and bitstream..."
make_wrapper -files [get_files ${project_dir}/${project_name}.srcs/sources_1/bd/${bd_name}/${bd_name}.bd] -top -import

launch_runs synth_1 -jobs 8
wait_on_run synth_1
if {[get_property PROGRESS [get_runs synth_1]] != "100%"} { puts "ERROR: Synthesis failed"; exit 1 }

launch_runs impl_1 -to_step write_bitstream -jobs 8
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] != "100%"} { puts "ERROR: Implementation failed"; exit 1 }

open_run impl_1
write_hw_platform -fixed -include_bit -force -file ${project_dir}/${project_name}.xsa

puts ""
puts "============================================================"
puts "  VIVADO BUILD COMPLETED"
puts "============================================================"
puts "  Bitstream : ${project_dir}/${project_name}.runs/impl_1/${bd_name}_wrapper.bit"
puts "  HWH       : ${project_dir}/${project_name}.gen/sources_1/bd/${bd_name}/hw_handoff/${bd_name}.hwh"
puts ""
puts "  Copy to the Kria with the SAME base name:"
puts "    cp <bit> kria_files/antena_head.bit ; cp <hwh> kria_files/antena_head.hwh"
puts "============================================================"
