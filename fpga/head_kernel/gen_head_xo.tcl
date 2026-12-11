# vivado -mode batch -source gen_head_xo.tcl -tclargs <ip.zip> <output.xo> <kernel.xml>
# Packages the head HLS IP as an .xo (same package_xo mechanism as gen_dpu_xo.tcl of the DPU).
if { $::argc != 3 } { puts "Uso: gen_head_xo.tcl <ip.zip> <out.xo> <kernel.xml>"; exit 1 }
set ipzip [lindex $::argv 0]
set xo    [lindex $::argv 1]
set xml   [lindex $::argv 2]
if {[file exists $xo]} { file delete -force $xo }
file delete -force head_ip_unz
file mkdir head_ip_unz
exec unzip -o -q $ipzip -d head_ip_unz
package_xo -xo_path $xo -kernel_name antena_head_krnl -ip_directory ./head_ip_unz -kernel_xml $xml
puts "XO generated: $xo"
