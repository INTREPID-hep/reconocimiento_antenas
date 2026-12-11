import vitis, os
xsa = os.path.expanduser("~/kria-vitis-platforms/kv260/platforms/vivado/kv260_ispMipiRx_vcu_DP/project/kv260_ispMipiRx_vcu_DP.xsa")
ws = os.path.expanduser("~/vitis_ws_pfm")
client = vitis.create_client()
client.set_workspace(path=ws)
p = client.create_platform_component(name="kv260_ispMipiRx_vcu_DP", hw_design=xsa, cpu="psu_cortexa53", os="linux", domain_name="smp_linux")
print("build:", p.build())
vitis.dispose()
