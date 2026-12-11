"""
Measures the BOARD POWER while the extractor (ConvNeXt-S float32) runs on the Kria CPU,
and computes the energy per inference to compare it with the DPU.

Runs on the KRIA, with the app STOPPED and the same firmware loaded as when you measured the DPU (antena-dpu-head).
It does three things in a row:
  1) idle: measures the power with the CPU idle (idle_s seconds)
  2) load: runs the extractor in a loop (runs inferences) and samples the power every 0.1 s
  3) results: mean power, increment over idle, and energy per inference

  cd ~/antenas && ~/hand_demo_venv/bin/python bench_power_cpu.py extractor_cnx.onnx
  (options: --threads 4 --runs 20 --idle-s 15 --hwmon /sys/class/hwmon/hwmon2)

No sudo needed: reading hwmon is public.
"""
import argparse
import os
import sys
import threading
import time

import numpy as np
import onnxruntime as ort

ap = argparse.ArgumentParser()
ap.add_argument("onnx")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--runs", type=int, default=20, help="inferences under load (with 4 threads ~30 s)")
ap.add_argument("--idle-s", type=float, default=15.0, help="idle seconds")
ap.add_argument("--hwmon", default="/sys/class/hwmon/hwmon2")
ap.add_argument("--dpu-ms", type=float, default=35.6, help="latencia DPU medida (ms)")
ap.add_argument("--dpu-delta-w", type=float, default=2.94, help="DPU power increment over idle (W)")
a = ap.parse_args()

pw_path = os.path.join(a.hwmon, "power1_input")
if not os.path.exists(pw_path):
    sys.exit("no existe %s (mira: ls /sys/class/hwmon/*/name)" % pw_path)
try:
    name = open(os.path.join(a.hwmon, "name")).read().strip()
except OSError:
    name = "?"
print("sensor: %s (%s)" % (pw_path, name))


class Sampler(threading.Thread):
    def __init__(self, path, dt=0.1):
        super().__init__(daemon=True)
        self.path, self.dt, self.v = path, dt, []
        self.ev = threading.Event()

    def run(self):
        while not self.ev.is_set():
            with open(self.path) as f:
                self.v.append(int(f.read()) / 1e6)  # uW -> W
            time.sleep(self.dt)

    def stop(self):
        self.ev.set()
        self.join()
        return np.array(self.v)


def resumen(v):
    return "mean %.3f W | min %.3f | max %.3f | std %.3f | %d samples" % (v.mean(), v.min(), v.max(), v.std(), len(v))


# load the session BEFORE measuring (loading the model uses CPU and is not inference)
so = ort.SessionOptions()
so.intra_op_num_threads = a.threads
s = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"])
inp = s.get_inputs()[0].name
x = np.random.rand(1, 3, 224, 224).astype(np.float32)
for _ in range(2):
    s.run(None, {inp: x})
time.sleep(5)  # let it settle after loading

print("1) reposo %.0f s (no toques nada)..." % a.idle_s)
sm = Sampler(pw_path)
sm.start()
time.sleep(a.idle_s)
idle = sm.stop()
print("   reposo:", resumen(idle))

print("2) carga: %d inferencias, %d hilos..." % (a.runs, a.threads))
sm = Sampler(pw_path)
sm.start()
t0 = time.perf_counter()
for _ in range(a.runs):
    s.run(None, {inp: x})
dt = time.perf_counter() - t0
load = sm.stop()
print("   carga: ", resumen(load))

lat = dt / a.runs  # s per inference
p_idle, p_load = idle.mean(), load.mean()
d = p_load - p_idle
e_total = p_load * lat * 1000   # mJ, placa entera
e_delta = d * lat * 1000        # mJ, only the increment over idle
e_dpu = a.dpu_delta_w * a.dpu_ms  # W * ms = mJ

print("\n3) result (whole board, hwmon)")
print("   latencia extractor CPU (%d hilos): %.0f ms" % (a.threads, lat * 1000))
print("   potencia: reposo %.2f W -> carga %.2f W (incremento %.2f W)" % (p_idle, p_load, d))
print("   energy/inference CPU: %.0f mJ incremental (%.0f mJ including idle)" % (e_delta, e_total))
print("   energia/inferencia DPU: %.0f mJ incremental (%.2f W x %.1f ms, medidas anteriores)" % (e_dpu, a.dpu_delta_w, a.dpu_ms))
if e_dpu > 0:
    print("   -> CPU / DPU = %.1fx in incremental energy per inference" % (e_delta / e_dpu))
if len(load) < 50:
    print("   WARNING: only %d samples under load; raise --runs so it lasts at least 5-10 s" % len(load))
print("\nNOTE: whole-board power, not just the chip; always compare increment against increment.")
