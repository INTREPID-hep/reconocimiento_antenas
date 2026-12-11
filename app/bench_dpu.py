"""
Runs on the KRIA (app venv, where xir and vart are). Measures an .xmodel and says what lands on the DPU and what on the CPU.

  cd ~/antenas && source ~/hand_demo_venv/bin/activate
  sudo xmutil unloadapp; sudo xmutil loadapp antena-dpu-head
  sudo -E $(which python) bench_dpu.py compiled/b4096_cnx_ft/b4096_cnx_ft.xmodel 50

Prints: subgraphs (DPU/CPU, with the operator types of the CPU ones), input and output dimensions,
and the latency per pass (median and p90) with a zero input. To compare, also pass it
compiled/b4096_embed/b4096_embed.xmodel (the split ResNet50).
"""
import statistics
import sys
import time

import numpy as np
import vart
import xir


def main():
    path = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    graph = xir.Graph.deserialize(path)
    subs = graph.get_root_subgraph().toposort_child_subgraph()
    dpu = []
    print("Subgraphs: %d" % len(subs))
    for i, s in enumerate(subs):
        dev = s.get_attr("device") if s.has_attr("device") else "?"
        ops = list(s.get_ops())
        types = sorted(set(o.get_type() for o in ops))
        if dev.upper() == "DPU":
            dpu.append(s)
            print("  [%d] DPU  %-28s %4d ops" % (i, s.get_name()[:28], len(ops)))
        else:
            print("  [%d] %-4s %-28s %4d ops  types: %s" % (i, dev, s.get_name()[:28], len(ops), types))
    if not dpu:
        sys.exit("Ningun subgrafo DPU")
    if len(dpu) > 1:
        print("WARNING: %d DPU subgraphs (the model is split; there will be round trips to the CPU)" % len(dpu))

    runner = vart.Runner.create_runner(dpu[0], "run")
    in_t = runner.get_input_tensors()[0]
    out_t = runner.get_output_tensors()[0]
    print("input %s fix_point=%s | output %s fix_point=%s"
          % (tuple(in_t.dims), in_t.get_attr("fix_point"), tuple(out_t.dims), out_t.get_attr("fix_point")))
    inp = np.zeros(tuple(in_t.dims), dtype=np.int8)
    out = np.empty(tuple(out_t.dims), dtype=np.int8)

    for _ in range(5):
        runner.wait(runner.execute_async([inp], [out]))
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        runner.wait(runner.execute_async([inp], [out]))
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    print("DPU latency per pass (batch %d): median %.2f ms | p90 %.2f ms | min %.2f ms"
          % (in_t.dims[0], statistics.median(ts), ts[int(0.9 * (len(ts) - 1))], ts[0]))


if __name__ == "__main__":
    main()
