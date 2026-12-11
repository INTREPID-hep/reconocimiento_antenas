"""
Shows how a compiled .xmodel was split: which subgraphs go to the
DPU and which to the CPU, with their operators and input/output tensors.

It works in the Vitis AI container (python of the vitis-ai-pytorch env) and on
the Kria (with the system python3, which ships `xir`):

    python inspect_xmodel.py compiled/mobilenetv3_ptq/mobilenetv3_ptq.xmodel

Important for dpu_classifier.py: that classifier only runs the FIRST
DPU subgraph. If CPU subgraphs show up here (before or after the DPU), they must
be run too or the output will not be the final logits.
"""
import collections
import sys

import xir

if len(sys.argv) != 2:
    sys.exit(__doc__)

graph = xir.Graph.deserialize(sys.argv[1])
subgraphs = graph.get_root_subgraph().toposort_child_subgraph()
print("Subgrafos: %d" % len(subgraphs))


def tensors_str(ts):
    out = []
    for t in ts:
        try:
            out.append("%s%s" % (t.name, list(t.dims)))
        except Exception:
            out.append(str(t))
    return ", ".join(out) if out else "-"


for i, sg in enumerate(subgraphs):
    device = sg.get_attr("device") if sg.has_attr("device") else "?"
    ops = list(sg.get_ops())
    counts = collections.Counter(op.get_type() for op in ops)
    print("\n=== Subgrafo %d: %s | device=%s | %d operadores" % (i, sg.get_name(), device, len(ops)))
    for key in ("dpu_fingerprint", "dpu_name"):
        try:
            if sg.has_attr(key):
                print("    %s = %s" % (key, sg.get_attr(key)))
        except Exception:
            pass
    try:
        print("    entradas: %s" % tensors_str(sg.get_input_tensors()))
        print("    salidas : %s" % tensors_str(sg.get_output_tensors()))
    except Exception as e:  # algunas versiones no exponen esto
        print("    (could not read the tensors: %s)" % e)
    print("    operator types: %s" % dict(counts))
    if str(device).upper() != "DPU":
        print("    operadores (CPU):")
        for op in ops[:60]:
            print("      - %s  [%s]" % (op.get_name(), op.get_type()))
        if len(ops) > 60:
            print("      ... and %d more" % (len(ops) - 60))