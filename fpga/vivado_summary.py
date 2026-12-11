"""
Summarizes utilization and timing of a Vitis (v++) build from its already generated .rpt reports.
READ-ONLY: it does not launch Vivado or recompile. Runs on the CLUSTER (Python stdlib, plain python3 is enough).

  python3 vivado_summary.py <binary_container_N> [<other_binary_container>]

With two folders it prints one column per build and the difference (e.g. DPU alone versus DPU + head).
<binary_container_N> is the build output folder (the one with link/, int/, sd_card/...).

It looks for the reports in the usual paths with glob (cheap). Only if they do not show up, it does a
depth-limited search inside that folder (link/ and reports/), and warns about it.
"""
import glob
import os
import re
import sys

UTIL_PATTERNS = [
    "reports/link/imp/impl_1_full_util_routed.rpt",
    "_x/reports/link/imp/impl_1_full_util_routed.rpt",
    "link/vivado/vpl/prj/prj.runs/impl_1/*_utilization_placed.rpt",
    "link/vivado/vpl/prj/prj.runs/impl_1/*utilization*.rpt",
    "link/vivado/vpl/output/*util*.rpt",
    "reports/link/imp/*util*routed*.rpt",
]
TIMING_PATTERNS = [
    "reports/link/imp/impl_1_hw_bb_locked_timing_summary_routed.rpt",
    "_x/reports/link/imp/impl_1_hw_bb_locked_timing_summary_routed.rpt",
    "reports/link/imp/impl_1_*timing_summary_routed.rpt",
    "link/vivado/vpl/prj/prj.runs/impl_1/*timing_summary_routed.rpt",
    "link/vivado/vpl/output/*timing_summary*routed*.rpt",
    "link/vivado/vpl/prj/prj.runs/impl_1/*timing_summary*.rpt",
]
LABELS = ["CLB LUTs", "CLB Registers", "Block RAM Tile", "URAM", "DSPs"]


def first_glob(d, patterns):
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(d, pat)))
        if hits:
            return hits[0]
    return None


def bounded_search(d, kind, max_depth=8):
    """Plan B: depth-limited walk of link/ and reports/ (it can be slow on NFS)."""
    want = (lambda n: "util" in n.lower()) if kind == "util" else (lambda n: "timing_summary" in n.lower())
    best = None
    for sub in ("reports", "link", "_x"):
        root = os.path.join(d, sub)
        if not os.path.isdir(root):
            continue
        base = root.rstrip(os.sep).count(os.sep)
        for cur, dirs, files in os.walk(root):
            if cur.count(os.sep) - base >= max_depth:
                dirs[:] = []
            for f in files:
                if f.endswith(".rpt") and want(f) and "routed" in f and "hier" not in f.lower():
                    p = os.path.join(cur, f)
                    if best is None or len(p) < len(best):
                        best = p
        if best:
            return best
    return None


def locate(d, kind):
    pats = UTIL_PATTERNS if kind == "util" else TIMING_PATTERNS
    p = first_glob(d, pats)
    if p:
        return p, False
    return bounded_search(d, kind), True


def parse_util(path):
    out = {}
    for line in open(path, errors="replace"):
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 4:
            continue
        label = cells[0].rstrip("*").strip()
        if label in LABELS and label not in out:
            nums = cells[1:]
            out[label] = (nums[0], nums[-2], nums[-1])    # used, available, % (accepts with/without "Prohibited")
    return out


def parse_timing(path):
    txt = open(path, errors="replace").read().splitlines()
    res = {"wns": None, "tns": None, "whs": None, "ths": None, "wpws": None, "met": None, "clocks": [], "path": path}
    for i, line in enumerate(txt):
        if "WNS(ns)" in line and "TNS(ns)" in line and res["wns"] is None:
            for nxt in txt[i + 1:i + 6]:
                parts = nxt.split()
                if parts and re.fullmatch(r"-?\d+(\.\d+)?", parts[0]):
                    v = parts
                    if len(v) >= 12:
                        res.update(wns=v[0], tns=v[1], whs=v[4], ths=v[5], wpws=v[8])
                    break
        if "All user specified timing constraints are met" in line:
            res["met"] = True
        if "Timing constraints are not met" in line:
            res["met"] = False
    in_clk = False
    for line in txt:
        if line.strip().startswith("Clock Summary") or line.strip() == "Clock Summary":
            in_clk = True
            continue
        if in_clk:
            m = re.match(r"^(\S+)\s+\{[^}]*\}\s+(-?[\d.]+)\s+(-?[\d.]+)\s*$", line.strip())
            if m:
                res["clocks"].append((m.group(1), m.group(3)))
            elif line.strip().startswith(("Intra Clock", "Inter Clock", "---", "3.")) and res["clocks"]:
                in_clk = False
    return res


def main():
    dirs = sys.argv[1:]
    if not dirs:
        sys.exit(__doc__)
    results = []
    for d in dirs:
        d = d.rstrip("/")
        if not os.path.isdir(d):
            sys.exit("The folder %s does not exist" % d)
        up, ub = locate(d, "util")
        tp, tb = locate(d, "timing")
        print("== %s" % d)
        print("   utilization report    : %s%s" % (up, "  (restricted search)" if ub and up else ""))
        print("   timing report         : %s%s" % (tp, "  (restricted search)" if tb and tp else ""))
        results.append((d, parse_util(up) if up else {}, parse_timing(tp) if tp else None))

    print("\nUTILIZATION (used / available, % of the device)")
    head = "  %-16s" % "recurso"
    for d, _, _ in results:
        head += " | %-26s" % os.path.basename(d)[:26]
    if len(results) == 2:
        head += " | diferencia"
    print(head)
    for lab in LABELS:
        row = "  %-16s" % lab
        vals = []
        for _, u, _ in results:
            if lab in u:
                us, av, pc = u[lab]
                row += " | %9s/%-8s %6s%%" % (us, av, pc)
                try:
                    vals.append(float(us))
                except ValueError:
                    vals.append(None)
            else:
                row += " | %-26s" % "(no encontrado)"
                vals.append(None)
        if len(results) == 2 and None not in vals:
            row += " | %+g" % (vals[1] - vals[0])
        print(row)

    print("\nTEMPORIZACION (post-implementacion)")
    for d, _, t in results:
        if not t:
            print("  %s: no timing report" % os.path.basename(d))
            continue
        print("  %s: WNS=%s ns  TNS=%s  WHS=%s ns  THS=%s  WPWS=%s ns  restricciones cumplidas: %s" % (
            os.path.basename(d), t["wns"], t["tns"], t["whs"], t["ths"], t["wpws"],
            {True: "YES", False: "NO", None: "(unknown)"}[t["met"]]))
        if t["clocks"]:
            print("     relojes (MHz): " + ", ".join("%s=%s" % (n[:40], f) for n, f in t["clocks"][:10]))
        else:
            print("     clocks: could not be read; raw lines after 'Clock Summary' (if any):")
            raw = open(t["path"], errors="replace").read().splitlines()
            idx = [i for i, l in enumerate(raw) if "Clock Summary" in l]
            if idx:
                for l in raw[idx[-1]:idx[-1] + 14]:
                    print("       | " + l.rstrip()[:130])
            else:
                print("       (the report does not contain a 'Clock Summary' section)")

    print("\nREPORTS USED (to cite in the documentation):")
    for d in dirs:
        up, _ = locate(d.rstrip("/"), "util")
        tp, _ = locate(d.rstrip("/"), "timing")
        print("    %s\n      util  : %s\n      timing: %s" % (os.path.basename(d.rstrip("/")), up, tp))


if __name__ == "__main__":
    main()
