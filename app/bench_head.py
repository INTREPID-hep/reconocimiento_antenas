"""
Measures the 64->32->5 head in three ways, to compare CPU and FPGA with a breakdown of the times:
  1) CPU: numpy with the weights from head_weights.npz (float)
  2) packing in Python (64 values -> 14 words), which is part of the cost from the CPU
  3) FPGA (antena_head_krnl kernel inside the combined bitstream), broken down: write, wait for the hardware, read

  cd ~/antenas && source ~/hand_demo_venv/bin/activate
  sudo -E $(which python) bench_head.py --weights compiled/b4096_cnx_ft/head_weights.npz --base 0xa0020000
(without --base only the CPU is measured; the FPGA needs antena-dpu-head loaded and sudo because of /dev/mem)
"""
import argparse
import mmap
import os
import struct
import time

import numpy as np

STEP, BITS, IN_WORDS = 16.0, 7, 14


def pack_codes(z):
    codes = np.clip(np.rint(np.asarray(z, dtype=np.float64) * STEP), 0, 127).astype(np.int64)
    big = 0
    for k, c in enumerate(codes):
        big |= int(c) << (BITS * k)
    return [(big >> (32 * j)) & 0xFFFFFFFF for j in range(IN_WORDS)]


def stats(label, ns):
    a = np.sort(np.asarray(ns, dtype=np.float64)) / 1000.0
    print("  %-34s median %8.1f us | p90 %8.1f us | min %8.1f us" % (label, a[len(a) // 2], a[int(0.9 * (len(a) - 1))], a[0]))


ap = argparse.ArgumentParser()
ap.add_argument("--weights", default="compiled/b4096_cnx_ft/head_weights.npz")
ap.add_argument("--base", default="")
ap.add_argument("--n", type=int, default=3000)
a = ap.parse_args()

w = np.load(a.weights)
W1, b1, W2, b2 = w["W1"], w["b1"], w["W2"], w["b2"]
rng = np.random.RandomState(0)
Z = rng.randint(0, 97, (a.n, 64)).astype(np.float64) / 16.0

print("Head 64->32->5, %d random vectors (steps of 1/16 in [0,6])" % a.n)
t = []
for z in Z[:200]:
    np.maximum(z @ W1.T + b1, 0.0) @ W2.T + b2          # calentar
for z in Z:
    t0 = time.perf_counter_ns()
    out = np.maximum(z @ W1.T + b1, 0.0) @ W2.T + b2
    t.append(time.perf_counter_ns() - t0)
stats("CPU numpy (float64, 1 vector)", t)

t = []
for z in Z:
    t0 = time.perf_counter_ns(); pack_codes(z); t.append(time.perf_counter_ns() - t0)
stats("empaquetado 64 -> 14 palabras", t)

if a.base:
    base = int(a.base, 0)
    page = mmap.PAGESIZE
    fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
    off = base & ~(page - 1); d = base - off
    m = mmap.mmap(fd, page, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=off)
    rd = lambda o: struct.unpack_from("<I", m, d + o)[0]
    wr = lambda o, v: struct.pack_into("<I", m, d + o, v & 0xFFFFFFFF)
    tw, tx, tr, tt = [], [], [], []
    ref_ok = 0
    for z in Z:
        words = pack_codes(z)
        t0 = time.perf_counter_ns()
        for j, wd in enumerate(words):
            wr(0x40 + 4 * j, wd)
        wr(0x00, 1)
        t1 = time.perf_counter_ns()
        while not (rd(0x00) & 0x2):
            pass
        t2 = time.perf_counter_ns()
        o = np.array([struct.unpack("<i", struct.pack("<I", rd(0x20 + 4 * k)))[0] / 1024.0 for k in range(5)])
        t3 = time.perf_counter_ns()
        tw.append(t1 - t0); tx.append(t2 - t1); tr.append(t3 - t2); tt.append(t3 - t0)
        ref = np.maximum(z @ W1.T + b1, 0.0) @ W2.T + b2
        ref_ok += int(o.argmax() == ref.argmax())
    print("FPGA (via registers, per-vector breakdown):")
    stats("escribir 14 palabras + ap_start", tw)
    stats("esperar a ap_done (hardware)", tx)
    stats("leer 5 logits", tr)
    stats("TOTAL (without packing)", tt)
    print("  same class as numpy: %.2f%%  (head quantization on the FPGA)" % (100.0 * ref_ok / a.n))
else:
    print("(without --base: FPGA not measured)")
