#!/usr/bin/env python3
"""
Test of the head INSIDE the combined bitstream (DPU + head). Runs on the KRIA, as root, without PYNQ or XRT:
direct register access with /dev/mem.

  cd ~/fpga_head && sudo python3 head_mmio.py --base 0xA0010000 --emb emb_test_cnx.npz

--base is the address of the 'antena_head_krnl' kernel (it comes from the IP_LAYOUT of the .xclbin, see fpga/firmware/ip_layout.txt).
Registers (xantena_head_krnl_hw.h): 0x00 control (bit0 ap_start, bit1 ap_done, bit2 ap_idle),
0x20..0x33 out_r[5] (int32, logit = value/1024), 0x40..0x77 in_r[14] (the packing of head_pynq.pack()).
"""
import argparse
import mmap
import os
import struct
import time

import numpy as np

N_VALUES, BITS, STEP, IN_WORDS = 64, 7, 16, 14
OUT_FRAC = 10


def pack(z):
    codes = np.clip(np.rint(np.asarray(z, dtype=np.float64) * STEP), 0, 127).astype(np.int64)
    big = 0
    for k, c in enumerate(codes):
        big |= int(c) << (BITS * k)
    return [(big >> (32 * j)) & 0xFFFFFFFF for j in range(IN_WORDS)]


class Head:
    def __init__(self, base):
        page = mmap.PAGESIZE
        self.fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        off = base & ~(page - 1)
        self.delta = base - off
        self.m = mmap.mmap(self.fd, page, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=off)

    def rd(self, o):
        return struct.unpack_from("<I", self.m, self.delta + o)[0]

    def wr(self, o, v):
        struct.pack_into("<I", self.m, self.delta + o, v & 0xFFFFFFFF)

    def logits(self, z):
        for j, w in enumerate(pack(z)):
            self.wr(0x40 + 4 * j, w)
        self.wr(0x00, 1)                                   # ap_start
        t0 = time.time()
        while not (self.rd(0x00) & 0x6) and time.time() - t0 < 0.05:   # ap_done o ap_idle
            pass
        out = [struct.unpack("<i", struct.pack("<I", self.rd(0x20 + 4 * k)))[0] / float(1 << OUT_FRAC)
               for k in range(5)]
        return np.array(out, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="kernel base address, e.g. 0xA0010000")
    ap.add_argument("--emb", default="emb_test_cnx.npz")
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    d = np.load(a.emb)
    z, y, ref = d["emb"], d["y"], d["logits"]
    n = a.n or len(y)
    h = Head(int(a.base, 0))
    print("control register before starting: 0x%08x" % h.rd(0x00))
    t0 = time.time()
    out = np.stack([h.logits(z[i]) for i in range(n)])
    dt = (time.time() - t0) / n * 1000
    print("%d vectors, %.3f ms per vector (write 14 + read 5 registers)" % (n, dt))
    print("FPGA accuracy   : %.2f%%   (expected 89.43%%)" % (100 * (out.argmax(1) == y[:n]).mean()))
    print("PyTorch accuracy: %.2f%%" % (100 * (ref[:n].argmax(1) == y[:n]).mean()))
    print("same class: %.2f%%   mean error |logit| = %.4f" % (
        100 * (out.argmax(1) == ref[:n].argmax(1)).mean(), np.abs(out - ref[:n]).mean()))


if __name__ == "__main__":
    main()
