"""SPLIT network with the extractor on the DPU and the head on the FPGA, BOTH in the same bitstream.

    crop --> [ ConvNeXt-S + Linear(->64) ]  (DPU, VART, int8)
            --> 64-value vector, clipped to [0, 6] and rounded to 1/16        (CPU)
            --> 14 32-bit words over AXI-lite --> [ 64->32->5 ] (antena_head_krnl kernel) --> 5 logits

Requires the combined firmware to be loaded:
    sudo xmutil unloadapp; sudo xmutil loadapp antena-dpu-head
The head is driven through registers via /dev/mem (needs root: run_split_dpu_fpga.sh uses sudo -E).

Variables:  HEAD_BASE (0xA0020000, address of the head_1 kernel in the .xclbin)
            HEAD_VERIFY=N  compares the first N vectors with the numpy head (head_weights.npz) and prints the result
Register map (xantena_head_krnl_hw.h): 0x00 control (bit0 start, bit1 done, bit2 idle),
0x20..0x33 out_r[5] (int32, logit = value/1024), 0x40..0x77 in_r[14] (packing of head_pynq.pack()).
"""
import mmap
import os
import struct
import time

import numpy as np

from services.dpu_classifier import DPUObjectClassifier
from services.split_dpu_classifier import EMB_MAX, STEP, SplitDPUObjectClassifier

N_VALUES, BITS, IN_WORDS, N_OUT, OUT_FRAC = 64, 7, 14, 5, 10


def pack_codes(z):
    """64 values (multiples of 1/16 in [0, 6]) -> 14 uint32 words; value k goes in bits [7k, 7k+6]."""
    codes = np.clip(np.rint(np.asarray(z, dtype=np.float64) * STEP), 0, 127).astype(np.int64)
    big = 0
    for k, c in enumerate(codes):
        big |= int(c) << (BITS * k)
    return [(big >> (32 * j)) & 0xFFFFFFFF for j in range(IN_WORDS)]


class HeadFPGA:
    def __init__(self, base):
        page = mmap.PAGESIZE
        self._fd = os.open("/dev/mem", os.O_RDWR | os.O_SYNC)
        off = base & ~(page - 1)
        self._delta = base - off
        self._m = mmap.mmap(self._fd, page, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=off)

    def close(self):
        try:
            self._m.close()
            os.close(self._fd)
        except Exception:
            pass

    def _rd(self, o):
        return struct.unpack_from("<I", self._m, self._delta + o)[0]

    def _wr(self, o, v):
        struct.pack_into("<I", self._m, self._delta + o, v & 0xFFFFFFFF)

    def logits(self, z):
        for j, w in enumerate(pack_codes(z)):
            self._wr(0x40 + 4 * j, w)
        self._wr(0x00, 1)                                           # ap_start
        t0 = time.time()
        while not (self._rd(0x00) & 0x2):                           # ap_done (cleared on read)
            if time.time() - t0 > 0.05:
                raise RuntimeError("The FPGA head does not respond (ap_done never rises; control=0x%08x). "
                                   "Is antena-dpu-head loaded? Is HEAD_BASE correct?" % self._rd(0x00))
        return np.array([struct.unpack("<i", struct.pack("<I", self._rd(0x20 + 4 * k)))[0] / float(1 << OUT_FRAC)
                         for k in range(N_OUT)], dtype=np.float32)


class SplitDPUFPGAObjectClassifier(SplitDPUObjectClassifier):
    def __init__(self):
        super().__init__()
        self._fpga = None
        self._verify_left = int(os.environ.get("HEAD_VERIFY", "0") or 0)
        self._verify_maxdiff = 0.0

    def _check_output_dims(self, subgraphs, dpu_sgs) -> None:       # called before the warmup
        super()._check_output_dims(subgraphs, dpu_sgs)
        if self._fpga is not None:
            self._fpga.close()
        base = int(os.environ.get("HEAD_BASE", "0xA0020000"), 0)
        self._fpga = HeadFPGA(base)
        print("[SplitDPU+FPGA] Head on the FPGA, address 0x%08X (control register 0x%08x)"
              % (base, self._fpga._rd(0x00)))

    def _forward(self, batch_nchw: np.ndarray) -> np.ndarray:
        z = DPUObjectClassifier._forward(self, batch_nchw)           # (N, 64) float, DPU output
        z = np.rint(np.clip(z, 0.0, EMB_MAX) * STEP) / STEP           # ReLU6 + 1/16 step
        out = np.stack([self._fpga.logits(zi) for zi in z]).astype(np.float32)
        if self._verify_left > 0:                                      # optional comparison with numpy
            W1, b1, W2, b2 = self._head_w
            ref = (np.maximum(z @ W1.T + b1, 0.0) @ W2.T + b2).astype(np.float32)
            n = min(self._verify_left, len(z))
            self._verify_maxdiff = max(self._verify_maxdiff, float(np.abs(out[:n] - ref[:n]).max()))
            self._verify_left -= n
            print("[SplitDPU+FPGA] verification: max|FPGA - numpy| = %.4f, same class: %s"
                  % (self._verify_maxdiff, bool((out[:n].argmax(1) == ref[:n].argmax(1)).all())))
        return out
