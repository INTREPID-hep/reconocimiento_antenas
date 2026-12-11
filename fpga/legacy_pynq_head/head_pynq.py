"""
Test on the Kria (PYNQ image) of the 64 -> 32 -> 5 head built with build_vivado_head.tcl.

  scp antena_head.bit antena_head.hwh  <kria>:<overlays folder>      (same base name)
  scp embed_r50/emb_test.npz head_pynq.py <kria>:...
  python3 head_pynq.py --bit antena_head.bit --emb emb_test.npz

What it does: packs each 64-value vector (steps of 1/16, 7 bits each) into 14 32-bit words,
writes them to the 14 input AXI GPIOs, raises ap_start, reads the 5 output AXI GPIOs (24 bits, ap_fixed<24,14>,
i.e. 10 decimals) and compares with the PyTorch logits (the ones saved by dump_embeddings.py).

Without PYNQ it also serves to check the packing:  python3 head_pynq.py --selftest
"""
import argparse
import time

import numpy as np

N_VALUES, BITS, STEP = 64, 7, 16          # 64 values of 7 bits; code = value * 16 (0..96)
IN_WORDS = (N_VALUES * BITS) // 32        # 448 / 32 = 14
OUT_FRAC = 10                             # ap_fixed<24,14>: 24 bits, 14 enteros, 10 decimales


def pack(z):
    """z: 64 values (multiples of 1/16 in [0, 6]) -> 14 uint32 words. Value k goes in bits [7k, 7k+6]."""
    codes = np.clip(np.rint(np.asarray(z, dtype=np.float64) * STEP), 0, 127).astype(np.int64)
    big = 0
    for k, c in enumerate(codes):
        big |= int(c) << (BITS * k)
    return [(big >> (32 * j)) & 0xFFFFFFFF for j in range(IN_WORDS)]


def to_signed24(raw):
    raw &= 0xFFFFFF
    return raw - (1 << 24) if raw & 0x800000 else raw


def unpack_logit(raw):
    return to_signed24(raw) / float(1 << OUT_FRAC)


class HeadFPGA:
    def __init__(self, bit_path):
        from pynq import Overlay
        self.ol = Overlay(bit_path)
        self.ins = [getattr(self.ol, "axi_gpio_in_%02d" % i) for i in range(IN_WORDS)]
        self.outs = [getattr(self.ol, "axi_gpio_out_%d" % k) for k in range(5)]
        self.ctrl = self.ol.axi_gpio_ctrl

    def logits(self, z):
        for g, w in zip(self.ins, pack(z)):
            g.mmio.write(0x00, w)                      # channel 1: data
        self.ctrl.mmio.write(0x00, 1)                  # ap_start high (held until the result is read)
        t0 = time.time()
        while not (self.ctrl.mmio.read(0x08) & 1) and time.time() - t0 < 0.005:   # canal 2, bit 0 = ap_done
            pass
        time.sleep(0.0005)                             # the outputs are stable: the input does not change
        out = [unpack_logit(g.mmio.read(0x00)) for g in self.outs]
        self.ctrl.mmio.write(0x00, 0)
        return np.array(out, dtype=np.float32)


def selftest():
    rng = np.random.RandomState(0)
    z = rng.randint(0, 97, N_VALUES) / 16.0
    words = pack(z)
    big = sum(w << (32 * j) for j, w in enumerate(words))
    back = np.array([(big >> (BITS * k)) & 0x7F for k in range(N_VALUES)]) / 16.0
    assert np.array_equal(back, z), "empaquetado mal"
    for v in (-3.25, 0.0, 12.5, -0.0009765625, 8191.0):
        raw = int(round(v * (1 << OUT_FRAC))) & 0xFFFFFF
        assert unpack_logit(raw) == v, v
    print("packing OK (%d 32-bit words) and 24-bit logits OK" % len(words))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bit", default="antena_head.bit")
    ap.add_argument("--emb", default="emb_test.npz")
    ap.add_argument("--n", type=int, default=0, help="0 = all")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    d = np.load(a.emb)
    z, y, ref = d["emb"], d["y"], d["logits"]
    n = a.n or len(y)
    fpga = HeadFPGA(a.bit)
    t0 = time.time()
    out = np.stack([fpga.logits(z[i]) for i in range(n)])
    dt = (time.time() - t0) / n
    print("%d vectors, %.2f ms per vector (includes writing 14 + reading 5 registers over AXI)" % (n, dt * 1000))
    print("FPGA accuracy   : %.2f%%" % (100 * (out.argmax(1) == y[:n]).mean()))
    print("PyTorch accuracy: %.2f%%" % (100 * (ref[:n].argmax(1) == y[:n]).mean()))
    print("same class: %.2f%%   mean error |logit| = %.4f" % (
        100 * (out.argmax(1) == ref[:n].argmax(1)).mean(), np.abs(out - ref[:n]).mean()))


if __name__ == "__main__":
    main()
