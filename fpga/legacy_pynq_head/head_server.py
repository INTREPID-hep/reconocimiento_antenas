"""
Local server for the 64 -> 32 -> 5 head on the FPGA. The app ("split" backend) sends it the vector of
64 codes (uint8, value*16) and receives the 5 logits. This way the app stays in its own Python environment and
only this process needs PYNQ and root.

    cd ~/fpga_head
    sudo bash -c 'source /etc/profile.d/pynq_venv.sh && python3 head_server.py --bit antena_head.bit'

Without the FPGA (to test the rest):  python3 head_server.py --fake head_weights.npz
   (the same head in numpy, on the CPU)

Protocol:  POST /logits  with 64 bytes  ->  {"logits":[5 floats], "ms": FPGA time}
            GET  /health  ->  {"ok":true,"mode":"fpga"|"fake"}
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

N = 64


class FakeHead(object):
    """The head in float with numpy (reference, does not use the FPGA)."""

    def __init__(self, npz):
        d = np.load(npz)
        self.W1, self.b1, self.W2, self.b2 = d["W1"], d["b1"], d["W2"], d["b2"]

    def logits(self, z):
        h = np.maximum(self.W1 @ np.asarray(z, dtype=np.float64) + self.b1, 0)
        return (self.W2 @ h + self.b2).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bit", default="antena_head.bit")
    ap.add_argument("--fake", default="", help="head_weights.npz: use the numpy head instead of the FPGA")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5055)
    a = ap.parse_args()

    if a.fake:
        head, mode = FakeHead(a.fake), "fake"
    else:
        from head_pynq import HeadFPGA
        head, mode = HeadFPGA(a.bit), "fpga"
    lock = threading.Lock()
    stats = {"n": 0, "ms": 0.0}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            n = max(1, stats["n"])
            self._send({"ok": True, "mode": mode, "calls": stats["n"], "mean_ms": round(stats["ms"] / n, 3)})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            codes = np.frombuffer(self.rfile.read(n), dtype=np.uint8)
            if codes.size != N or codes.max() > 127:
                return self._send({"error": "expected %d bytes with values 0..127" % N}, 400)
            with lock:
                t0 = time.perf_counter()
                out = head.logits(codes.astype(np.float64) / 16.0)
                ms = (time.perf_counter() - t0) * 1000.0
                stats["n"] += 1
                stats["ms"] += ms
            self._send({"logits": [float(v) for v in out], "ms": round(ms, 3)})

    srv = ThreadingHTTPServer((a.host, a.port), H)
    print("Head (%s) listening on http://%s:%d   (Ctrl+C to stop)" % (mode, a.host, a.port), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
