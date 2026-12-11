"""
Checks that MediaPipe and the DPU (VART) coexist in the SAME process, before
starting the full app. Both ship C++ libraries (protobuf, etc.) and
on some systems they clash: if so, the process dies with a Segmentation fault
and here you can see in which step.

    cd ~/antenas
    sudo xmutil unloadapp; sudo xmutil loadapp antena-dpu-head
    sudo ~/hand_demo_venv/bin/python -X faulthandler test_mp_dpu.py compiled/b4096_cnx_ft/b4096_cnx_ft.xmodel mano.jpg
"""
import sys
import time


def step(msg):
    print(">> " + msg)
    sys.stdout.flush()


if len(sys.argv) < 3:
    raise SystemExit(__doc__)
xmodel, image = sys.argv[1], sys.argv[2]

import cv2  # noqa: E402

from services.mediapipe_hands import HandTracker  # noqa: E402

frame = cv2.imread(image)
if frame is None:
    raise SystemExit("Could not read %s" % image)

step("1 MediaPipe alone (3 passes)")
tracker = HandTracker(max_num_hands=1)
for _ in range(3):
    _, p = tracker.process(frame)
step("1 OK  hands=%d" % p["num_hands"])

step("2 load the DPU (xir/vart) with MediaPipe already loaded")
from services.dpu_classifier import DPUObjectClassifier  # noqa: E402

clf = DPUObjectClassifier()
clf.load_model(xmodel)
step("2 OK")

step("3 clasificar un recorte")
print(clf.classify_crop(frame))
step("3 OK")

step("4 alternar MediaPipe y DPU 30 veces")
t0 = time.time()
for _ in range(30):
    tracker.process(frame)
    clf.classify_batch([frame, frame])
dt = (time.time() - t0) / 30
step("4 OK  %.0f ms per loop (MediaPipe + 2 crops on the DPU)" % (dt * 1000))
print("ALL OK: MediaPipe and DPU coexist in the same process")
