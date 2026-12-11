"""
Finds WHAT makes execute_async fail with a real image (on the Kria).
Each step is announced BEFORE it runs, with flush: the last ">>" that
appears before the "Segmentation fault" is the culprit.

    cd ~/antenas
    sudo /usr/bin/python3 -X faulthandler dpu_diag.py \
        compiled/b4096_cnx_ft/b4096_cnx_ft.xmodel val_imgs/

(with the DPU app loaded: antena-dpu-head)
"""
import glob
import os
import sys


def step(msg):
    print(">> " + msg)
    sys.stdout.flush()


if len(sys.argv) < 3:
    raise SystemExit(__doc__)
xmodel, img_dir = sys.argv[1], sys.argv[2]

import numpy as np  # noqa: E402

from services.classifier import preprocess  # noqa: E402
from services.dpu_classifier import DPUObjectClassifier  # noqa: E402

step("1 load model + warmup with zeros")
clf = DPUObjectClassifier()
clf.load_model(xmodel)
s = clf.image_size
step("1 OK  in_dims=%s out_dims=%s in_scale=%s out_scale=%s"
     % (clf._in_dims, clf._out_dims, clf._in_scale, clf._out_scale))

rng = np.random.RandomState(0)

step("2 _forward with float32 gaussian noise (WITHOUT OpenCV)")
clf._forward(rng.randn(1, 3, s, s).astype(np.float32))
step("2 OK")

step("3 _forward with noise, 5 times more")
for _ in range(5):
    clf._forward(rng.randn(1, 3, s, s).astype(np.float32))
step("3 OK")

step("4 import cv2 and read an image")
import cv2  # noqa: E402

files = sorted(glob.glob(os.path.join(img_dir, "*", "*")))
if not files:
    files = sorted(glob.glob(os.path.join(img_dir, "*")))
img = cv2.imread(files[0])
step("4 OK  %s forma=%s" % (files[0], None if img is None else img.shape))

step("5 preprocess (OpenCV: resize + cvtColor)")
b = preprocess(img, s)
step("5 OK  batch %s %s min=%.2f max=%.2f flags_C=%s"
     % (b.shape, b.dtype, b.min(), b.max(), b.flags["C_CONTIGUOUS"]))

step("6 _forward with the REAL batch")
out = clf._forward(b)
step("6 OK  logits=%s" % np.round(out, 2))

step("7 classify_crop completo")
print(clf.classify_crop(img))
step("7 OK")
