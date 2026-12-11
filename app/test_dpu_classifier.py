"""
Test of the classifier on the DPU (on the Kria, WITHOUT a camera).

Run it from the project root (where services/ lives), with the
B4096 app loaded and with the system python (which ships xir/vart):

    sudo xmutil unloadapp; sudo xmutil loadapp antena-dpu-head
    sudo /usr/bin/python3 -X faulthandler test_dpu_classifier.py \
        compiled/b4096_cnx_ft/b4096_cnx_ft.xmodel val_imgs/

(the xmodel must be compiled for B4096; with the kv260-smartcam app, which
is B3136, the DPU hangs with this model)

`val_imgs/` can have one subfolder per class (A/, B/, E/...; the accuracy is
computed) or be a flat folder of images (latency and prediction
only).
Compare the accuracy obtained here with the one from the --mode test pass
of the quantization on the PC: they should be very similar. If the Kria one is
much worse, suspect the preprocessing or the input/output scales.
"""
import glob
import os
import sys
import time

import cv2
import numpy as np

from services.dpu_classifier import DPUObjectClassifier

if len(sys.argv) < 3:
    raise SystemExit(__doc__)
xmodel, img_dir = sys.argv[1], sys.argv[2]

clf = DPUObjectClassifier()
clf.load_model(xmodel)

exts = ("jpg", "jpeg", "png", "bmp")
items = []  # (path, true label or None)
subdirs = [d for d in sorted(os.listdir(img_dir)) if os.path.isdir(os.path.join(img_dir, d))]
if subdirs:
    for d in subdirs:
        for e in exts:
            items += [(p, d) for p in glob.glob(os.path.join(img_dir, d, "*." + e))]
else:
    for e in exts:
        items += [(p, None) for p in glob.glob(os.path.join(img_dir, "*." + e))]
if not items:
    raise SystemExit("No images in %s" % img_dir)

times, correct, total = [], 0, 0
for path, truth in items:
    img = cv2.imread(path)
    if img is None:
        continue
    t0 = time.perf_counter()
    r = clf.classify_crop(img)
    times.append((time.perf_counter() - t0) * 1000.0)
    if truth is not None:
        total += 1
        correct += int(r["label"] == truth)
    else:
        print("%s -> %s (%.2f)" % (os.path.basename(path), r["label"], r["confidence"]))

warm = times[3:] if len(times) > 6 else times
print("\nImagenes: %d" % len(times))
print("Mean latency (preprocess+DPU+softmax): %.1f ms  (~%.1f FPS)"
      % (np.mean(warm), 1000.0 / np.mean(warm)))
print("p95: %.1f ms" % np.percentile(warm, 95))
print("Ultimo desglose:", {k: round(v, 2) for k, v in clf.last_timing.items()})
if total:
    print("Accuracy on DPU: %.2f%% (%d/%d)" % (100.0 * correct / total, correct, total))
