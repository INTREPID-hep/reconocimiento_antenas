"""
Accuracy of the REAL chain on the Kria: image (cv2) -> app preprocessing -> DPU -> head -> class.
Passes the test set (one folder per class, like ImageFolder) through the same classifier the app uses
and gives the accuracy, the confusion matrix and the per-image times. Saves the predictions in a CSV.

Runs on the KRIA, with the app STOPPED and the antena-dpu-head firmware loaded:

  cd ~/antenas && source ~/hand_demo_venv/bin/activate
  sudo -E $(which python) eval_e2e.py --data ~/antenas_test/test --backend fpga --out ~/preds_fpga.csv
  sudo -E $(which python) eval_e2e.py --data ~/antenas_test/test --backend split --out ~/preds_split.csv

Opciones:
  --ref <emb_test_cnx.npz>   (optional) PyTorch logits of the test set (those from dump_embeddings_cnx.py): checks
                             that the image order matches and gives the % of predictions equal to PyTorch.
  --limit N                  uses only ~N spread-out images (quick test; disables --ref)
  --model <xmodel>           defaults to compiled/b4096_cnx_ft/b4096_cnx_ft.xmodel
  FAST_PREPROCESS=0 ...      to repeat with the original preprocessing (the predictions must come out IDENTICAL)
"""
import argparse
import csv
import os
import sys
import time

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="folder with one subfolder per class (A, B, C, D, E)")
ap.add_argument("--backend", choices=["split", "fpga"], default="fpga")
ap.add_argument("--model", default="compiled/b4096_cnx_ft/b4096_cnx_ft.xmodel")
ap.add_argument("--out", default="preds.csv")
ap.add_argument("--ref", default=None)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
sys.path.insert(0, os.getcwd())

if a.backend == "fpga":
    from services.split_dpu_fpga_classifier import SplitDPUFPGAObjectClassifier as Clf
else:
    from services.split_dpu_classifier import SplitDPUObjectClassifier as Clf

EXT = (".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".pgm", ".tif", ".tiff", ".webp")

# same order as torchvision.ImageFolder: sorted classes, and inside each one os.walk with sorted names
classes = sorted(d for d in os.listdir(a.data) if os.path.isdir(os.path.join(a.data, d)))
items = []
for ci, c in enumerate(classes):
    for root, _, fnames in sorted(os.walk(os.path.join(a.data, c), followlinks=True)):
        for f in sorted(fnames):
            if f.lower().endswith(EXT):
                items.append((os.path.join(root, f), ci))
if not items:
    sys.exit("No images found in %s" % a.data)

use_ref = a.ref is not None
if a.limit and a.limit < len(items):
    step = max(1, len(items) // a.limit)
    items = items[::step]
    use_ref = False
    print("--limit: using %d spread-out images (not compared with --ref)" % len(items))

clf = Clf()
clf.load_model(a.model)
if classes != list(clf.class_names):
    sys.exit("The folders %s do not match the model classes %s" % (classes, list(clf.class_names)))
n_cls = len(classes)
print("\n%d images in %d classes %s | backend=%s\n" % (len(items), n_cls, classes, a.backend))

conf = np.zeros((n_cls, n_cls), dtype=np.int64)    # rows: true class; columns: prediction
ys, preds, confs, times, paths = [], [], [], [], []
bad = 0
for k, (p, y) in enumerate(items):
    img = cv2.imread(p, cv2.IMREAD_COLOR)           # BGR uint8, same as the camera frames
    if img is None:
        bad += 1
        print("WARNING: cannot read %s" % p)
        continue
    t = time.perf_counter()
    r = clf.classify_batch([img])[0]
    dt = (time.perf_counter() - t) * 1000.0
    pred = classes.index(r["label"]) if r["label"] in classes else -1
    if pred >= 0:
        conf[y, pred] += 1
    ys.append(y); preds.append(pred); confs.append(r["confidence"]); times.append(dt); paths.append(p)
    if (k + 1) % 200 == 0:
        print("  %d / %d  (partial accuracy %.2f%%)" % (k + 1, len(items), 100.0 * np.mean(np.array(ys) == np.array(preds))), flush=True)

ys, preds = np.array(ys), np.array(preds)
acc = float(np.mean(ys == preds))
print("\nACCURACY (real chain on the Kria): %.2f%%  (%d of %d)" % (100 * acc, int((ys == preds).sum()), len(ys)))
print("\nConfusion matrix (rows = true class, columns = predicted)")
print("      " + " ".join("%6s" % c for c in classes) + "   recall")
for i, c in enumerate(classes):
    tot = conf[i].sum()
    print("  %-3s " % c + " ".join("%6d" % v for v in conf[i]) + "   %5.1f%%" % (100.0 * conf[i, i] / tot if tot else float("nan")))
t = np.array(times[3:] if len(times) > 3 else times)   # without the first calls (table, caches)
print("\nclassify_batch() per image: median %.2f ms | p90 %.2f ms | mean %.2f ms" % (
    np.median(t), np.percentile(t, 90), t.mean()))

if use_ref:
    ref = np.load(a.ref)
    y_ref, lg = ref["y"], ref["logits"]
    if len(y_ref) == len(ys) and bad == 0 and np.array_equal(y_ref, ys):
        pt = lg.argmax(1)
        print("\nCOMPARISON with PyTorch (%s): the image order matches" % a.ref)
        print("  PyTorch accuracy (quantized vector + head): %.2f%%" % (100 * float((pt == ys).mean())))
        print("  identical predictions Kria vs PyTorch:        %.2f%%  (%d different)" % (
            100 * float((pt == preds).mean()), int((pt != preds).sum())))
    else:
        print("\nWARNING: --ref cannot be aligned (n=%d vs %d, or different labels); not comparing." % (len(y_ref), len(ys)))

with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["path", "true", "pred", "confidence", "ms"])
    for p, y, pr, cf, ms in zip(paths, ys, preds, confs, times):
        w.writerow([p, classes[y], classes[pr] if pr >= 0 else "?", "%.4f" % cf, "%.2f" % ms])
print("\nPredictions saved to %s" % a.out)
