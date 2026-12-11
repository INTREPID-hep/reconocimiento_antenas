"""
Evaluates the classifier on the DPU over a folder with one subfolder per class
(A/, B/, C/, D/, E/), e.g. the crops recorded with /capture (crops_live/).
Outputs the per-class accuracy, the confusion matrix and the per-session accuracy.

    sudo xmutil unloadapp; sudo xmutil loadapp antena-dpu-head
    sudo ~/hand_demo_venv/bin/python eval_crops.py compiled/b4096_cnx_ft/b4096_cnx_ft.xmodel crops_live/

File names are CLASS__SESSION__fNNNNNN.jpg; the session is what lies
between the two "__". It works the same with val_imgs/ or val_big/.
"""
import collections
import glob
import os
import sys
import time

import cv2
import numpy as np

from services.dpu_classifier import DPUObjectClassifier

if len(sys.argv) < 3:
    raise SystemExit(__doc__)
xmodel, root = sys.argv[1], sys.argv[2]

clf = DPUObjectClassifier()
clf.load_model(xmodel)
names = clf.class_names
idx = {n: i for i, n in enumerate(names)}

items = []
for cls in sorted(os.listdir(root)):
    d = os.path.join(root, cls)
    if os.path.isdir(d) and cls in idx:
        for p in sorted(glob.glob(os.path.join(d, "*.jp*g")) + glob.glob(os.path.join(d, "*.png"))):
            items.append((p, cls))
if not items:
    raise SystemExit("No images in %s/<class>/" % root)


def session_of(path):
    parts = os.path.splitext(os.path.basename(path))[0].split("__")
    return parts[1] if len(parts) >= 3 else "?"


conf = np.zeros((len(names), len(names)), dtype=int)   # filas: real, columnas: predicha
per_session = collections.defaultdict(lambda: [0, 0])
confs_ok, confs_bad = [], []
t0 = time.time()
for path, truth in items:
    img = cv2.imread(path)
    if img is None:
        continue
    r = clf.classify_crop(img)
    pred = r["label"]
    conf[idx[truth], idx[pred]] += 1
    key = (truth, session_of(path))
    per_session[key][1] += 1
    per_session[key][0] += int(pred == truth)
    (confs_ok if pred == truth else confs_bad).append(r["confidence"])

total, ok = conf.sum(), np.trace(conf)
print("\nImages: %d   (%.1f ms/image including preprocessing)" % (total, (time.time() - t0) * 1000 / total))
print("Precision total: %.2f%% (%d/%d)" % (100.0 * ok / total, ok, total))
print("\nConfusion matrix (rows = true, columns = predicted):")
print("        " + "".join("%7s" % n for n in names) + "   accuracy")
for i, n in enumerate(names):
    row = conf[i]
    acc = 100.0 * row[i] / row.sum() if row.sum() else float("nan")
    print("  %-5s " % n + "".join("%7d" % v for v in row) + "   %5.1f%%" % acc)
print("\nAccuracy per class and session (worst to best):")
for (cls, ses), (o, t) in sorted(per_session.items(), key=lambda kv: (kv[0][0], kv[1][0] / max(1, kv[1][1]))):
    print("  %-3s %-30s %5d imgs  %6.1f%%" % (cls, ses[:30], t, 100.0 * o / t))
if confs_ok and confs_bad:
    print("\nMean confidence: correct %.2f | wrong %.2f" % (np.mean(confs_ok), np.mean(confs_bad)))
