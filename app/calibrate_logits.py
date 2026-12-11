"""
Calibrates the scores (logits) of the DPU model with YOUR labeled crops
(crops_live/, recorded with the /capture page), without retraining or
recompiling. It learns a scale and a bias per class:  logits' = scale*logits + bias
which compensates, for example, for A always coming out below D or E with your
camera. It evaluates this with cross-validation by session (a /capture block is
one session) so as not to fool itself, and only if it improves it writes calibration.json next
to the .xmodel, which DPUObjectClassifier loads by itself.

On the Kria, with the DPU app loaded (web app stopped):

    sudo ~/hand_demo_venv/bin/python calibrate_logits.py \
        compiled/b4096_cnx_ft/b4096_cnx_ft.xmodel crops_live/            # evaluate only
    sudo ~/hand_demo_venv/bin/python calibrate_logits.py \
        compiled/b4096_cnx_ft/b4096_cnx_ft.xmodel crops_live/ --write    # and save

The logits are saved in logits_live.npz; with --from-cache it is fitted again
without using the DPU (also on the PC: only numpy is needed).
To remove the calibration: delete calibration.json or start with CALIBRATION=0.
"""
import collections
import glob
import json
import os
import sys

import numpy as np

CLASSES = ["A", "B", "C", "D", "E"]


# ---------------------------------------------------------------- ajuste ----

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit(X, y, l2=1e-2, iters=3000, lr=0.05):
    """Per-class scale and bias minimizing the cross-entropy with per-class
    weights (balances the classes) and regularization towards (1, 0)."""
    n, c = X.shape
    counts = np.bincount(y, minlength=c).astype(float)
    w = (n / (c * np.maximum(counts, 1)))[y]
    w = w / w.sum()
    s, b = np.ones(c), np.zeros(c)
    onehot = np.eye(c)[y]
    ms, mb, vs, vb = np.zeros(c), np.zeros(c), np.zeros(c), np.zeros(c)
    for t in range(1, iters + 1):  # Adam
        p = softmax(X * s + b)
        g = (p - onehot) * w[:, None]
        gs = (g * X).sum(axis=0) + 2 * l2 * (s - 1)
        gb = g.sum(axis=0) + 2 * l2 * b
        for m, v, gr, par in ((ms, vs, gs, s), (mb, vb, gb, b)):
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            par -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return s, b


def recalls(pred, y):
    return [float((pred[y == k] == k).mean()) if (y == k).any() else float("nan")
            for k in range(len(CLASSES))]


def cross_val(X, y, sess):
    """Out-of-sample calibrated predictions: leaves one session out each time
    (or 5 random groups if there are few sessions)."""
    uniq = sorted(set(sess))
    if len(uniq) >= 6:
        groups = [[s] for s in uniq]
    else:
        rng = np.random.RandomState(0)
        order = rng.permutation(len(y))
        groups = [order[i::5] for i in range(5)]
    pred = np.zeros(len(y), dtype=int)
    for g in groups:
        test = np.isin(sess, g) if len(uniq) >= 6 else np.isin(np.arange(len(y)), g)
        s_, b_ = fit(X[~test], y[~test])
        pred[test] = (X[test] * s_ + b_).argmax(axis=1)
    return pred, ("session" if len(uniq) >= 6 else "5 random groups")


def report(X, y, sess, write_path=None):
    base = X.argmax(axis=1)
    cv, how = cross_val(X, y, sess)
    s, b = fit(X, y)
    r0, r1 = recalls(base, y), recalls(cv, y)
    print("\nImagenes: %d  (%s)" % (len(y), dict(collections.Counter(CLASSES[k] for k in y))))
    print("Sessions: %d | cross-validation by: %s" % (len(set(sess)), how))
    print("\nRecall per class           " + "".join("%8s" % c for c in CLASSES) + "   mean    total")
    for name, pred, r in (("uncalibrated", base, r0), ("calibrated (out of sample)", cv, r1)):
        print("  %-27s" % name + "".join("%7.1f%%" % (100 * v) for v in r)
              + "  %5.1f%%  %5.1f%%" % (100 * np.nanmean(r), 100 * (pred == y).mean()))
    print("\nScale per class:", np.round(s, 2).tolist())
    print("Bias per class:  ", np.round(b, 2).tolist())
    gain = np.nanmean(r1) - np.nanmean(r0)
    print("\nImprovement in mean out-of-sample recall: %+.1f points" % (100 * gain))
    if write_path:
        if gain <= 0.005:
            print("No clear improvement: calibration.json is NOT written.")
        else:
            with open(write_path, "w") as f:
                json.dump({"classes": CLASSES, "scale": s.tolist(), "bias": b.tolist(),
                           "n_images": int(len(y)), "cv_gain_recall": round(float(gain), 4)}, f, indent=1)
            print("Escrito %s" % write_path)


# ------------------------------------------------------------ logits (DPU) ----

def session_of(path):
    parts = os.path.splitext(os.path.basename(path))[0].split("__")
    return parts[1] if len(parts) >= 3 else "?"


def collect_logits(xmodel, root):
    os.environ["CALIBRATION"] = "0"  # logits WITHOUT calibration
    import cv2
    from services.classifier import preprocess
    from services.dpu_classifier import DPUObjectClassifier

    clf = DPUObjectClassifier()
    clf.load_model(xmodel)
    assert clf.class_names == CLASSES, clf.class_names
    X, y, sess = [], [], []
    for k, cls in enumerate(CLASSES):
        for p in sorted(glob.glob(os.path.join(root, cls, "*.jp*g")) + glob.glob(os.path.join(root, cls, "*.png"))):
            img = cv2.imread(p)
            if img is None:
                continue
            X.append(clf._forward(preprocess(img, clf.image_size))[0])
            y.append(k)
            sess.append(session_of(p))
    return np.array(X, dtype=np.float64), np.array(y), np.array(sess)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    write = "--write" in sys.argv
    cache = "logits_live.npz"
    if "--from-cache" in sys.argv:
        d = np.load(cache, allow_pickle=True)
        X, y, sess = d["X"], d["y"], d["sess"]
        out = args[0] if args else None
    else:
        if len(args) < 2:
            raise SystemExit(__doc__)
        X, y, sess = collect_logits(args[0], args[1])
        np.savez(cache, X=X, y=y, sess=sess)
        out = args[0]
    if len(y) == 0:
        raise SystemExit("No images")
    path = os.path.join(os.path.dirname(os.path.abspath(out)), "calibration.json") if (write and out) else None
    report(X, y, sess, path)


if __name__ == "__main__":
    main()
