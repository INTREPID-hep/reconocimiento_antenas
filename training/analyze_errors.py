"""
Where the FLOAT model (the original, unquantized) fails: accuracy per
session and a copy of the misclassified images to look at them by eye.
Used to know whether the A/D confusion comes from a few sessions (data problem:
light, background, person, angle) or is widespread (a problem of the model
or of the antennas' own appearance).

Run it in the Vitis AI 2.5 container (or anywhere with
torch + torchvision + opencv), next to quantize_mobilenet.py:

    python analyze_errors.py --ckpt best.pt --val-dir val_big --out-dir errors_float

Result:
  * on screen: accuracy per (class, session), worst to best, and the
    mean confidence of the errors;
  * in <out-dir>/<TRUE>_as_<PRED>/: up to --max-copy images of each
    error type. The name starts with the model confidence in its
    (wrong) prediction: if there are many errors with confidence > 0.9 they are usually
    doubtful labels or nearly identical images between classes.
"""
import argparse
import collections
import os
import shutil

import torch

from quantize_mobilenet import build_model, list_val, load_checkpoint, load_tensor


def session_of(path):
    parts = os.path.splitext(os.path.basename(path))[0].split("__")
    return parts[1] if len(parts) >= 3 else "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val-dir", required=True)
    ap.add_argument("--out-dir", default="errors_float")
    ap.add_argument("--max-copy", type=int, default=40,
                    help="max images copied per error type")
    a = ap.parse_args()

    model, meta = build_model(load_checkpoint(a.ckpt))
    names, size = meta["class_names"], meta["image_size"]
    items = list_val(a.val_dir, names, 0)
    print("Validation images: %d" % len(items))

    per_session = collections.defaultdict(lambda: [0, 0])  # (class, session) -> [ok, total]
    err_conf = collections.defaultdict(list)               # "A_as_D" -> [confidences]
    copied = collections.Counter()

    with torch.no_grad():
        for path, label in items:
            x = load_tensor(path, size)
            if x is None:
                continue
            probs = torch.softmax(model(x), dim=1)[0]
            pred = int(probs.argmax())
            key = (names[label], session_of(path))
            per_session[key][1] += 1
            per_session[key][0] += int(pred == label)
            if pred != label:
                pair = "%s_as_%s" % (names[label], names[pred])
                err_conf[pair].append(float(probs[pred]))
                if copied[pair] < a.max_copy:
                    d = os.path.join(a.out_dir, pair)
                    os.makedirs(d, exist_ok=True)
                    shutil.copy(path, os.path.join(
                        d, "%.2f_%s" % (probs[pred], os.path.basename(path))))
                    copied[pair] += 1

    print("\nAccuracy per class and session (worst to best):")
    print("  %-6s %-28s %6s %9s" % ("class", "session", "imgs", "accuracy"))
    for (cls, ses), (ok, tot) in sorted(per_session.items(),
                                        key=lambda kv: (kv[0][0], kv[1][0] / max(1, kv[1][1]))):
        print("  %-6s %-28s %6d %8.1f%%" % (cls, ses[:28], tot, 100.0 * ok / max(1, tot)))

    print("\nErrors by type (n, mean model confidence in its error):")
    for pair, confs in sorted(err_conf.items(), key=lambda kv: -len(kv[1])):
        print("  %-10s %4d   mean conf %.2f   (with conf > 0.9: %d)"
              % (pair, len(confs), sum(confs) / len(confs), sum(c > 0.9 for c in confs)))
    print("\nExample images in: %s/" % a.out_dir)


if __name__ == "__main__":
    main()
