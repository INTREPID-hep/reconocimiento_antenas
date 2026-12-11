"""
Creates calibration and validation sets from the dataset (A/ B/ C/ D/ E/),
SPLITTING BY SESSION: validation sessions never appear in calibration.
File names must have the format  CLASS__SESSION__fNNNNNN.jpg
(e.g. A__Guille_A_2__f000023.jpg); otherwise each file counts as its own session.

It uses the same seed and the same logic as the previous split, so the
validation sessions ARE THE SAME as in val_imgs/ (just with more
images) and still do not overlap with the calibration ones.

    python3 make_sets.py --src ~/vai_work/dataset \
        --calib-out ~/vai_work/calib_big --val-out ~/vai_work/val_big \
        --n-calib 200 --n-val 120
"""
import argparse
import random
import shutil
from pathlib import Path

EXTS = (".jpg", ".jpeg", ".png", ".bmp")
CLASSES = "ABCDE"


def session(p):
    parts = p.stem.split("__")
    return parts[1] if len(parts) >= 3 else p.stem


def spread(items, n):
    if len(items) <= n:
        return list(items)
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--calib-out", required=True)
    ap.add_argument("--val-out", required=True)
    ap.add_argument("--n-calib", type=int, default=200, help="per class")
    ap.add_argument("--n-val", type=int, default=120, help="per class")
    a = ap.parse_args()

    src = Path(a.src).expanduser()
    calib_out = Path(a.calib_out).expanduser()
    val_out = Path(a.val_out).expanduser()
    assert src.is_dir(), "No existe %s" % src
    for d in (calib_out, val_out):
        assert not d.exists() or not any(d.iterdir()), "%s is not empty" % d

    random.seed(0)
    for cls in CLASSES:
        files = sorted(p for p in (src / cls).rglob("*") if p.suffix.lower() in EXTS)
        by_sess = {}
        for p in files:
            by_sess.setdefault(session(p), []).append(p)
        sess = sorted(by_sess)
        random.shuffle(sess)

        if len(sess) >= 2:
            n_val_s = max(1, round(0.25 * len(sess)))
            val_pool = [p for s in sess[:n_val_s] for p in by_sess[s]]
            cal_pool = [p for s in sess[n_val_s:] for p in by_sess[s]]
        else:
            random.shuffle(files)
            val_pool, cal_pool = files[:len(files) // 4], files[len(files) // 4:]

        val = spread(sorted(val_pool), a.n_val)
        cal = spread(sorted(cal_pool), a.n_calib)
        assert not ({session(p) for p in val} & {session(p) for p in cal}) or len(sess) < 2
        print("%s: %d images, %d sessions (%d for validation) -> calib %d, val %d"
              % (cls, len(files), len(sess), len(sess) and max(1, round(0.25 * len(sess))),
                 len(cal), len(val)))

        for out_root, chunk in ((calib_out, cal), (val_out, val)):
            out = out_root / cls
            out.mkdir(parents=True, exist_ok=True)
            for p in chunk:
                shutil.copy(p, out / p.name)


if __name__ == "__main__":
    main()
