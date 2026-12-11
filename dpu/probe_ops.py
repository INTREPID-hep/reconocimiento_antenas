"""
TEST models to locate which MobileNetV3 operator hangs the KV260
DPU. Random weights, no dataset or checkpoint: each probe is
quantized and compiled in seconds. It is run ON THE PC, inside the
Vitis AI 2.5 container (conda activate vitis-ai-pytorch), with the same flow as
quantize_mobilenet.py (two processes: calib and test).

    python probe_ops.py --list
    python probe_ops.py --probe cut5 --mode calib --output-dir probe_result/cut5
    python probe_ops.py --probe cut5 --mode test  --output-dir probe_result/cut5

Normally everything is launched with probe_all.sh.

Probes:
  cutK     the first K layers of torchvision mobilenet_v3_large (features[:K])
           + global pooling + Linear. Bisection of the real network: the first
           cutK that hangs on the Kria contains the culprit operator.
  full     the real network with the MLP head (BatchNorm1d), random weights.
  se28/14/7  Squeeze-Excite block (hard-sigmoid + mul) at 28x28 / 14x14 / 7x7.
  hswish14 conv + Hardswish at 14x14.
  dw5s2    depthwise 5x5 stride 2.
  mlp      head Linear -> BatchNorm1d -> ReLU -> Linear over a simple trunk.
"""
import argparse
import glob
import json
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

CLASS_NAMES = ["A", "B", "C", "D", "E"]
IMAGE_SIZE = 224
CUTS = [2, 4, 5, 8, 12, 14, 17]


# ---------------------------------------------------------------------------
# Vitis AI 2.5 patch for nn.Hardswish (copy of quantize_mobilenet.py)
# ---------------------------------------------------------------------------
def patch_vai25_hardswish():
    import pytorch_nndct.nn.modules.hardswish as hs

    if not hasattr(hs, "FixNeuronWithBackward"):
        hs.FixNeuronWithBackward = lambda *args, **kwargs: None
    _orig = hs.fake_quantize_per_tensor

    def _fake_quantize_per_tensor(input, scale_inv, zero_point, quant_min,
                                  quant_max, method=2, inplace=False):
        return _orig(input, scale_inv, zero_point, quant_min, quant_max,
                     method, inplace)

    hs.fake_quantize_per_tensor = _fake_quantize_per_tensor


# ---------------------------------------------------------------------------
# Construccion de probes
# ---------------------------------------------------------------------------
def conv_bn_act(cin, cout, k, s, act=nn.ReLU, groups=1):
    layers = [nn.Conv2d(cin, cout, k, s, k // 2, groups=groups, bias=False),
              nn.BatchNorm2d(cout)]
    if act is not None:
        layers.append(act())
    return nn.Sequential(*layers)


class _SE(nn.Module):
    """Own Squeeze-Excite. With the default values it is equivalent to the torchvision
    one; the variants change HOW it is computed, not the result:
      pool="mean"    -> x.mean((2,3)) instead of AdaptiveAvgPool2d(1)
      hsig="relu6"   -> relu6(x+3)/6 instead of nn.Hardsigmoid"""

    def __init__(self, c, pool="gap", hsig="native"):
        super().__init__()
        sq = max(8, (c // 4 + 4) // 8 * 8)
        self.pool = nn.AdaptiveAvgPool2d(1) if pool == "gap" else None
        self.fc1 = nn.Conv2d(c, sq, 1)
        self.relu = nn.ReLU()
        self.fc2 = nn.Conv2d(sq, c, 1)
        self.hsig = nn.Hardsigmoid() if hsig == "native" else None
        # nn.ReLU6 as a MODULE: the Vitis AI 2.5 tracer does not support F.relu6
        # ("relu6() missing 1 required positional argument: 'inplace'")
        self.r6 = nn.ReLU6() if hsig == "relu6" else None

    def forward(self, x):
        s = self.pool(x) if self.pool is not None else x.mean(dim=(2, 3), keepdim=True)
        s = self.fc2(self.relu(self.fc1(s)))
        s = self.hsig(s) if self.hsig is not None else self.r6(s + 3.0) * (1.0 / 6.0)
        return x * s


def make_se(c):
    # The SAME module the real network uses: torchvision.ops.misc.SqueezeExcitation.
    # (torchvision.models.mobilenetv3.SqueezeExcitation is an obsolete class that
    # breaks the quantizer tracing: "no attribute 'activation'".)
    sq = max(8, (c // 4 + 4) // 8 * 8)
    try:
        from torchvision.ops.misc import SqueezeExcitation
        return SqueezeExcitation(c, sq, scale_activation=nn.Hardsigmoid)
    except Exception as e:
        print("[WARNING] using own SE (the torchvision one could not be created: %s)" % e)
        return _SE(c)


def gap_head(c):
    return nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(c, len(CLASS_NAMES)))


def trunk28():
    """3x224x224 -> 40 channels at 28x28 (only normal convolutions + ReLU)."""
    return nn.Sequential(conv_bn_act(3, 16, 3, 2),
                         conv_bn_act(16, 24, 3, 2),
                         conv_bn_act(24, 40, 3, 2))


class Probe(nn.Module):
    def __init__(self, body, head):
        super().__init__()
        self.body = body
        self.head = head

    def forward(self, x):
        return self.head(self.body(x))


class _Block(nn.Module):
    """MobileNetV3-style inverted block: expand 1x1 -> depthwise kxk -> [SE] -> project 1x1."""

    def __init__(self, cin, exp, cout, k, stride, se, act, residual,
                 se_kind="tv", swap=False):
        super().__init__()
        layers = []
        if exp != cin:
            layers.append(conv_bn_act(cin, exp, 1, 1, act=act))
        layers.append(conv_bn_act(exp, exp, k, stride, act=act, groups=exp))
        if se:
            if se_kind == "tv":
                layers.append(make_se(exp))
            else:
                layers.append(_SE(exp,
                                  pool="mean" if se_kind == "mean" else "gap",
                                  hsig="relu6" if se_kind == "relu6" else "native"))
        layers.append(conv_bn_act(exp, cout, 1, 1, act=None))
        self.block = nn.Sequential(*layers)
        self.residual = residual
        self.swap = swap  # r + x instead of x + r (same result, different graph)

    def forward(self, x):
        r = self.block(x)
        if not self.residual:
            return r
        return r + x if self.swap else x + r


def _tv_mobilenet_large():
    try:
        return tv_models.mobilenet_v3_large(weights=None)
    except TypeError:
        return tv_models.mobilenet_v3_large(pretrained=False)


def build_probe(name):
    torch.manual_seed(0)
    if name in ("cut6nose", "cut6nores", "cut6dw3"):
        # cut6 (which hangs) with ONE piece of block 5 of the real network changed
        feats = _tv_mobilenet_large().features[:6]
        blk = feats[5]
        if name == "cut6nose":        # without the Squeeze-Excite block
            blk.block[2] = nn.Identity()
        elif name == "cut6nores":     # without the residual sum
            blk.use_res_connect = False
        else:                         # depthwise 3x3 instead of 5x5
            blk.block[1][0] = nn.Conv2d(120, 120, 3, 1, 1, groups=120, bias=False)
        return Probe(feats, gap_head(40))
    if name.startswith("cut") and name[3:].isdigit():
        k = int(name[3:])
        feats = _tv_mobilenet_large().features[:k]
        with torch.no_grad():
            c = feats.eval()(torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)).shape[1]
        return Probe(feats, gap_head(c))
    if name == "full":
        m = _tv_mobilenet_large()
        in_f = m.classifier[-1].in_features
        m.classifier[-1] = nn.Sequential(
            nn.Linear(in_f, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Dropout(0.0), nn.Linear(256, len(CLASS_NAMES)))
        return m
    if name == "se28":
        return Probe(nn.Sequential(trunk28(), make_se(40)), gap_head(40))
    if name == "se14":
        return Probe(nn.Sequential(trunk28(), conv_bn_act(40, 80, 3, 2),
                                   make_se(80)), gap_head(80))
    if name == "se7":
        return Probe(nn.Sequential(trunk28(), conv_bn_act(40, 80, 3, 2),
                                   conv_bn_act(80, 160, 3, 2), make_se(160)),
                     gap_head(160))
    if name == "hswish14":
        return Probe(nn.Sequential(trunk28(),
                                   conv_bn_act(40, 80, 3, 2, act=nn.Hardswish)),
                     gap_head(80))
    if name == "dw5s2":
        return Probe(nn.Sequential(trunk28(),
                                   conv_bn_act(40, 40, 5, 2, groups=40),
                                   conv_bn_act(40, 80, 1, 1)),
                     gap_head(80))
    if name == "mlp":
        head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                             nn.Linear(160, 256), nn.BatchNorm1d(256), nn.ReLU(),
                             nn.Linear(256, len(CLASS_NAMES)))
        return Probe(nn.Sequential(trunk28(), conv_bn_act(40, 80, 3, 2),
                                   conv_bn_act(80, 160, 3, 2)), head)
    # Standalone blocks of the real network (input 40 channels at 28x28)
    if name == "blk5":      # bloque 5: dw5x5 s1 + SE + suma residual
        return Probe(nn.Sequential(trunk28(), _Block(40, 120, 40, 5, 1, True, nn.ReLU, True)),
                     gap_head(40))
    if name == "blk5nores":  # same, without the residual sum
        return Probe(nn.Sequential(trunk28(), _Block(40, 120, 40, 5, 1, True, nn.ReLU, False)),
                     gap_head(40))
    if name == "blk7":      # block 7: expand + dw3x3 s2 with Hardswish, without SE
        return Probe(nn.Sequential(trunk28(), _Block(40, 240, 80, 3, 2, False, nn.Hardswish, False)),
                     gap_head(80))
    # Blocks 4 and 5 in a row (reproduces the hang of cut6 with 4 layers) and variants
    blk45 = {
        "blk45":       dict(),                      # HANGS
        "blk45b4nose": dict(se4=False),             # block 4 without SE
        "blk45b5nores": dict(res5=False),           # block 5 without residual sum
        "blk45b5nose": dict(se5=False),             # block 5 without SE
        "blk45swap":   dict(swap=True),             # residual r + x instead of x + r
        "blk45mean":   dict(kind="mean"),           # SE with x.mean instead of AvgPool
        "blk45relu6":  dict(kind="relu6"),          # SE with relu6(x+3)/6 instead of Hardsigmoid
    }
    if name in blk45:
        o = dict(se4=True, se5=True, res5=True, kind="tv", swap=False)
        o.update(blk45[name])
        return Probe(nn.Sequential(
            conv_bn_act(3, 16, 3, 2), conv_bn_act(16, 24, 3, 2),
            _Block(24, 72, 40, 5, 2, o["se4"], nn.ReLU, False, se_kind=o["kind"]),
            _Block(40, 120, 40, 5, 1, o["se5"], nn.ReLU, o["res5"],
                   se_kind=o["kind"], swap=o["swap"])), gap_head(40))
    raise ValueError("probe desconocido: %s" % name)


def all_probes():
    return (["cut%d" % k for k in CUTS]
            + ["full", "se28", "se14", "se7", "hswish14", "dw5s2", "mlp",
               "blk5", "blk5nores", "blk7",
               "cut6nose", "cut6nores", "cut6dw3", "blk45", "blk45b4nose",
               "blk45b5nores", "blk45b5nose", "blk45swap", "blk45mean", "blk45relu6"])


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--probe")
    ap.add_argument("--mode", choices=["calib", "test"])
    ap.add_argument("--output-dir")
    ap.add_argument("--num-calib", type=int, default=16)
    a = ap.parse_args()

    if a.list:
        print("\n".join(all_probes()))
        return
    if not (a.probe and a.mode and a.output_dir):
        sys.exit("Missing --probe, --mode and --output-dir (or use --list)")

    try:
        from pytorch_nndct.apis import torch_quantizer
    except ImportError:
        sys.exit("pytorch_nndct not found. Run this inside the "
                 "Vitis AI 2.5 container with: conda activate vitis-ai-pytorch")
    patch_vai25_hardswish()

    model = build_probe(a.probe).eval()
    os.makedirs(a.output_dir, exist_ok=True)
    with open(os.path.join(a.output_dir, "meta.json"), "w") as f:
        json.dump({"model_name": "probe_" + a.probe, "class_names": CLASS_NAMES,
                   "image_size": IMAGE_SIZE, "head": "probe"}, f, indent=2)

    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    quantizer = torch_quantizer(a.mode, model, (dummy,), output_dir=a.output_dir,
                                device=torch.device("cpu"))
    qmodel = quantizer.quant_model

    if a.mode == "calib":
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for _ in range(a.num_calib):
                qmodel(torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, generator=g))
        quantizer.export_quant_config()
        print("calib OK:", a.probe)
        return

    with torch.no_grad():
        qmodel(dummy)
    quantizer.export_xmodel(output_dir=a.output_dir, deploy_check=False)
    outs = glob.glob(os.path.join(a.output_dir, "*_int.xmodel"))
    print("xmodel exported:", outs if outs else "(NOT generated)")


if __name__ == "__main__":
    main()