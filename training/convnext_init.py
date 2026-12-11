"""
Warm start of the ConvNeXt student (BN + ReLU) from the torchvision ConvNeXt teacher (LayerNorm + GELU).

Without this, 50 M parameters would have to be trained from scratch with few images. With this:
  * the convolutions (stem, depthwise 7x7, 1x1 of each block, downsampling) are COPIED as they are;
  * the normalizations are rebuilt with REAL STATISTICS of your images, layer by layer and in
    order (each layer is calibrated already seeing the previously initialized ones):
        LayerNorm of the block      -> BatchNorm with the (gamma, beta) weights of the LayerNorm
        LayerScale of the block     -> final BatchNorm of the branch equivalent to  gamma * x  (exact)
        LayerNorm of the downsampling -> folded into the following convolution (exact per channel)
  * what is NOT exact: LayerNorm normalizes per pixel across channels and BatchNorm per channel across
    pixels; and GELU -> ReLU. It is a good starting point, not the same network. Distillation closes the gap.
"""
import math

import torch
import torch.nn as nn


class _Stop(Exception):
    pass


@torch.no_grad()
def _stats(backbone, module, batches):
    """Mean and variance PER CHANNEL of the input of `module` (N,C,H,W), with the student already initialized up to that point."""
    box = {}

    def pre(m, inp):
        box["x"] = inp[0]
        raise _Stop()

    h = module.register_forward_pre_hook(pre)
    s = ss = None
    n = 0
    try:
        for x in batches:
            try:
                backbone.features(x)
            except _Stop:
                pass
            t = box["x"].double()
            if s is None:
                s = torch.zeros(t.shape[1], dtype=torch.float64, device=t.device)
                ss = torch.zeros_like(s)
            s += t.sum((0, 2, 3))
            ss += (t * t).sum((0, 2, 3))
            n += t.numel() // t.shape[1]
    finally:
        h.remove()
    mean = s / n
    var = (ss / n - mean * mean).clamp_min(0)
    return mean.float(), var.float()


def _set_bn(bn, mean, var, weight, bias):
    bn.running_mean.copy_(mean)
    bn.running_var.copy_(var)
    bn.weight.copy_(weight)
    bn.bias.copy_(bias)


def _teacher_layout(features):
    """(stem, [("block", CNBlock) | ("down", Sequential(LN, Conv2d)), ...]) in order."""
    items = []
    for m in list(features)[1:]:
        if hasattr(m[0], "layer_scale"):
            items.extend(("block", b) for b in m)
        else:
            items.append(("down", m))
    return features[0], items


def _student_layout(backbone):
    items = []
    for m in backbone.stages:
        items.append(("down", m) if isinstance(m, nn.Sequential) else ("block", m))
    return items


@torch.no_grad()
def init_from_teacher(backbone, teacher_features, batches, log=print):
    """backbone: ConvNeXtBackbone of the student. teacher_features: `.features` of the torchvision ConvNeXt.
    batches: list of (N,3,H,W) tensors already normalized and on the same device."""
    backbone.eval()
    t_stem, t_items = _teacher_layout(teacher_features)
    s_items = _student_layout(backbone)
    assert len(t_items) == len(s_items), "teacher and student have a different number of layers (%d / %d)" % (
        len(t_items), len(s_items))

    sc, sbn = backbone.stem
    sc.weight.copy_(t_stem[0].weight)
    sc.bias.copy_(t_stem[0].bias)
    m, v = _stats(backbone, sbn, batches)
    _set_bn(sbn, m, v, t_stem[1].weight, t_stem[1].bias)

    for i, ((ks, ms), (kt, mt)) in enumerate(zip(s_items, t_items)):
        assert ks == kt, "layer %d: student %s, teacher %s" % (i, ks, kt)
        if ks == "block":
            ms.dw.weight.copy_(mt.block[0].weight)
            ms.dw.bias.copy_(mt.block[0].bias)
            ms.pw1.weight.copy_(mt.block[3].weight.view(ms.pw1.weight.shape))
            ms.pw1.bias.copy_(mt.block[3].bias)
            ms.pw2.weight.copy_(mt.block[5].weight.view(ms.pw2.weight.shape))
            ms.pw2.bias.copy_(mt.block[5].bias)
            m, v = _stats(backbone, ms.bn1, batches)
            ln = mt.block[2]
            _set_bn(ms.bn1, m, v, ln.weight, ln.bias)
            m, v = _stats(backbone, ms.bn2, batches)
            g = mt.layer_scale.reshape(-1)
            _set_bn(ms.bn2, m, v, g * torch.sqrt(v + ms.bn2.eps), g * m)     # BN(y) = g * y
        else:
            ln, conv = mt[0], mt[1]
            sconv, sbn = ms
            m, v = _stats(backbone, sconv, batches)                          # input of the downsampling
            sigma = torch.sqrt(v + ln.eps)
            scale = ln.weight / sigma                                        # LN ~ w*(x-mu)/sigma + b
            shift = ln.bias - ln.weight * m / sigma
            W = conv.weight
            sconv.weight.copy_(W * scale.view(1, -1, 1, 1))
            sconv.bias.copy_(conv.bias + (W * shift.view(1, -1, 1, 1)).sum((1, 2, 3)))
            m2, v2 = _stats(backbone, sbn, batches)
            _set_bn(sbn, m2, v2, torch.sqrt(v2 + sbn.eps), m2)               # BN identidad
        if (i + 1) % 12 == 0 or i + 1 == len(s_items):
            log("  init: %d/%d layers" % (i + 1, len(s_items)))


@torch.no_grad()
def init_embed(dpu, batches):
    """64-wide layer (or whatever): random weights scaled so that the output falls in [0, 6] (without a saturated ReLU6)."""
    dpu.eval()
    f = torch.cat([dpu.backbone(x) for x in batches])
    rms = float(torch.sqrt((f * f).mean()))
    nn.init.normal_(dpu.embed.weight, 0.0, 1.0 / (math.sqrt(dpu.embed.in_features) * max(rms, 1e-6)))
    dpu.embed.bias.fill_(1.0)


@torch.no_grad()
def feature_similarity(teacher_features, backbone, x):
    """Mean cosine per sample between the final maps of the teacher and the student (1.0 = identical)."""
    teacher_features.eval()
    backbone.eval()
    a = teacher_features(x).flatten(1)
    b = backbone.features(x).flatten(1)
    return float(nn.functional.cosine_similarity(a, b, dim=1).mean())
