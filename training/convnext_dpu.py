"""
"DPU-friendly" ConvNeXt (option C).

Changes with respect to the original ConvNeXt, only so that the DPU accepts it entirely:
  * LayerNorm  -> BatchNorm2d (folded into the convolution when quantizing)
  * GELU       -> ReLU
  * Linear over (N,H,W,C) -> 1x1 convolution in NCHW (no permutes)
  * LayerScale -> removed; instead, the final BN of the branch
  * The normalization of the downsampling layers goes AFTER the convolution (2x2 s2 conv + BN),
    so that the BN always sits behind a convolution and can be folded.
  * Output: global pool -> Linear(->emb) -> ReLU6, same as the DPUPart of the ResNet50.

Same interface as DPUPart of distill_embed.py: `.backbone` (-> vector of dims[-1]), `.embed`, `.act`;
forward(x) returns the vector of `emb` values in [0, 6].
Compatible with torch 1.10 / python 3.7 (Vitis AI 2.5 Docker).
"""
import torch
import torch.nn as nn

VARIANTS = {
    "tiny":  ((3, 3, 9, 3),  (96, 192, 384, 768)),
    "small": ((3, 3, 27, 3), (96, 192, 384, 768)),     # ~50 M parameters: the big one
    "base":  ((3, 3, 27, 3), (128, 256, 512, 1024)),
}


class Block(nn.Module):
    """dw7x7 -> BN -> 1x1 (x4) -> act -> 1x1 -> BN -> + input."""

    def __init__(self, dim, mlp=4, k=7, gamma0=0.1, act="relu"):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, k, padding=k // 2, groups=dim)
        self.bn1 = nn.BatchNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, mlp * dim, 1)
        self.act = nn.ReLU() if act == "relu" else nn.GELU()   # "gelu" only for warm-start tests
        self.pw2 = nn.Conv2d(mlp * dim, dim, 1)
        self.bn2 = nn.BatchNorm2d(dim)
        nn.init.constant_(self.bn2.weight, gamma0)    # plays the role of LayerScale

    def forward(self, x):
        y = self.bn1(self.dw(x))
        y = self.bn2(self.pw2(self.act(self.pw1(y))))
        return x + y


class ConvNeXtBackbone(nn.Module):
    """stem -> 4 stages -> global pool -> vector of dims[-1]."""

    def __init__(self, depths, dims, k=7, gamma0=0.1, act="relu"):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, dims[0], 4, stride=4), nn.BatchNorm2d(dims[0]))
        layers = []
        for i, (d, c) in enumerate(zip(depths, dims)):
            if i > 0:
                layers.append(nn.Sequential(nn.Conv2d(dims[i - 1], c, 2, stride=2), nn.BatchNorm2d(c)))
            layers.extend(Block(c, k=k, gamma0=gamma0, act=act) for _ in range(d))
        self.stages = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = dims[-1]
        ends, idx = [], -1                       # position (in `stages`) of the last block of each stage
        for i, d in enumerate(depths):
            idx += (1 if i > 0 else 0) + d
            ends.append(idx)
        self.stage_ends = ends

    def features(self, x):
        return self.stages(self.stem(x))

    def forward(self, x):
        return torch.flatten(self.pool(self.features(x)), 1)


class ConvNeXtDPU(nn.Module):
    def __init__(self, depths=(3, 3, 27, 3), dims=(96, 192, 384, 768), emb=64, k=7, gamma0=0.1, act="relu"):
        super().__init__()
        self.backbone = ConvNeXtBackbone(depths, dims, k=k, gamma0=gamma0, act=act)
        self.embed = nn.Linear(dims[-1], emb)
        self.act = nn.ReLU6()

    def forward(self, x):
        return self.act(self.embed(self.backbone(x)))


def build(variant="small", emb=64, k=7, act="relu"):
    depths, dims = VARIANTS[variant]
    return ConvNeXtDPU(depths, dims, emb=emb, k=k, act=act)


def arch_name(variant):
    return "convnext_dpu_" + variant


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def op_summary(m):
    """Count of module types: used to check that no unsupported layer remains."""
    from collections import Counter
    c = Counter(type(x).__name__ for x in m.modules() if len(list(x.children())) == 0)
    return dict(c)
