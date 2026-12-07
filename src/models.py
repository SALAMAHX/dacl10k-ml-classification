"""The four architectures, all with one interface: forward(x) -> 19 logits at the input size; param_groups() -> (encoder, decoder) parameters.
  unet, deeplabv3plus  ResNet-50 ImageNet encoder (segmentation_models_pytorch)
  segformer_b2         MiT-B2 encoder + all-MLP decoder (Hugging Face transformers, nvidia/mit-b2)
  dinov2_l_upernet     DINOv2-L/14 backbone + UPerNet decoder (transformers Dinov2Model + UperNetHead), after Khan & Kromanis (2026)
Pretrained weights are downloaded by the libraries on first use (see README, "Weights and licences")."""
import os, time
import torch, torch.nn as nn, torch.nn.functional as F
from .data import NC

DEFAULT_LR = {"unet": 1e-4, "deeplabv3plus": 1e-4, "segformer_b2": 6e-5, "dinov2_l_upernet": 2e-5}   # encoder rate; decoder = 10 x


class SMPWrap(nn.Module):
    def __init__(self, arch, nc=NC, pretrained=True):
        super().__init__()
        import segmentation_models_pytorch as smp
        self.m = getattr(smp, arch)("resnet50", encoder_weights="imagenet" if pretrained else None, classes=nc, activation=None)

    def forward(self, x): return self.m(x)

    def param_groups(self):
        return list(self.m.encoder.parameters()), [p for n, p in self.m.named_parameters() if not n.startswith("encoder.")]


class SegFormerWrap(nn.Module):
    """Logits come out at 1/4 resolution and are bilinearly upsampled to the input size."""
    def __init__(self, ckpt="nvidia/mit-b2", nc=NC, pretrained=True):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        if pretrained: self.m = SegformerForSemanticSegmentation.from_pretrained(ckpt, num_labels=nc, ignore_mismatched_sizes=True)
        else: self.m = SegformerForSemanticSegmentation(SegformerConfig.from_pretrained(ckpt, num_labels=nc))

    def forward(self, x):
        return F.interpolate(self.m(pixel_values=x).logits, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def param_groups(self):
        enc = [p for n, p in self.named_parameters() if n.startswith("m.segformer")]
        return enc, [p for n, p in self.named_parameters() if not n.startswith("m.segformer")]


class DinoV2UperNet(nn.Module):
    """DINOv2-L/14 + UPerNet. Features of blocks 6/12/18/24 (after the final LayerNorm, CLS token dropped) -> 4x / 2x / 1x / 0.5x neck
    (transposed convs / identity / max-pool) -> UPerNet (512 channels, pooling scales 1, 2, 3, 6). The 640 input is zero-padded on the
    bottom / right to 644 (a multiple of the 14-px patch) and the logits are cropped back. DINOV2_CKPT may point to a local copy of the weights."""
    def __init__(self, nc=NC, channels=512, pretrained=True):
        super().__init__()
        from transformers import Dinov2Config, Dinov2Model, UperNetConfig
        from transformers.models.upernet.modeling_upernet import UperNetHead
        ckpt = os.environ.get("DINOV2_CKPT", "facebook/dinov2-large")
        self.backbone = Dinov2Model.from_pretrained(ckpt) if pretrained else Dinov2Model(Dinov2Config.from_pretrained(ckpt))
        c = self.backbone.config; D, n = c.hidden_size, c.num_hidden_layers; self.patch = c.patch_size
        self.layers = [n // 4, n // 2, 3 * n // 4, n]
        up = lambda: nn.ConvTranspose2d(D, D, 2, 2)
        self.neck = nn.ModuleList([nn.Sequential(up(), nn.BatchNorm2d(D), nn.GELU(), up()), up(), nn.Identity(), nn.MaxPool2d(2)])
        self.head = UperNetHead(UperNetConfig(hidden_size=channels, pool_scales=[1, 2, 3, 6], num_labels=nc), in_channels=[D] * 4)

    def forward(self, x):
        B, _, H, W = x.shape; P = self.patch
        xp = F.pad(x, (0, (-W) % P, 0, (-H) % P)); h, w = xp.shape[2] // P, xp.shape[3] // P
        hs = self.backbone(pixel_values=xp.contiguous(), output_hidden_states=True).hidden_states
        feats = [m(self.backbone.layernorm(hs[l])[:, 1:].transpose(1, 2).reshape(B, -1, h, w)) for m, l in zip(self.neck, self.layers)]
        return F.interpolate(self.head(feats), size=xp.shape[2:], mode="bilinear", align_corners=False)[..., :H, :W]

    def param_groups(self):
        enc = [p for n, p in self.named_parameters() if n.startswith("backbone.")]
        return enc, [p for n, p in self.named_parameters() if not n.startswith("backbone.")]


def build(name, nc=NC, pretrained=True):
    return {"unet": lambda: SMPWrap("Unet", nc, pretrained), "deeplabv3plus": lambda: SMPWrap("DeepLabV3Plus", nc, pretrained),
            "segformer_b2": lambda: SegFormerWrap("nvidia/mit-b2", nc, pretrained), "dinov2_l_upernet": lambda: DinoV2UperNet(nc, pretrained=pretrained)}[name]()


def load(name, checkpoint, device="cuda"):
    """Build a model and load a training checkpoint ({"model": state_dict, ...}); eval mode, channels-last."""
    net = build(name, pretrained=False)
    net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["model"])
    return net.to(device).eval().to(memory_format=torch.channels_last)


@torch.no_grad()
def cost(model, h=640, w=640, dev="cuda", n=50):
    """Parameters (M), GFLOPs per image (multiply-adds), median latency at batch 1 and throughput at batch 16 (bf16), inference memory."""
    from torch.utils.flop_counter import FlopCounterMode
    model.eval(); out = {"params_M": sum(p.numel() for p in model.parameters()) / 1e6}
    with FlopCounterMode(display=False) as fc: model(torch.randn(1, 3, h, w, device=dev))
    out["gflops_per_img"] = fc.get_total_flops() / 1e9 / 2
    for bs in (1, 16):
        x = torch.randn(bs, 3, h, w, device=dev).contiguous(memory_format=torch.channels_last)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated(); ts = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(10): model(x)
            for _ in range(n if bs == 1 else 30):
                torch.cuda.synchronize(); t0 = time.perf_counter(); model(x); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
        t = sorted(ts)[len(ts) // 2]
        out[f"bs{bs}_latency_ms_median"] = 1000 * t; out[f"bs{bs}_img_per_s"] = bs / t
        out[f"bs{bs}_peak_infer_mem_MB"] = (torch.cuda.max_memory_allocated() - base) / 2**20
    return out
