from models.dit import DiT
from models.tiny_unet import AttentionUNet, TinyUNet

BACKBONES = {"unet": TinyUNet, "attention-unet": AttentionUNet, "dit": DiT}
BACKBONE_NAMES = {"unet": "Tiny U-Net", "attention-unet": "Attention U-Net", "dit": "DiT"}


def build_model(config):
    backbone = config.get("backbone", "unet")
    options = dict(config["model"])
    if backbone in ("attention-unet", "dit"):
        options["math_attention"] = config["method"] == "meanflow"
    return BACKBONES[backbone](**options)
