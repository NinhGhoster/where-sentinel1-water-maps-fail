"""One place that builds every model of the comparison, so training and each
evaluation script construct exactly the same network.

    build_model(cfg, "foundation_fullft", in_channels=2, n_classes=1)

for_loading=True builds the architecture only (no pretrained download); the
weights then come from a checkpoint saved by train.py.
"""
from models import build_unet


def build_model(cfg, name, in_channels, n_classes=1, roles=None, for_loading=False):
    mc = cfg["models"][name]
    if mc.get("arch") == "foundation":
        from foundation import build_seg_model, add_lora     # needs smp + torchgeo
        model = build_seg_model(encoder=mc.get("encoder", "resnet50"),
                                pretrained=mc.get("pretrained", True) and not for_loading,
                                in_channels=in_channels, classes=n_classes,
                                weights=mc.get("weights", "moco"), roles=roles)
        if mc.get("lora"):
            model = add_lora(model)
        return model
    return build_unet(mc, in_channels=in_channels, n_classes=n_classes)


def count_all(model):
    return sum(p.numel() for p in model.parameters())
