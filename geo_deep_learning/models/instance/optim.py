"""Layer-wise learning rates for EoMT. Rates are assigned, not inferred."""

from torch import nn


def build_param_groups(
    module: nn.Module,
    lr: float,
    llrd: float = 0.8,
) -> list[dict[str, object]]:
    """Backbone groups first, then new modules. `pos_embed` is left out."""
    encoder = module.encoder
    depth = len(encoder.blocks)
    pre_lr = lr * llrd ** (depth - 1)
    pre = [
        param
        for name, param in encoder.named_parameters()
        if name != "pos_embed"
        and not name.startswith(("blocks.", "norm."))
    ]
    groups: list[dict[str, object]] = [
        {"params": pre, "lr": pre_lr, "name": "pre"},
    ]
    for index, block in enumerate(encoder.blocks):
        groups.append(
            {
                "params": list(block.parameters()),
                "lr": lr * llrd ** (depth - 1 - index),
                "name": f"block.{index}",
            },
        )
    groups.append(
        {"params": list(encoder.norm.parameters()), "lr": lr, "name": "norm"},
    )
    groups.extend(
        {
            "params": list(getattr(module, name).parameters()),
            "lr": lr,
            "name": name,
        }
        for name in ("q", "class_head", "mask_head", "upscale")
    )
    return [group for group in groups if group["params"]]
