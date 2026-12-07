"""Per-sample instance targets from an instance ID map."""

from torch import Tensor


def build_instance_targets(
    instance: Tensor,
    inst_class: Tensor,
) -> list[dict[str, Tensor]]:
    """(B,1,H,W) id map + (B,L) class table -> per-sample masks, labels, ignore."""
    targets = []
    for inst, table in zip(instance[:, 0], inst_class, strict=True):
        ids = inst.unique()
        ids = ids[ids > 0].long()
        if ids.numel() and ids.max() >= table.numel():
            msg = f"instance id {ids.max().item()} exceeds class table {table.numel()}"
            raise ValueError(msg)
        labels = table[ids]
        if (labels < 0).any():
            msg = f"instance ids without class: {ids[labels < 0].tolist()}"
            raise ValueError(msg)
        targets.append(
            {
                "masks": inst[None] == ids[:, None, None],
                "labels": labels,
                "ignore": inst == -1,
            },
        )
    return targets
