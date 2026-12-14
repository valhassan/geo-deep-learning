"""Mask classification loss. Ported from Mask2Former / tue-mps/eomt (Apache-2.0)."""

from collections.abc import Callable

import torch
import torch.distributed as dist
import torch.nn.functional as fn
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn


def point_sample(values: Tensor, coords: Tensor, *, nearest: bool = False) -> Tensor:
    """Sample (N, C, H, W) at (N, P, 2) coords in [0, 1]. Returns (N, C, P)."""
    grid = coords.unsqueeze(2) * 2 - 1
    mode = "nearest" if nearest else "bilinear"
    sampled = fn.grid_sample(
        values,
        grid,
        mode=mode,
        padding_mode="border",
        align_corners=False,
    )
    return sampled.squeeze(3)


def _num_masks(count: int, device: torch.device) -> Tensor:
    total = torch.tensor(float(count), device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(total)
        total = total / dist.get_world_size()
    return total.clamp(min=1)


def _pairwise_bce(pred: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    weight = valid.to(pred.dtype)
    positive = fn.binary_cross_entropy_with_logits(
        pred,
        torch.ones_like(pred),
        reduction="none",
    )
    negative = fn.binary_cross_entropy_with_logits(
        pred,
        torch.zeros_like(pred),
        reduction="none",
    )
    positive = positive * weight
    negative = negative * weight
    target_v = target * weight
    cost = torch.einsum("qp,np->qn", positive, target_v)
    cost = cost + torch.einsum("qp,np->qn", negative, weight - target_v)
    return cost / weight.sum().clamp(min=1)


def _pairwise_dice(pred: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    weight = valid.to(pred.dtype)
    probs = pred.sigmoid() * weight
    target_v = target * weight
    numerator = 2 * torch.einsum("qp,np->qn", probs, target_v)
    denominator = probs.sum(-1)[:, None] + target_v.sum(-1)[None, :]
    return 1 - (numerator + 1) / (denominator + 1)


def _mask_bce(
    logits: Tensor,
    labels: Tensor,
    valid: Tensor,
    num_masks: Tensor,
) -> Tensor:
    loss = fn.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    weight = valid.to(loss.dtype)
    counted = weight.sum(-1)
    per = (loss * weight).sum(-1) / counted.clamp(min=1)
    per = torch.where(counted > 0, per, torch.zeros_like(per))
    return per.sum() / num_masks


def _mask_dice(
    logits: Tensor,
    labels: Tensor,
    valid: Tensor,
    num_masks: Tensor,
) -> Tensor:
    weight = valid.to(logits.dtype)
    probs = logits.sigmoid() * weight
    target = labels * weight
    numerator = 2 * (probs * target).sum(-1)
    denominator = probs.sum(-1) + target.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    counted = weight.sum(-1)
    loss = torch.where(counted > 0, loss, torch.zeros_like(loss))
    return loss.sum() / num_masks


class MaskClassificationLoss(nn.Module):
    """Hungarian match, then class CE + mask BCE + dice on sampled points."""

    def __init__(  # noqa: PLR0913, PLR0917
        self,
        num_classes: int,
        num_points: int = 12544,
        oversample_ratio: float = 3.0,
        importance_sample_ratio: float = 0.75,
        mask_coefficient: float = 5.0,
        dice_coefficient: float = 5.0,
        class_coefficient: float = 2.0,
        no_object_coefficient: float = 0.1,
        class_weights: list[float] | None = None,
    ) -> None:
        """Initialize MaskClassificationLoss."""
        super().__init__()
        self.num_classes = num_classes
        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio
        self.cost_mask = mask_coefficient
        self.cost_dice = dice_coefficient
        self.cost_class = class_coefficient
        weight = torch.ones(num_classes + 1)
        if class_weights is not None:
            weight[:-1] = torch.tensor(class_weights, dtype=torch.float32)
        weight[-1] = no_object_coefficient
        self.register_buffer("empty_weight", weight)

    def forward(
        self,
        mask_logits: Tensor,
        class_logits: Tensor,
        targets: list[dict[str, Tensor]],
        coord_fn: Callable[[Tensor], Tensor],
    ) -> dict[str, Tensor]:
        """Return unweighted mask, dice and class losses."""
        device_type = mask_logits.device.type
        with torch.autocast(device_type, enabled=False):
            return self._forward(
                mask_logits.float(),
                class_logits.float(),
                targets,
                coord_fn,
            )

    def _match_batch(
        self,
        mask_logits: Tensor,
        class_logits: Tensor,
        targets: list[dict[str, Tensor]],
        coord_fn: Callable[[Tensor], Tensor],
    ) -> list[tuple[Tensor, Tensor]]:
        """Sample the batch once, then assign each image."""
        batch, queries = mask_logits.shape[:2]
        device = mask_logits.device
        empty = torch.empty(0, dtype=torch.long, device=device)
        counts = [int(target["labels"].shape[0]) for target in targets]
        present = [index for index, count in enumerate(counts) if count]
        if not present:
            return [(empty, empty) for _ in range(batch)]

        points = torch.rand(batch, self.num_points, 2, device=device)
        pred_points = points[:, None].expand(batch, queries, -1, -1)
        pred_points = coord_fn(pred_points.reshape(-1, self.num_points, 2))
        pred = point_sample(
            mask_logits.reshape(batch * queries, 1, *mask_logits.shape[-2:]),
            pred_points,
        ).squeeze(1).reshape(batch, queries, self.num_points)
        ignore = torch.stack([target["ignore"] for target in targets]).float()
        valid = point_sample(ignore[:, None], points, nearest=True).flatten(1) < 0.5  # noqa: PLR2004
        repeated = [
            points[index : index + 1].expand(counts[index], -1, -1)
            for index in present
        ]
        gt_points = torch.cat(repeated)
        gt = point_sample(
            torch.cat([targets[index]["masks"].float() for index in present])[:, None],
            gt_points,
        ).squeeze(1)
        probs = class_logits.softmax(-1)
        costs: list[Tensor | None] = [None] * batch
        offset = 0
        for index in present:
            count = counts[index]
            sampled = gt[offset : offset + count]
            offset += count
            labels = targets[index]["labels"]
            cost = self.cost_mask * _pairwise_bce(pred[index], sampled, valid[index])
            cost = cost + self.cost_dice * _pairwise_dice(
                pred[index], sampled, valid[index],
            )
            cost = cost + self.cost_class * (-probs[index][:, labels])
            costs[index] = cost

        flat = torch.cat([costs[index].reshape(-1) for index in present])  # type: ignore[union-attr]
        copied = flat.detach().cpu().numpy()
        indices: list[tuple[Tensor, Tensor]] = []
        cursor = 0
        for count in counts:
            if count == 0:
                indices.append((empty, empty))
                continue
            size = queries * count
            cost_np = copied[cursor : cursor + size].reshape(queries, count)
            cursor += size
            rows, cols = linear_sum_assignment(cost_np)
            indices.append(
                (
                    torch.as_tensor(rows, dtype=torch.long, device=device),
                    torch.as_tensor(cols, dtype=torch.long, device=device),
                ),
            )
        return indices

    def _sample_points(
        self,
        logits: Tensor,
        ignore: Tensor,
        coord_fn: Callable[[Tensor], Tensor],
    ) -> tuple[Tensor, Tensor]:
        count = logits.shape[0]
        oversampled = max(int(self.num_points * self.oversample_ratio), self.num_points)
        coords = torch.rand(count, oversampled, 2, device=logits.device)
        sampled_ignore = point_sample(ignore.float(), coords, nearest=True)
        valid = sampled_ignore.squeeze(1) < 0.5  # noqa: PLR2004
        important = int(self.importance_sample_ratio * self.num_points)
        if important == 0:
            return coords[:, : self.num_points], valid[:, : self.num_points]
        sampled = point_sample(logits, coord_fn(coords)).squeeze(1)
        uncertainty = -sampled.abs()
        uncertainty = uncertainty.masked_fill(~valid, -1e4)
        picked = uncertainty.topk(important, dim=1).indices
        chosen = torch.gather(coords, 1, picked.unsqueeze(-1).expand(-1, -1, 2))
        random_count = self.num_points - important
        if random_count:
            extra = torch.rand(count, random_count, 2, device=logits.device)
            chosen = torch.cat((chosen, extra), dim=1)
        chosen_ignore = point_sample(ignore.float(), chosen, nearest=True)
        valid_chosen = chosen_ignore.squeeze(1) < 0.5  # noqa: PLR2004
        return chosen, valid_chosen

    def _forward(
        self,
        mask_logits: Tensor,
        class_logits: Tensor,
        targets: list[dict[str, Tensor]],
        coord_fn: Callable[[Tensor], Tensor],
    ) -> dict[str, Tensor]:
        with torch.no_grad():
            indices = self._match_batch(
                mask_logits, class_logits, targets, coord_fn,
            )
        matched = sum(src.numel() for src, _ in indices)
        num_masks = _num_masks(matched, mask_logits.device)
        target_classes = torch.full(
            class_logits.shape[:2],
            self.num_classes,
            dtype=torch.long,
            device=class_logits.device,
        )
        zero = mask_logits.sum() * 0
        if matched == 0:
            loss_ce = fn.cross_entropy(
                class_logits.transpose(1, 2),
                target_classes,
                weight=self.empty_weight,
            )
            return {"loss_mask": zero, "loss_dice": zero, "loss_ce": loss_ce}

        batch_idx = torch.cat(
            [torch.full_like(src, b) for b, (src, _) in enumerate(indices)],
        )
        query_idx = torch.cat([src for src, _ in indices])
        target_classes[batch_idx, query_idx] = torch.cat(
            [
                targets[b]["labels"][tgt]
                for b, (_, tgt) in enumerate(indices)
                if tgt.numel()
            ],
        )
        src = mask_logits[batch_idx, query_idx][:, None]
        gt = torch.cat(
            [
                targets[b]["masks"][tgt].float()
                for b, (_, tgt) in enumerate(indices)
                if tgt.numel()
            ],
        )[:, None]
        ignore = torch.stack([target["ignore"] for target in targets])
        ignore = ignore[batch_idx][:, None]
        with torch.no_grad():
            coords, valid = self._sample_points(src.detach(), ignore, coord_fn)
        point_logits = point_sample(src, coord_fn(coords)).squeeze(1)
        point_labels = point_sample(gt, coords).squeeze(1)
        loss_ce = fn.cross_entropy(
            class_logits.transpose(1, 2),
            target_classes,
            weight=self.empty_weight,
        )
        return {
            "loss_mask": _mask_bce(point_logits, point_labels, valid, num_masks),
            "loss_dice": _mask_dice(point_logits, point_labels, valid, num_masks),
            "loss_ce": loss_ce,
        }
