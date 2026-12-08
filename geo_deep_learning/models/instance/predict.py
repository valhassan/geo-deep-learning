"""Instance post-processing: top-k masks, ignore strip, greedy IoU 0.5."""

import torch
from torch import Tensor

from geo_deep_learning.models.instance.eomt_dofa import EoMTDOFA

_IOU_AT = 0.5
_SIZE_LT = 100
_SIZE_MID = 400
_N_SIZE_BINS = 3


def predict_instances(
    model: EoMTDOFA,
    mask_logits: Tensor,
    class_logits: Tensor,
    image_size: tuple[int, int],
    k: int = 300,
) -> list[dict[str, Tensor]]:
    """Top-k over (query, class). No score threshold."""
    probs = class_logits.softmax(-1)[..., :-1]
    flat = probs.flatten(1)
    take = min(k, flat.shape[1])
    scores, index = flat.topk(take, dim=1)
    classes = probs.shape[-1]
    labels = index % classes
    queries = index // classes
    preds = []
    for image in range(mask_logits.shape[0]):
        logits = model.to_image(mask_logits[image : image + 1], image_size)[0]
        logits = logits[queries[image]]
        masks = logits > 0
        flat_masks = masks.flatten(1)
        denom = flat_masks.sum(1).clamp(min=1)
        mask_score = (logits.sigmoid().flatten(1) * flat_masks).sum(1) / denom
        preds.append(
            {
                "masks": masks,
                "labels": labels[image],
                "scores": scores[image] * mask_score,
            },
        )
    return preds


def strip_ignore(
    preds: list[dict[str, Tensor]],
    ignores: list[Tensor],
) -> list[dict[str, Tensor]]:
    """Clear ignore pixels and drop masks that become empty."""
    stripped = []
    for pred, ignore in zip(preds, ignores, strict=True):
        masks = pred["masks"] & ~ignore
        if masks.numel():
            alive = masks.flatten(1).any(1)
        else:
            alive = masks.new_zeros(0, dtype=torch.bool)
        kept = {key: pred[key][alive] for key in ("masks", "labels", "scores")}
        stripped.append(kept)
    return stripped


def filter_predictions(
    preds: list[dict[str, Tensor]],
    score_thresh: float = 0.05,
) -> list[dict[str, Tensor]]:
    """Drop low scores and empty masks. Not used for mAP."""
    kept = []
    for pred in preds:
        alive = pred["scores"] >= score_thresh
        if pred["masks"].numel():
            alive = alive & pred["masks"].flatten(1).any(1)
        kept.append({key: pred[key][alive] for key in ("masks", "labels", "scores")})
    return kept


def mask_iou(pred: Tensor, target: Tensor) -> Tensor:
    """IoU of (P, H, W) and (G, H, W) boolean masks."""
    pred_f = pred.flatten(1).float()
    target_f = target.flatten(1).float()
    intersection = pred_f @ target_f.T
    union = pred_f.sum(1)[:, None] + target_f.sum(1)[None, :] - intersection
    return intersection / union.clamp(min=1e-6)


def greedy_counts(
    preds: list[dict[str, Tensor]],
    targets: list[dict[str, Tensor]],
    num_classes: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Count true positives, false positives and false negatives at IoU 0.5."""
    device = preds[0]["scores"].device if preds else torch.device("cpu")
    tp = torch.zeros(num_classes, device=device)
    fp = torch.zeros(num_classes, device=device)
    fn = torch.zeros(num_classes, device=device)
    for pred, target in zip(preds, targets, strict=True):
        for class_id in range(num_classes):
            pred_keep = pred["labels"] == class_id
            gt_keep = target["labels"] == class_id
            pred_masks = pred["masks"][pred_keep]
            pred_scores = pred["scores"][pred_keep]
            gt_masks = target["masks"][gt_keep]
            if gt_masks.numel() == 0 and pred_masks.numel() == 0:
                continue
            if gt_masks.numel() == 0:
                fp[class_id] += pred_masks.shape[0]
                continue
            if pred_masks.numel() == 0:
                fn[class_id] += gt_masks.shape[0]
                continue
            order = pred_scores.argsort(descending=True)
            ious = mask_iou(pred_masks[order], gt_masks)
            taken = torch.zeros(gt_masks.shape[0], dtype=torch.bool, device=device)
            for row in range(ious.shape[0]):
                scores = ious[row].clone()
                scores[taken] = -1
                match = int(scores.argmax())
                if scores[match] >= _IOU_AT:
                    taken[match] = True
                    tp[class_id] += 1
                else:
                    fp[class_id] += 1
            fn[class_id] += (~taken).sum()
    return tp, fp, fn


def _size_bins(areas: Tensor) -> Tensor:
    bins = torch.full((areas.shape[0],), 2, dtype=torch.long, device=areas.device)
    bins[areas < _SIZE_LT] = 0
    mid = (areas >= _SIZE_LT) & (areas <= _SIZE_MID)
    bins[mid] = 1
    return bins


def building_size_counts(
    preds: list[dict[str, Tensor]],
    targets: list[dict[str, Tensor]],
    class_id: int = 0,
) -> tuple[Tensor, Tensor]:
    """TP and FN at IoU 0.5 for one class, binned by GT area."""
    device = preds[0]["scores"].device if preds else torch.device("cpu")
    tp = torch.zeros(_N_SIZE_BINS, device=device)
    fn = torch.zeros(_N_SIZE_BINS, device=device)
    for pred, target in zip(preds, targets, strict=True):
        gt_masks = target["masks"][target["labels"] == class_id]
        if gt_masks.numel() == 0:
            continue
        bins = _size_bins(gt_masks.flatten(1).sum(1))
        pred_keep = pred["labels"] == class_id
        pred_masks = pred["masks"][pred_keep]
        taken = torch.zeros(gt_masks.shape[0], dtype=torch.bool, device=device)
        if pred_masks.numel():
            order = pred["scores"][pred_keep].argsort(descending=True)
            ious = mask_iou(pred_masks[order], gt_masks)
            for row in range(ious.shape[0]):
                scores = ious[row].clone()
                scores[taken] = -1
                match = int(scores.argmax())
                if scores[match] >= _IOU_AT:
                    taken[match] = True
        for index, bin_id in enumerate(bins.tolist()):
            if taken[index]:
                tp[int(bin_id)] += 1
            else:
                fn[int(bin_id)] += 1
    return tp, fn
