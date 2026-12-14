"""EoMT instance segmentation."""

import logging
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
from lightning.pytorch import LightningModule
from torch import Tensor, nn
from torchmetrics.detection import MeanAveragePrecision

from geo_deep_learning.models.instance.eomt_dofa import EoMTDOFA
from geo_deep_learning.models.instance.optim import build_param_groups
from geo_deep_learning.models.instance.predict import (
    building_size_counts,
    filter_predictions,
    greedy_counts,
    predict_instances,
    strip_ignore,
)
from geo_deep_learning.tools.augmentation import RandomD4, RandomPlanckian
from geo_deep_learning.tools.instance_targets import build_instance_targets
from geo_deep_learning.tools.losses.mask_classification import MaskClassificationLoss
from geo_deep_learning.tools.schedulers.two_stage_warmup_poly import (
    TwoStageWarmupPolySchedule,
)
from geo_deep_learning.tools.utils import load_weights_from_checkpoint, standardization

logger = logging.getLogger(__name__)

_NEW = {"q", "class_head", "mask_head", "upscale"}
_SIZE_NAMES = ("lt100", "100_400", "gt400")


def shift_labels(targets: list[dict[str, Tensor]]) -> list[dict[str, Tensor]]:
    """Shard classes are 1..K. The model uses 0..K-1."""
    return [{**target, "labels": target["labels"] - 1} for target in targets]


def _snapshot(encoder: nn.Module) -> Tensor:
    block = encoder.blocks[len(encoder.blocks) // 2]
    return block.norm1.weight.detach().float().cpu().clone()


def _note_bands(path: str) -> None:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    hparams = checkpoint.get("hyper_parameters") or {}
    kept = {
        key: hparams[key]
        for key in hparams
        if any(token in key for token in ("channel", "band", "class_label", "encoder"))
    }
    logger.info("segmentation checkpoint context: %s", kept or "no band fields")


def _one_class(
    preds: list[dict[str, Tensor]],
    targets: list[dict[str, Tensor]],
    class_id: int,
) -> tuple[list[dict[str, Tensor]], list[dict[str, Tensor]]]:
    chosen_preds = []
    chosen_targets = []
    for pred, target in zip(preds, targets, strict=True):
        pred_keep = pred["labels"] == class_id
        target_keep = target["labels"] == class_id
        if not pred_keep.any() and not target_keep.any():
            continue
        device = pred["labels"].device
        chosen_preds.append(
            {
                "masks": pred["masks"][pred_keep],
                "scores": pred["scores"][pred_keep],
                "labels": torch.zeros(
                    int(pred_keep.sum()),
                    dtype=torch.long,
                    device=device,
                ),
            },
        )
        chosen_targets.append(
            {
                "masks": target["masks"][target_keep],
                "labels": torch.zeros(
                    int(target_keep.sum()),
                    dtype=torch.long,
                    device=target["labels"].device,
                ),
            },
        )
    return chosen_preds, chosen_targets


def _cpu_list(values: list[object]) -> list[object]:
    return [
        item.detach().cpu() if isinstance(item, Tensor) else item for item in values
    ]


class _SegmAP(MeanAveragePrecision):
    """Gather each state list once. Per-image gather deadlocks."""

    def _sync_dist(
        self,
        dist_sync_fn: Callable | None = None,  # noqa: ARG002
        process_group: Any = None,  # noqa: ANN401
    ) -> None:
        if not dist.is_initialized():
            return
        world = dist.get_world_size(process_group)
        if world == 1:
            return
        payload: dict[str, list[object]] = {}
        for name in self._reductions:
            value = getattr(self, name)
            if isinstance(value, list):
                payload[name] = _cpu_list(value)
        gathered: list[dict[str, list[object]] | None] = [None] * world
        dist.all_gather_object(gathered, payload, group=process_group)
        for key in payload:
            setattr(
                self,
                key,
                [item for part in gathered if part is not None for item in part[key]],
            )


class InstanceEoMT(LightningModule):
    """Train EoMT-DOFA for building, structure, and foundation."""

    def __init__(  # noqa: PLR0913
        self,
        encoder: str = "dofa_large",
        image_size: tuple[int, int] = (512, 512),
        num_classes: int = 3,
        num_q: int = 256,
        num_blocks: int = 4,
        num_upscale: int = 2,
        lr: float = 1e-4,
        weight_decay: float = 0.05,
        llrd: float = 0.8,
        warmup_steps: tuple[int, int] = (500, 1000),
        poly_power: float = 0.9,
        num_points: int = 12544,
        mask_coefficient: float = 5.0,
        dice_coefficient: float = 5.0,
        class_coefficient: float = 2.0,
        no_object_coefficient: float = 0.1,
        class_weights: list[float] | None = None,
        class_labels: list[str] | None = None,
        anneal_start: list[float] | None = None,
        anneal_end: list[float] | None = None,
        topk: int = 300,
        score_thresh: float = 0.05,
        max_viz: int = 4,
        weights_from_checkpoint_path: str | None = None,
        load_parts: list[str] | None = None,
        *,
        pretrained: bool = True,
        masked_attn_enabled: bool = True,
        augment: bool = True,
    ) -> None:
        """Initialize InstanceEoMT."""
        super().__init__()
        self.save_hyperparameters()
        self.encoder_name = encoder
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.num_classes = num_classes
        self.num_q = num_q
        self.num_blocks = num_blocks
        self.num_upscale = num_upscale
        self.pretrained = pretrained
        self.masked_attn_enabled = masked_attn_enabled
        self.lr = lr
        self.weight_decay = weight_decay
        self.llrd = llrd
        self.warmup_steps = (int(warmup_steps[0]), int(warmup_steps[1]))
        self.poly_power = poly_power
        self.topk = topk
        self.score_thresh = score_thresh
        self.max_viz = max_viz
        self.augment = augment
        self.weights_from_checkpoint_path = weights_from_checkpoint_path
        self.load_parts = load_parts or ["encoder"]
        denom = num_blocks + 2
        if anneal_start is None:
            anneal_start = [(index + 1) / denom for index in range(num_blocks)]
        if anneal_end is None:
            anneal_end = [(index + 2) / denom for index in range(num_blocks)]
        self.anneal_start = tuple(anneal_start)
        self.anneal_end = tuple(anneal_end)
        self.labels = class_labels or [str(i) for i in range(num_classes)]
        if "building" in self.labels:
            self.building_id = self.labels.index("building")
        else:
            self.building_id = 0
        self.criterion = MaskClassificationLoss(
            num_classes=num_classes,
            num_points=num_points,
            mask_coefficient=mask_coefficient,
            dice_coefficient=dice_coefficient,
            class_coefficient=class_coefficient,
            no_object_coefficient=no_object_coefficient,
            class_weights=class_weights,
        )
        map_kwargs = {
            "iou_type": "segm",
            "max_detection_thresholds": [10, 100, 300],
        }
        self.map = _SegmAP(**map_kwargs)
        self.map_cls = nn.ModuleList(
            [_SegmAP(**map_kwargs) for _ in range(num_classes)],
        )
        self.geometric_aug = RandomD4()
        self.radiometric_aug = RandomPlanckian()
        self._viz: dict[str, Tensor] | None = None

    def state_dict(self, *args: object, **kwargs: object) -> dict[str, Tensor]:
        """Drop augmentation weights from checkpoints."""
        state = super().state_dict(*args, **kwargs)
        return {
            key: value
            for key, value in state.items()
            if not key.startswith(("geometric_aug.", "radiometric_aug."))
        }

    def configure_model(self) -> None:
        """Build the network and optionally load an encoder checkpoint."""
        self.model = EoMTDOFA(
            encoder=self.encoder_name,
            image_size=self.image_size,
            num_classes=self.num_classes,
            num_q=self.num_q,
            num_blocks=self.num_blocks,
            num_upscale=self.num_upscale,
            pretrained=self.pretrained,
            masked_attn_enabled=self.masked_attn_enabled,
        )
        path = self.weights_from_checkpoint_path
        if not path:
            return
        before = _snapshot(self.model.encoder)
        _note_bands(path)
        load_weights_from_checkpoint(
            self.model,
            path,
            load_parts=self.load_parts,
            map_location=self.device,
        )
        delta = (before - _snapshot(self.model.encoder)).abs().max().item()
        logger.info("encoder max abs diff vs init %.6g", delta)
        if delta == 0:
            logger.warning(
                "encoder matches its initialization; the checkpoint did not train it",
            )

    def configure_optimizers(self) -> dict[str, object]:
        """AdamW with explicit layer-wise rates and a two-stage warmup."""
        groups = build_param_groups(self.model, self.lr, self.llrd)
        backbone = sum(group["name"] not in _NEW for group in groups)
        named = [{k: v for k, v in group.items() if k != "name"} for group in groups]
        optimizer = torch.optim.AdamW(named, weight_decay=self.weight_decay)
        total_steps = self.trainer.estimated_stepping_batches
        if not isinstance(total_steps, int) or total_steps < 1:
            msg = (
                "train loader has no finite length; "
                f"estimated_stepping_batches={total_steps}"
            )
            raise RuntimeError(msg)
        scheduler = TwoStageWarmupPolySchedule(
            optimizer,
            num_backbone_params=backbone,
            warmup_steps=self.warmup_steps,
            total_steps=total_steps,
            poly_power=self.poly_power,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }

    def on_after_batch_transfer(
        self,
        batch: dict[str, Tensor],
        dataloader_idx: int,  # noqa: ARG002
    ) -> dict[str, Tensor]:
        """D4 and Planckian in training, standardization on every split."""
        if self.trainer.training and self.augment:
            batch["image"], batch["mask"], batch["instance"] = self.geometric_aug(
                batch["image"],
                batch["mask"],
                batch["instance"],
            )
            batch["image"] = self.radiometric_aug(batch["image"], batch["wavelengths"])
        batch["image"] = standardization(batch["image"], batch["mean"], batch["std"])
        return batch

    def _coord_fn(self, image_size: tuple[int, int]) -> Callable[[Tensor], Tensor]:
        def transform(points: Tensor) -> Tensor:
            return self.model.image_to_logit_coords(points, image_size)

        return transform

    def _loss(
        self,
        preds: list[tuple[Tensor, Tensor]],
        targets: list[dict[str, Tensor]],
        image_size: tuple[int, int],
    ) -> tuple[Tensor, list[dict[str, Tensor]]]:
        transform = self._coord_fn(image_size)
        total = preds[0][0].sum() * 0
        parts = []
        for mask_logits, class_logits in preds:
            losses = self.criterion(mask_logits, class_logits, targets, transform)
            total = total + (
                self.criterion.cost_mask * losses["loss_mask"]
                + self.criterion.cost_dice * losses["loss_dice"]
                + self.criterion.cost_class * losses["loss_ce"]
            )
            parts.append(losses)
        return total, parts

    def _log_parts(
        self,
        prefix: str,
        parts: list[dict[str, Tensor]],
        total: Tensor,
        batch_size: int,
    ) -> None:
        sync = prefix == "val"
        for index, losses in enumerate(parts):
            for key, value in losses.items():
                self.log(
                    f"{prefix}_{key}_{index}",
                    value,
                    on_step=not sync,
                    on_epoch=True,
                    sync_dist=True,
                    batch_size=batch_size,
                )
        self.log(
            f"{prefix}_loss",
            total,
            prog_bar=True,
            on_step=not sync,
            on_epoch=True,
            sync_dist=True,
            batch_size=batch_size,
        )

    def training_step(self, batch: dict[str, Tensor], batch_idx: int) -> Tensor:  # noqa: ARG002
        """Match, then sum the weighted stage losses. No logit upsampling."""
        targets = shift_labels(
            build_instance_targets(batch["instance"], batch["inst_class"]),
        )
        preds = self.model(batch["image"], batch["wavelengths"])
        image_size = (int(batch["image"].shape[-2]), int(batch["image"].shape[-1]))
        total, parts = self._loss(preds, targets, image_size)
        self._log_parts("train", parts, total, batch["image"].shape[0])
        return total

    def on_train_batch_end(
        self,
        outputs: Tensor,  # noqa: ARG002
        batch: dict[str, Tensor],  # noqa: ARG002
        batch_idx: int,  # noqa: ARG002
    ) -> None:
        """Annealing probability falls from 1 to 0. Zero skips the mask."""
        total = float(self.trainer.estimated_stepping_batches)
        step = float(self.global_step)
        for index, (start, end) in enumerate(
            zip(self.anneal_start, self.anneal_end, strict=True),
        ):
            self.model.attn_mask_probs[index] = _anneal(
                start,
                step,
                end,
                self.poly_power,
                total,
            )
            self.log(
                f"attn_mask_prob_{index}",
                self.model.attn_mask_probs[index],
                on_step=True,
                on_epoch=False,
            )

    def on_validation_epoch_start(self) -> None:
        """Reset the greedy counts for this epoch."""
        device = self.device
        self._tp = torch.zeros(self.num_classes, device=device)
        self._fp = torch.zeros(self.num_classes, device=device)
        self._fn = torch.zeros(self.num_classes, device=device)
        self._size_tp = torch.zeros(len(_SIZE_NAMES), device=device)
        self._size_fn = torch.zeros(len(_SIZE_NAMES), device=device)

    def validation_step(self, batch: dict[str, Tensor], batch_idx: int) -> None:
        """Val loss, mAP on the final stage, and greedy precision/recall."""
        targets = shift_labels(
            build_instance_targets(batch["instance"], batch["inst_class"]),
        )
        preds = self.model(batch["image"], batch["wavelengths"])
        image_size = (int(batch["image"].shape[-2]), int(batch["image"].shape[-1]))
        total, parts = self._loss(preds, targets, image_size)
        self._log_parts("val", parts, total, batch["image"].shape[0])
        mask_logits, class_logits = preds[-1]
        instances = predict_instances(
            self.model,
            mask_logits,
            class_logits,
            image_size,
            k=self.topk,
        )
        instances = strip_ignore(instances, [target["ignore"] for target in targets])
        self.map.update(instances, _metric_targets(targets))
        for class_id, metric in enumerate(self.map_cls):
            class_targets = _metric_targets(targets)
            chosen_preds, chosen_targets = _one_class(
                instances,
                class_targets,
                class_id,
            )
            if chosen_preds:
                metric.update(chosen_preds, chosen_targets)
        scored = filter_predictions(instances, self.score_thresh)
        metric_targets = _metric_targets(targets)
        tp, fp, fn = greedy_counts(scored, metric_targets, self.num_classes)
        self._tp += tp
        self._fp += fp
        self._fn += fn
        size_tp, size_fn = building_size_counts(
            scored,
            metric_targets,
            self.building_id,
        )
        self._size_tp += size_tp
        self._size_fn += size_fn
        if batch_idx == 0 and self.trainer.is_global_zero:
            self._viz = _viz_payload(batch, scored, targets, self.max_viz)

    def on_validation_epoch_end(self) -> None:
        """Log mAP and the greedy operating point."""
        stats = self.map.compute()
        self.log("val_map", stats["map"], sync_dist=False)
        self.log("val_map_50", stats["map_50"], sync_dist=False)
        for metric, name in zip(self.map_cls, self.labels, strict=True):
            class_stats = metric.compute()
            self.log(
                f"val_map_50_{name}",
                class_stats["map_50"],
                sync_dist=False,
            )
            metric.reset()
        self.map.reset()
        tp, fp, fn = self._tp, self._fp, self._fn
        size_tp, size_fn = self._size_tp, self._size_fn
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(tp)
            dist.all_reduce(fp)
            dist.all_reduce(fn)
            dist.all_reduce(size_tp)
            dist.all_reduce(size_fn)
        for class_id, name in enumerate(self.labels):
            precision = tp[class_id] / (tp[class_id] + fp[class_id]).clamp(min=1)
            recall = tp[class_id] / (tp[class_id] + fn[class_id]).clamp(min=1)
            self.log(f"val_precision_{name}", precision, sync_dist=False)
            self.log(f"val_recall_{name}", recall, sync_dist=False)
        building = self.labels[self.building_id]
        for index, bin_name in enumerate(_SIZE_NAMES):
            support = size_tp[index] + size_fn[index]
            if support > 0:
                self.log(
                    f"val_recall_{building}_{bin_name}",
                    size_tp[index] / support,
                    sync_dist=False,
                )
            self.log(f"val_fn_{building}_{bin_name}", size_fn[index], sync_dist=False)


def _anneal(start: float, step: float, end: float, power: float, total: float) -> float:
    begin = start * total
    finish = end * total
    if step < begin:
        return 1.0
    if step >= finish:
        return 0.0
    progress = (step - begin) / max(finish - begin, 1.0)
    return (1.0 - progress) ** power


def _metric_targets(targets: list[dict[str, Tensor]]) -> list[dict[str, Tensor]]:
    return [
        {"masks": target["masks"], "labels": target["labels"]} for target in targets
    ]


def _viz_payload(
    batch: dict[str, Tensor],
    preds: list[dict[str, Tensor]],
    targets: list[dict[str, Tensor]],
    limit: int,
) -> dict[str, object]:
    count = min(limit, batch["image"].shape[0], len(preds))
    return {
        "image": batch["image"][:count].detach(),
        "mean": batch["mean"][:count].detach(),
        "std": batch["std"][:count].detach(),
        "instance": batch["instance"][:count].detach(),
        "gt_labels": [targets[i]["labels"].detach() for i in range(count)],
        "gt_masks": [targets[i]["masks"].detach() for i in range(count)],
        "pred_labels": [preds[i]["labels"].detach() for i in range(count)],
        "pred_masks": [preds[i]["masks"].detach() for i in range(count)],
        "pred_scores": [preds[i]["scores"].detach() for i in range(count)],
    }
