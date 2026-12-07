"""Log a few validation panels: RGB, ground truth, predictions."""

import numpy as np
from lightning.pytorch import Callback, LightningModule, Trainer
from torch import Tensor

_COLORS = np.array(
    [
        [0.90, 0.20, 0.20],
        [0.95, 0.75, 0.15],
        [0.20, 0.55, 0.95],
    ],
    dtype=np.float32,
)


def _paint(
    masks: list[Tensor],
    labels: list[Tensor],
    scores: list[Tensor] | None,
    shape: tuple[int, int],
) -> np.ndarray:
    canvas = np.zeros((shape[0], shape[1], 3), dtype=np.float32)
    if not masks:
        return canvas
    order = range(len(masks))
    if scores is not None:
        order = sorted(order, key=lambda index: float(scores[index]))
    for index in order:
        color = _COLORS[int(labels[index]) % len(_COLORS)]
        canvas[masks[index].detach().cpu().numpy()] = color
    return canvas


class InstanceVizCallback(Callback):
    """Write one panel from the first validation batch."""

    def on_validation_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        outputs: object,  # noqa: ARG002
        batch: dict,  # noqa: ARG002
        batch_idx: int,
    ) -> None:
        """Log the panel stashed by the task."""
        payload = getattr(pl_module, "_viz", None)
        if payload is None or batch_idx != 0 or not trainer.is_global_zero:
            return
        logger = trainer.logger
        if logger is None or not hasattr(logger, "experiment"):
            return
        panel = _panel(payload)
        try:
            logger.experiment.log_image(
                logger.run_id,
                panel,
                f"val_instances_epoch_{trainer.current_epoch}.png",
            )
        except Exception as exc:  # noqa: BLE001
            pl_module.print(f"instance viz skipped: {exc}")
        pl_module._viz = None  # noqa: SLF001


def _panel(payload: dict) -> np.ndarray:
    tiles = []
    for index in range(payload["image"].shape[0]):
        image = payload["image"][index]
        mean = payload["mean"][index].view(-1, 1, 1)
        std = payload["std"][index].view(-1, 1, 1)
        rgb = (image * std + mean).clamp(0, 1)[:3]
        rgb = rgb.detach().cpu().permute(1, 2, 0).numpy()
        shape = (rgb.shape[0], rgb.shape[1])
        gt = _paint(
            list(payload["gt_masks"][index]),
            list(payload["gt_labels"][index]),
            None,
            shape,
        )
        pred = _paint(
            list(payload["pred_masks"][index]),
            list(payload["pred_labels"][index]),
            list(payload["pred_scores"][index]),
            shape,
        )
        tiles.append(np.concatenate((rgb, gt, pred), axis=1))
    return (np.concatenate(tiles, axis=0) * 255).astype(np.uint8)
