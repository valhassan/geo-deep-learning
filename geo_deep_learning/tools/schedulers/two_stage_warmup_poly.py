"""Two-stage warmup then poly decay. Ported from tue-mps/eomt (MIT)."""

from torch.optim.lr_scheduler import LRScheduler


class TwoStageWarmupPolySchedule(LRScheduler):
    """New modules warm up first; backbone groups stay at 0, then warm up."""

    def __init__(  # noqa: PLR0913
        self,
        optimizer: object,
        num_backbone_params: int,
        warmup_steps: tuple[int, int],
        total_steps: int,
        poly_power: float,
        last_epoch: int = -1,
    ) -> None:
        """Initialize TwoStageWarmupPolySchedule."""
        self.num_backbone_params = num_backbone_params
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.poly_power = poly_power
        super().__init__(optimizer, last_epoch)

    def _poly(self, base_lr: float, adjusted: float, span: float) -> float:
        # A negative base raised to a fractional power is complex, and AdamW
        # then dies in the weight-decay multiply.
        remaining = max(0.0, 1.0 - adjusted / span)
        return base_lr * remaining**self.poly_power

    def get_lr(self) -> list[float]:  # noqa: D102
        step = self.last_epoch
        lrs = []
        head_warmup, backbone_warmup = self.warmup_steps
        for index, base_lr in enumerate(self.base_lrs):
            if index >= self.num_backbone_params:
                if head_warmup > 0 and step < head_warmup:
                    lr = base_lr * (step / head_warmup)
                else:
                    adjusted = max(0, step - head_warmup)
                    span = max(1, self.total_steps - head_warmup)
                    lr = self._poly(base_lr, adjusted, span)
            elif step < head_warmup:
                lr = 0
            elif step < head_warmup + backbone_warmup:
                lr = base_lr * ((step - head_warmup) / backbone_warmup)
            else:
                adjusted = max(0, step - head_warmup - backbone_warmup)
                span = max(1, self.total_steps - head_warmup - backbone_warmup)
                lr = self._poly(base_lr, adjusted, span)
            lrs.append(lr)
        return lrs
