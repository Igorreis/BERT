
import random
import torch
import numpy as np

def set_seed(seed: int = 42):
    """Set seed across random libs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class WarmupLinearSchedule(torch.optim.lr_scheduler._LRScheduler):
    """
    Linear warmup to a peak LR, then linear decay to zero over total_steps.
    """
    def __init__(self, optimizer, warmup_steps, total_steps, last_epoch: int = -1):
        self.warmup_steps = max(1, int(warmup_steps))
        self.total_steps = max(self.warmup_steps + 1, int(total_steps))
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self.last_epoch + 1
        lrs = []
        for base_lr in self.base_lrs:
            if step <= self.warmup_steps:
                # Warmup: scale linearly from 0 -> base_lr
                lrs.append(base_lr * step / float(self.warmup_steps))
            else:
                # Decay linearly from base_lr -> 0
                remaining = max(0, self.total_steps - step)
                denom = max(1, self.total_steps - self.warmup_steps)
                lrs.append(base_lr * (remaining / float(denom)))
        return lrs
