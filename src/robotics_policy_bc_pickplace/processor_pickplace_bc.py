"""Dataset processor: wraps LeRobotDataset and handles normalization."""

import torch
from torch.utils.data import Dataset


class NormStats:
    """Holds mean/std tensors and provides normalize/denormalize."""

    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        self.mean = mean
        self.std = std

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean.to(x.device)) / (self.std.to(x.device) + 1e-8)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * (self.std.to(x.device) + 1e-8) + self.mean.to(x.device)


def compute_norm_stats(lerobot_dataset) -> dict[str, NormStats]:
    """Compute mean/std for state and action over the full dataset.

    Iterates the raw dataset once — expects float tensors.
    Returns a dict with keys 'state' and 'action'.
    """
    state_sum = torch.zeros(6)
    action_sum = torch.zeros(6)
    state_sq_sum = torch.zeros(6)
    action_sq_sum = torch.zeros(6)
    n = len(lerobot_dataset)

    for i in range(n):
        sample = lerobot_dataset[i]
        s = sample["observation.state"].float()
        a = sample["action"].float()
        state_sum += s
        action_sum += a
        state_sq_sum += s ** 2
        action_sq_sum += a ** 2

    state_mean = state_sum / n
    action_mean = action_sum / n
    state_std = (state_sq_sum / n - state_mean ** 2).clamp(min=0).sqrt()
    action_std = (action_sq_sum / n - action_mean ** 2).clamp(min=0).sqrt()

    return {
        "state": NormStats(state_mean, state_std),
        "action": NormStats(action_mean, action_std),
    }


class PickPlaceDataset(Dataset):
    """Thin wrapper around LeRobotDataset that returns normalised tensors.

    Items returned:
        image  : (3, H, W) float32 in [0, 1]   — CHW, no further rescaling needed
        state  : (6,)      float32 normalised
        action : (6,)      float32 normalised
    """

    IMAGE_KEY = "observation.images.front"
    STATE_KEY = "observation.state"
    ACTION_KEY = "action"

    def __init__(self, lerobot_dataset, norm_stats: dict[str, NormStats]):
        self.ds = lerobot_dataset
        self.norm = norm_stats

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.ds[idx]
        image = sample[self.IMAGE_KEY].float()       # (3, H, W) in [0,1]
        state = sample[self.STATE_KEY].float()
        action = sample[self.ACTION_KEY].float()

        return {
            "image": image,
            "state": self.norm["state"].normalize(state),
            "action": self.norm["action"].normalize(action),
        }
