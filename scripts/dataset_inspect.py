"""Quick inspection of the Penguyen02/so101_pickplace_clean dataset.

Run:
    python scripts/dataset_inspect.py
"""

import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset

DATASET_ID = "Penguyen02/so101_pickplace_clean"


def main():
    print(f"Loading dataset: {DATASET_ID}")
    ds = LeRobotDataset(DATASET_ID)

    print("\n=== Basic info ===")
    print(f"  Episodes : {ds.num_episodes}")
    print(f"  Frames   : {ds.num_frames}")
    print(f"  FPS      : {ds.fps}")

    print("\n=== Features ===")
    for k, v in ds.features.items():
        print(f"  {k}: {v}")

    print("\n=== Sample [0] ===")
    sample = ds[0]
    for k, v in sample.items():
        if isinstance(v, torch.Tensor):
            print(
                f"  {k:40s} shape={str(v.shape):20s} dtype={v.dtype}  "
                f"min={v.float().min():.3f}  max={v.float().max():.3f}"
            )
        else:
            print(f"  {k:40s} {v}")

    print("\n=== Action statistics (first 500 frames) ===")
    actions = torch.stack([ds[i]["action"].float() for i in range(min(500, len(ds)))])
    print(f"  mean : {actions.mean(0).tolist()}")
    print(f"  std  : {actions.std(0).tolist()}")
    print(f"  min  : {actions.min(0).values.tolist()}")
    print(f"  max  : {actions.max(0).values.tolist()}")

    print("\nDataset inspection complete.")


if __name__ == "__main__":
    main()
