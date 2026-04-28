"""Train the PickPlace BC model.

Run from the project root:
    python scripts/train.py

Outputs are saved to outputs/bc_pickplace/<run_name>/
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from torch.utils.data import DataLoader, Subset, random_split

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from robotics_policy_bc_pickplace import (
    PickPlaceBCConfig,
    PickPlaceBCModel,
    PickPlaceDataset,
    compute_norm_stats,
)

DATASET_ID = "Penguyen02/so101_pickplace_clean"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",        type=int,   default=100)
    p.add_argument("--batch-size",    type=int,   default=32)
    p.add_argument("--lr",            type=float, default=1e-5,  help="Adam lr (paper: ~1e-5)")
    p.add_argument("--val-split",     type=float, default=0.1,   help="Fraction for validation")
    p.add_argument("--test-split",    type=float, default=0.1,   help="Fraction for held-out test")
    p.add_argument("--patience",      type=int,   default=15,    help="Early stopping patience (epochs)")
    p.add_argument("--freeze-cnn",    action="store_true",        help="Freeze ResNet backbone")
    p.add_argument("--no-pretrained", action="store_true",        help="Train CNN from scratch")
    p.add_argument("--workers",       type=int,   default=2)
    p.add_argument("--output-dir",    type=str,   default="outputs/bc_pickplace")
    return p.parse_args()


def mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).abs().mean()


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total_loss = total_mae = 0.0
    with torch.set_grad_enabled(train):
        for batch in loader:
            image  = batch["image"].to(device)
            state  = batch["state"].to(device)
            action = batch["action"].to(device)

            pred = model(image, state)
            loss = criterion(pred, action)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(image)
            total_mae  += mae(pred, action).item() * len(image)

    n = len(loader.dataset)
    return total_loss / n, total_mae / n


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Output directory ────────────────────────────────────────────────────
    run_name = f"bs{args.batch_size}_lr{args.lr}_ep{args.epochs}"
    out_dir = Path(args.output_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving to: {out_dir}")

    # ── Load dataset ────────────────────────────────────────────────────────
    print(f"\nLoading dataset: {DATASET_ID}")
    raw_ds = LeRobotDataset(DATASET_ID)
    print(f"  Total frames: {len(raw_ds)}")

    # ── Compute normalisation stats ─────────────────────────────────────────
    print("Computing normalisation statistics (one pass over dataset)...")
    t0 = time.time()
    norm_stats = compute_norm_stats(raw_ds)
    print(f"  Done in {time.time()-t0:.1f}s")
    print(f"  state  mean: {norm_stats['state'].mean.tolist()}")
    print(f"  state  std : {norm_stats['state'].std.tolist()}")
    print(f"  action mean: {norm_stats['action'].mean.tolist()}")
    print(f"  action std : {norm_stats['action'].std.tolist()}")

    # Save norm stats alongside model for inference
    norm_json = {
        "state_mean":  norm_stats["state"].mean.tolist(),
        "state_std":   norm_stats["state"].std.tolist(),
        "action_mean": norm_stats["action"].mean.tolist(),
        "action_std":  norm_stats["action"].std.tolist(),
    }
    with open(out_dir / "norm_stats.json", "w") as f:
        json.dump(norm_json, f, indent=2)

    # ── Wrap dataset ────────────────────────────────────────────────────────
    dataset = PickPlaceDataset(raw_ds, norm_stats)

    n = len(dataset)
    test_size  = max(1, int(n * args.test_split))
    val_size   = max(1, int(n * args.val_split))
    train_size = n - val_size - test_size
    train_ds, val_ds, test_ds = random_split(
        dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    print(f"\nSplit  →  train: {len(train_ds)}  val: {len(val_ds)}  test: {len(test_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True,
    )

    # ── Model ───────────────────────────────────────────────────────────────
    config = PickPlaceBCConfig(
        use_pretrained_cnn=not args.no_pretrained,
        freeze_cnn=args.freeze_cnn,
    )
    model = PickPlaceBCModel(config).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel  →  total params: {total_params:,}  trainable: {trainable_params:,}")

    # ── Optimizer & Loss ────────────────────────────────────────────────────
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.MSELoss()

    # ── Training loop with early stopping ──────────────────────────────────
    best_val_loss = float("inf")
    epochs_no_improve = 0
    history = []

    print(f"\n{'Epoch':>6}  {'Train MSE':>12}  {'Val MSE':>10}  {'Val MAE':>9}  {'LR':>10}  {'Time':>6}")
    print("-" * 65)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        train_loss, train_mae_val = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss,   val_mae_val   = run_epoch(model, val_loader,   criterion, optimizer, device, train=False)
        scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        print(
            f"{epoch:>6}  {train_loss:>12.6f}  {val_loss:>10.6f}  "
            f"{val_mae_val:>9.6f}  {lr:>10.2e}  {elapsed:>5.1f}s"
        )

        history.append({
            "epoch": epoch,
            "train_mse": train_loss,
            "train_mae": train_mae_val,
            "val_mse": val_loss,
            "val_mae": val_mae_val,
            "lr": lr,
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), out_dir / "best_model.pt")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.patience:
                print(f"\nEarly stopping at epoch {epoch} (no improvement for {args.patience} epochs)")
                break

    # Save final model and training history
    torch.save(model.state_dict(), out_dir / "last_model.pt")
    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    # Save config
    import dataclasses
    config.state_mean  = norm_json["state_mean"]
    config.state_std   = norm_json["state_std"]
    config.action_mean = norm_json["action_mean"]
    config.action_std  = norm_json["action_std"]
    with open(out_dir / "config.json", "w") as f:
        json.dump(dataclasses.asdict(config), f, indent=2)

    # ── Held-out test evaluation (load best checkpoint) ─────────────────────
    print("\n=== Test set evaluation (best model) ===")
    model.load_state_dict(torch.load(out_dir / "best_model.pt", map_location=device))
    test_mse, test_mae_val = run_epoch(model, test_loader, criterion, optimizer, device, train=False)
    print(f"  Test MSE : {test_mse:.6f}")
    print(f"  Test MAE : {test_mae_val:.6f}")

    with open(out_dir / "test_results.json", "w") as f:
        json.dump({"test_mse": test_mse, "test_mae": test_mae_val}, f, indent=2)

    print(f"\nBest val MSE: {best_val_loss:.6f}")
    print(f"Saved to: {out_dir}")


if __name__ == "__main__":
    main()
