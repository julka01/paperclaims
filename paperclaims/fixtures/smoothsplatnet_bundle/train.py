"""
Training script for airfoil flow models.

Training loss: mean per-point L2 norm — identical to the competition metric.
Validation metric: same, reported per-sample mean ± std.

Usage:
    python train.py
    python train.py --epochs 80 --lr 3e-4 --run-dir runs/exp1
    python train.py --resume runs/exp1/ckpt_best.pt
"""

import argparse
import math
import os
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from dataset import get_loaders


# ─── Lazy model registry (avoids importing broken models at startup) ─────

def _lazy_import(module_path: str, class_name: str):
    """Return a factory that imports the class on first call."""
    def factory():
        import importlib
        mod = importlib.import_module(module_path)
        cls = getattr(mod, class_name)
        return cls()
    return factory


_MODEL_DEFS = [
    ("airfoil_flow_net",      "AirfoilFlowNet",      "models.airfoil_flow_net.model",      "AirfoilFlowNet"),
    ("airfoil_flow_net_v2",   "AirfoilFlowNetV2",    "models.airfoil_flow_net_v2.model",   "AirfoilFlowNetV2"),
    ("airfoil_flow_net_v3",   "AirfoilFlowNetV3",    "models.airfoil_flow_net_v3.model",   "AirfoilFlowNetV3"),
    ("airfoil_flow_net_v4",   "AirfoilFlowNetV4",    "models.airfoil_flow_net_v4.model",   "AirfoilFlowNetV4"),
    ("airfoil_flow_net_v5",   "AirfoilFlowNetV5",    "models.airfoil_flow_net_v5.model",   "AirfoilFlowNetV5"),
    ("airfoil_flow_net_v6",   "AirfoilFlowNetV6",    "models.airfoil_flow_net_v6.model",   "AirfoilFlowNetV6"),
    ("airfoil_flow_net_v7",   "AirfoilFlowNetV7",    "models.airfoil_flow_net_v7.model",   "AirfoilFlowNetV7"),
    ("airfoil_flow_net_v8",   "AirfoilFlowNetV8",    "models.airfoil_flow_net_v8.model",   "AirfoilFlowNetV8"),
    ("airfoil_flow_net_v9",   "AirfoilFlowNetV9",    "models.airfoil_flow_net_v9.model",   "AirfoilFlowNetV9"),
    ("airfoil_flow_net_v10",  "AirfoilFlowNetV10",   "models.airfoil_flow_net_v10.model",  "AirfoilFlowNetV10"),
    ("airfoil_flow_net_v11",  "AirfoilFlowNetV11",   "models.airfoil_flow_net_v11.model",  "AirfoilFlowNetV11"),
    ("airfoil_flow_net_v4_2", "AirfoilFlowNetV4_2",  "models.airfoil_flow_net_v4_2.model", "AirfoilFlowNetV4"),
    ("airfoil_flow_net_v12",  "AirfoilFlowNetV12",   "models.airfoil_flow_net_v12.model",  "AirfoilFlowNetV12"),
    ("airfoil_flow_net_v13",  "AirfoilFlowNetV13",   "models.airfoil_flow_net_v13.model",  "AirfoilFlowNetV13"),
    ("airfoil_flow_net_v14",  "AirfoilFlowNetV14",   "models.airfoil_flow_net_v14.model",  "AirfoilFlowNetV14"),
    ("airfoil_flow_net_v15",  "AirfoilFlowNetV15",   "models.airfoil_flow_net_v15.model",  "AirfoilFlowNetV15"),
    ("airfoil_flow_net_v16",  "AirfoilFlowNetV16",   "models.airfoil_flow_net_v16.model",  "AirfoilFlowNetV16"),
    ("airfoil_flow_net_v17",  "AirfoilFlowNetV17",   "models.airfoil_flow_net_v17.model",  "AirfoilFlowNetV17"),
]

MODEL_SPECS = {
    key: {
        "label": label,
        "factory": _lazy_import(mod, cls),
        "weights_dst": Path(__file__).parent / "models" / key / "state_dict.pt",
    }
    for key, label, mod, cls in _MODEL_DEFS
}


# ─── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train an airfoil flow model")
    p.add_argument("--model",         type=str,   default="airfoil_flow_net",
                   choices=sorted(MODEL_SPECS),
                   help="which model architecture to train")
    p.add_argument("--epochs",        type=int,   default=50,
                   help="total training epochs")
    p.add_argument("--lr",            type=float, default=3e-4,
                   help="peak learning rate (AdamW)")
    p.add_argument("--weight-decay",  type=float, default=1e-5)
    p.add_argument("--clip-grad",     type=float, default=1.0,
                   help="max gradient norm (0 = disabled)")
    p.add_argument("--warmup-epochs", type=int,   default=3,
                   help="linear LR warmup")
    p.add_argument("--seed",          type=int,   default=42)
    p.add_argument("--split-by",      type=str,   default="geometry",
                   choices=["file", "geometry"],
                   help="geometry split avoids data leakage (recommended)")
    p.add_argument("--val-fraction",  type=float, default=0.1,
                   help="minimum fraction of files kept for validation")
    p.add_argument("--device",        type=str,   default=None,
                   help="cuda | mps | cpu  (auto-detected if omitted)")
    p.add_argument("--run-dir",       type=str,   default="runs/default",
                   help="directory to save checkpoints and logs")
    p.add_argument("--grad-accum",    type=int,   default=1,
                   help="gradient accumulation steps (simulate larger batch)")
    p.add_argument("--amp",           action="store_true",
                   help="automatic mixed precision (CUDA only)")
    p.add_argument("--resume",        type=str,   default=None,
                   help="path to checkpoint (.pt) to resume training from")
    p.add_argument("--data-dir",      type=str,   default=None,
                   help="directory with .npz files (defaults to dataset.py DATA_DIR)")
    p.add_argument("--max-samples",   type=int,   default=None,
                   help="cap train+val files for quick local sanity checks (e.g. --max-samples 8)")
    p.add_argument("--early-stop-patience", type=int, default=0,
                   help="stop after this many consecutive non-improving val epochs (0 = disabled)")
    return p.parse_args()


def build_model(model_name: str):
    spec = MODEL_SPECS[model_name]
    return spec["factory"](), spec


def model_has_complex_params(model: torch.nn.Module) -> bool:
    return any(p.is_complex() for p in model.parameters())


# ─── Device ───────────────────────────────────────────────────────────────────

def get_device(requested) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ─── LR schedule: linear warmup → cosine decay ────────────────────────────────

def make_scheduler(optimizer, warmup_epochs: int, total_epochs: int) -> LambdaLR:
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, lr_lambda)


# ─── Loss = competition metric ─────────────────────────────────────────────────

def l2_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Mean per-point L2 norm: matches the official evaluation metric.
    pred, target: (B, T, N, 3)
    Returns: scalar
    """
    return (pred - target).norm(dim=-1).mean()


def weighted_l2_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    point_weights: torch.Tensor,
    time_weights: torch.Tensor,
) -> torch.Tensor:
    """
    Weighted per-point L2 norm.
    pred, target: (B, T, N, 3)
    point_weights: (B, N)
    time_weights:  (T,)
    Returns: scalar (weighted mean, normalized so that uniform weights = l2_loss)
    """
    err = (pred - target).norm(dim=-1)                    # (B, T, N)
    w = point_weights.unsqueeze(1) * time_weights.view(1, -1, 1)  # (B, T, N)
    return (err * w).sum() / w.sum()


def eval_metric(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Per-sample metric (B,): mean over T and N of per-point L2 norm.
    pred, target: (B, T, N, 3)
    """
    return (pred - target).norm(dim=-1).mean(dim=(1, 2))


@torch.no_grad()
def compute_velocity_stats(loader, logger) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Estimate per-component velocity mean/std on the train split using both
    input and target frames.
    """
    logger.log("Computing per-component velocity stats on the train split...")
    total = torch.zeros(3, dtype=torch.float64)
    total_sq = torch.zeros(3, dtype=torch.float64)
    total_count = 0

    for batch in loader:
        vel = torch.cat([batch["velocity_in"], batch["velocity_out"]], dim=1).double()
        total += vel.sum(dim=(0, 1, 2))
        total_sq += vel.square().sum(dim=(0, 1, 2))
        total_count += vel.shape[0] * vel.shape[1] * vel.shape[2]

    mean = total / max(total_count, 1)
    var = total_sq / max(total_count, 1) - mean.square()
    std = var.clamp(min=1e-12).sqrt()
    logger.log(
        "Velocity stats: "
        f"mean={[round(x, 6) for x in mean.tolist()]} "
        f"std={[round(x, 6) for x in std.tolist()]}"
    )
    return mean.float(), std.float()


# ─── Logging ──────────────────────────────────────────────────────────────────

class Logger:
    def __init__(self, log_path: Path):
        self.log_path = log_path

    def log(self, msg: str):
        print(msg)
        with open(self.log_path, "a") as f:
            f.write(msg + "\n")


# ─── Train / val loops ────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, scheduler, scaler, device,
                grad_accum: int, clip_grad: float, use_amp: bool,
                logger: Logger, epoch: int) -> float:
    model.train()
    optimizer.zero_grad()

    total_loss = 0.0
    n_samples  = 0
    t0 = time.time()

    for step, batch in enumerate(loader):
        t_in   = batch["t"].to(device)
        pos    = batch["pos"].to(device)
        idcs   = batch["idcs_airfoil"]
        vel_in = batch["velocity_in"].to(device)
        vel_gt = batch["velocity_out"].to(device)

        with torch.autocast(device_type=device.type,
                            dtype=torch.float16,
                            enabled=use_amp and device.type == "cuda"):
            vel_pred = model(t_in, pos, idcs, vel_in)
            if hasattr(model, "get_training_loss_weights"):
                pw, tw = model.get_training_loss_weights(pos, idcs)
                loss = weighted_l2_loss(vel_pred, vel_gt, pw, tw)
            else:
                loss = l2_loss(vel_pred, vel_gt)
            if hasattr(model, "get_auxiliary_loss"):
                loss = loss + model.get_auxiliary_loss(batch, vel_pred)
            loss = loss / grad_accum

        # Skip batch if loss is NaN/Inf to prevent weight corruption
        if not torch.isfinite(loss):
            logger.log(f"  [epoch {epoch} | step {step + 1}] WARNING: non-finite loss={loss.item():.4f}, skipping batch")
            optimizer.zero_grad()
            continue

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        total_loss += loss.item() * grad_accum * len(batch["filename"])
        n_samples  += len(batch["filename"])

        if (step + 1) % grad_accum == 0:
            if clip_grad > 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()

        if (step + 1) % 20 == 0:
            elapsed = time.time() - t0
            logger.log(
                f"  [epoch {epoch} | step {step + 1}/{len(loader)}] "
                f"loss={total_loss / n_samples:.4f}  "
                f"lr={scheduler.get_last_lr()[0]:.2e}  "
                f"t={elapsed:.0f}s"
            )

    # Handle leftover gradient if dataset size % grad_accum != 0
    remaining = len(loader) % grad_accum
    if remaining != 0:
        if clip_grad > 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad()

    scheduler.step()
    return total_loss / max(n_samples, 1)


@torch.no_grad()
def validate(model, loader, device, use_amp: bool) -> tuple[float, float]:
    """Returns (mean_metric, std_metric) over all val samples."""
    model.eval()
    all_metrics = []

    for batch in loader:
        t_in   = batch["t"].to(device)
        pos    = batch["pos"].to(device)
        idcs   = batch["idcs_airfoil"]
        vel_in = batch["velocity_in"].to(device)
        vel_gt = batch["velocity_out"].to(device)

        with torch.autocast(device_type=device.type,
                            dtype=torch.float16,
                            enabled=use_amp and device.type == "cuda"):
            vel_pred = model(t_in, pos, idcs, vel_in)

        m = eval_metric(vel_pred, vel_gt)   # (B,)
        all_metrics.append(m.cpu())

    all_metrics = torch.cat(all_metrics)
    return all_metrics.mean().item(), all_metrics.std().item()


# ─── Checkpointing ────────────────────────────────────────────────────────────

def save_checkpoint(state: dict, path: Path):
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(path: str, model, optimizer, scheduler, scaler, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    start_epoch = ckpt.get("epoch", 0) + 1
    best_val    = ckpt.get("best_val", float("inf"))
    epochs_since_improvement = ckpt.get("epochs_since_improvement", 0)
    print(
        f"Resumed from {path}  "
        f"(epoch {ckpt.get('epoch', '?')}, best_val={best_val:.4f}, "
        f"epochs_since_improvement={epochs_since_improvement})"
    )
    return start_epoch, best_val, epochs_since_improvement


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    device = get_device(args.device)

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = Logger(run_dir / "train.log")
    logger.log(f"Run dir:  {run_dir.resolve()}")
    logger.log(f"Device:   {device}")
    logger.log(f"Args:     {vars(args)}")

    # ── Data ─────────────────────────────────────────────────────────────────
    loader_kwargs = dict(
        val_fraction=args.val_fraction,
        seed=args.seed,
        split_by=args.split_by,
        batch_size=1,
        num_workers=0,
    )
    if args.data_dir:
        loader_kwargs["data_dir"] = args.data_dir

    train_loader, val_loader = get_loaders(**loader_kwargs)

    # Optional cap for quick local smoke tests
    if args.max_samples:
        from torch.utils.data import Subset
        n_train = max(1, int(args.max_samples * 0.8))
        n_val   = max(1, args.max_samples - n_train)
        train_loader.dataset.files = train_loader.dataset.files[:n_train]
        val_loader.dataset.files   = val_loader.dataset.files[:n_val]
        logger.log(f"max-samples mode: using {n_train} train / {n_val} val files")

    logger.log(f"Train batches: {len(train_loader)}  Val batches: {len(val_loader)}")

    # ── Model ────────────────────────────────────────────────────────────────
    model, model_spec = build_model(args.model)
    logger.log(f"Model:    {model_spec['label']}")
    if not args.resume and hasattr(model, "vel_mean") and hasattr(model, "vel_std"):
        mean, std = compute_velocity_stats(train_loader, logger)
        model.vel_mean.copy_(mean)
        model.vel_std.copy_(std)
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.log(f"Parameters: {n_params:,}")

    use_amp = args.amp and device.type == "cuda"
    if use_amp and model_has_complex_params(model):
        use_amp = False
        logger.log(
            "AMP disabled automatically: model has complex-valued trainable "
            "parameters, which CUDA GradScaler does not support."
        )

    # ── Optimizer + schedule ─────────────────────────────────────────────────
    optimizer = AdamW(model.parameters(), lr=args.lr,
                      weight_decay=args.weight_decay)
    scheduler = make_scheduler(optimizer, args.warmup_epochs, args.epochs)
    scaler    = torch.cuda.amp.GradScaler() if use_amp else None

    # ── Resume ───────────────────────────────────────────────────────────────
    start_epoch = 0
    best_val    = float("inf")
    epochs_since_improvement = 0
    if args.resume:
        start_epoch, best_val, epochs_since_improvement = load_checkpoint(
            args.resume, model, optimizer, scheduler, scaler, device
        )

    if start_epoch == 0:
        init_ckpt = {
            "epoch": -1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val": best_val,
            "epochs_since_improvement": epochs_since_improvement,
            "val_mean": None,
        }
        if scaler is not None:
            init_ckpt["scaler"] = scaler.state_dict()
        save_checkpoint(init_ckpt, run_dir / "ckpt_last.pt")
        save_checkpoint(init_ckpt, run_dir / f"ckpt_last_seed{args.seed}.pt")
        logger.log("  ↳ Saved init checkpoint to ckpt_last.pt")

    # ── Training loop ────────────────────────────────────────────────────────
    weights_dst = model_spec["weights_dst"]
    weights_seed_dst = weights_dst.with_name(
        f"{weights_dst.stem}_seed{args.seed}{weights_dst.suffix}"
    )
    ckpt_last_seed = run_dir / f"ckpt_last_seed{args.seed}.pt"
    ckpt_best_seed = run_dir / f"ckpt_best_seed{args.seed}.pt"

    for epoch in range(start_epoch, args.epochs):
        t_epoch = time.time()

        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, scaler,
            device, args.grad_accum, args.clip_grad, use_amp, logger, epoch
        )

        val_mean, val_std = validate(model, val_loader, device, use_amp)

        elapsed = time.time() - t_epoch
        logger.log(
            f"Epoch {epoch:3d}/{args.epochs - 1} | "
            f"train_loss={train_loss:.4f} | "
            f"val_L2={val_mean:.4f} ± {val_std:.4f} | "
            f"lr={scheduler.get_last_lr()[0]:.2e} | "
            f"{elapsed:.0f}s"
        )

        # ── Checkpoint ───────────────────────────────────────────────────────
        is_best = val_mean < best_val
        if is_best:
            best_val = val_mean
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1

        ckpt = {
            "epoch":     epoch,
            "model":     model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_val":  best_val,
            "val_mean":  val_mean,
            "seed":      args.seed,
            "model_name": args.model,
            "epochs_since_improvement": epochs_since_improvement,
        }
        if scaler is not None:
            ckpt["scaler"] = scaler.state_dict()

        save_checkpoint(ckpt, run_dir / "ckpt_last.pt")
        save_checkpoint(ckpt, ckpt_last_seed)

        if is_best:
            save_checkpoint(ckpt, run_dir / "ckpt_best.pt")
            save_checkpoint(ckpt, ckpt_best_seed)
            torch.save(model.state_dict(), weights_seed_dst)
            logger.log(
                f"  ↳ New best val={best_val:.4f} — saved to "
                f"{weights_seed_dst} and {ckpt_best_seed.name}"
            )

        if args.early_stop_patience > 0 and epochs_since_improvement >= args.early_stop_patience:
            logger.log(
                f"  ↳ Early stopping: no val improvement for "
                f"{epochs_since_improvement} epoch(s) "
                f"(patience={args.early_stop_patience})"
            )
            break

    logger.log(f"\nTraining complete. Best val L2: {best_val:.4f}")
    logger.log(f"Weights saved to: {weights_seed_dst}")


if __name__ == "__main__":
    main()
