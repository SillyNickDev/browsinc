"""
BrowSync — Training pipeline.

Data flow:
  Raw session .jsonl files (each line = one BrowFrame JSON)
    -> BrowSequenceDataset (sliding window, normalisation)
      -> BrowSyncGRU trained with MSE + temporal smoothness + residual anchor
        -> ONNX export

Sessions carry a `label_source` that determines their loss weight:
  quest_pro  1.00  hardware ground truth
  synthetic  0.50  procedural ground truth (independent of the rule estimator)
  rule       0.05  pseudo-label from RuleBasedEstimator

That last weight matters. A frame labelled by RuleBasedEstimator has
`target == rule_baseline` by construction, so the loss it induces is minimised
by a residual of exactly zero. Weighting those frames like real data trains the
model to predict nothing. They are kept at a small weight on purpose, as an
anchor that says "stay near the baseline where you have no better information".
"""

import argparse
import copy
import json
import os
import platform
import random
import shutil
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Optional, Tuple
from dataclasses import dataclass, field

from data.schema import (
    BrowFrame, NormStats,
    NUM_INPUTS, NUM_BROW_OUTPUTS, SEQUENCE_LENGTH, BROW_OUTPUTS,
    LABEL_SOURCE_RULE, LABEL_SOURCE_WEIGHTS,
)
from models.gru_model import BrowSyncGRU, export_to_onnx
from inference.rules import RuleBasedEstimator


def _force_utf8_stdout():
    """
    Make stdout/stderr UTF-8 tolerant.

    torch.onnx.export prints a U+2705 check mark on success. On a stock Windows
    console stdout is cp1252, which cannot encode it, so the export raised
    UnicodeEncodeError *after* training finished — a full training run would
    complete and then die without ever writing models/browsync.onnx.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


_force_utf8_stdout()


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class BrowSequenceDataset(Dataset):
    """
    Loads .jsonl session files and serves sliding-window sequences.

    Frames are stored once per session as contiguous normalised arrays, and
    windows are sliced on demand. The previous version materialised every
    window independently, duplicating each frame SEQUENCE_LENGTH times — a 30x
    memory blow-up (~340 MB for 60 sessions instead of ~34 MB). Slicing also
    makes the temporally-adjacent window available for free, which is what the
    smoothness loss needs.

    Each item is a (seq_len + 1)-frame block. The last two windows within it
    are consecutive in time, so the model can be asked to produce two
    predictions one frame apart.
    """

    def __init__(
        self,
        session_paths: List[Path],
        norm_stats: NormStats,
        sequence_length: int = SEQUENCE_LENGTH,
        stride: int = 3,                    # step between windows (stride=3 at 90fps -> 30fps effective)
        augment: bool = True,
    ):
        self.seq_len = sequence_length
        self.augment = augment

        self.sess_x:      List[np.ndarray] = []   # (T, F) normalised
        self.sess_y:      List[np.ndarray] = []   # (T, 8) targets
        self.sess_rule:   List[np.ndarray] = []   # (T, 8) rule baseline
        self.sess_weight: List[float]      = []
        self.index: List[Tuple[int, int]]  = []   # (session_idx, window_start)

        self.source_counts: dict = {}

        # Deterministic: no procedural noise, and reset between sessions. The
        # estimator carries a time-accumulating noise phase; with noise on, two
        # calls on the same frame disagree, so `target - rule` became a random
        # +/-0.025 jitter that was the only thing left in the residual objective.
        rule_estimator = RuleBasedEstimator(deterministic=True)

        n = len(session_paths)
        for i, path in enumerate(session_paths, 1):
            print(f"  Loading {i}/{n}: {path.name}          ", end="\r")
            rule_estimator.reset()

            frames = self._load_session(path, rule_estimator)
            if len(frames) < sequence_length + 2:
                continue

            src = frames[0].label_source
            self.source_counts[src] = self.source_counts.get(src, 0) + len(frames)

            x    = np.stack([f.inputs for f in frames])
            y    = np.stack([f.targets for f in frames]).astype(np.float32)
            rule = np.stack([
                rule_estimator.estimate_baseline(f) for f in frames
            ]).astype(np.float32)

            sess_idx = len(self.sess_x)
            self.sess_x.append(norm_stats.normalise(x).astype(np.float32))
            self.sess_y.append(y)
            self.sess_rule.append(rule)
            self.sess_weight.append(frames[0].loss_weight)

            # A block spans seq_len + 1 frames so it yields two consecutive windows.
            last_start = len(frames) - sequence_length - 1
            for start in range(0, last_start, stride):
                self.index.append((sess_idx, start))

        print()  # clear progress line

    def _load_session(self, path: Path, rule_est: RuleBasedEstimator) -> List[BrowFrame]:
        frames = []
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                frame = BrowFrame.from_dict(json.loads(line))
                if not frame.has_labels:
                    # No ground truth available: fall back to the rule baseline
                    # and mark it, so the loss weight reflects that these
                    # targets carry no information the baseline lacks.
                    frame.targets = rule_est.estimate_baseline(frame)
                    frame.label_source = LABEL_SOURCE_RULE
                frames.append(frame)
        return frames

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int):
        sess_idx, start = self.index[idx]
        L = self.seq_len

        block = self.sess_x[sess_idx][start: start + L + 1]   # (L+1, F)
        if self.augment:
            block = self._augment(block)

        prev_win = block[:-1]    # window ending at start + L - 1
        cur_win  = block[1:]     # window ending at start + L

        end = start + L
        return (
            torch.from_numpy(np.ascontiguousarray(cur_win)),
            torch.from_numpy(np.ascontiguousarray(prev_win)),
            torch.from_numpy(self.sess_y[sess_idx][end]),
            torch.from_numpy(self.sess_rule[sess_idx][end]),
            torch.from_numpy(self.sess_rule[sess_idx][end - 1]),
            torch.tensor(self.sess_weight[sess_idx], dtype=torch.float32),
        )

    def _augment(self, x: np.ndarray) -> np.ndarray:
        """
        Augmentation for generalisation across users and headset fits.

        Applied to the whole block at once so both windows in a pair get the
        SAME transformation — otherwise the smoothness loss would be dominated
        by augmentation differences rather than by real temporal change.

        The temporal-shift augmentation was removed: it reordered frames within
        the block and destroyed the consecutive relationship the pair relies on.
        """
        x = x.copy()

        # Sensor noise. Independent per frame on purpose — combined with the
        # smoothness term this teaches the model to not chase per-frame jitter.
        if random.random() < 0.7:
            x += np.random.normal(0, 0.02, x.shape).astype(np.float32)

        # Per-feature gain/offset — simulates a different tracker calibration
        # or headset fit than the one the session was recorded with.
        if random.random() < 0.5:
            gain   = np.random.normal(1.0, 0.05, (1, x.shape[1])).astype(np.float32)
            offset = np.random.normal(0.0, 0.05, (1, x.shape[1])).astype(np.float32)
            x = x * gain + offset

        # Feature dropout — simulates a source going away mid-session. 0.0 in
        # z-space is the training mean, i.e. "no information".
        if random.random() < 0.3:
            drop_feat = random.randint(0, x.shape[1] - 1)
            x[:, drop_feat] = 0.0

        return x


# ---------------------------------------------------------------------------
# Loss function
# ---------------------------------------------------------------------------

class BrowSyncLoss(nn.Module):
    """
    Combined loss for brow AU prediction.

    Components:
      1. MSE of (rule + scale*residual) against the target, weighted per output
         and per sample.
      2. Temporal smoothness across two genuinely consecutive predictions.
         The previous implementation diffed adjacent samples within a SHUFFLED
         batch, which have no temporal relationship at all — that term was a
         variance penalty pulling every prediction toward the batch mean, i.e.
         it actively suppressed expressiveness.
      3. Residual anchor: an L2 penalty on the residual itself. This is the
         stability knob. It keeps the model near the rule baseline unless the
         data gives it a reason to deviate, so out-of-distribution inputs
         degrade toward the (safe, deterministic) baseline instead of producing
         large unconstrained corrections.
    """

    def __init__(
        self,
        smoothness_weight: float = 0.1,
        raise_error_weight: float = 1.3,   # BrowInnerUp, BrowOuterUp outputs weighted higher
        residual_anchor_weight: float = 0.02,
    ):
        super().__init__()
        self.smoothness_weight = smoothness_weight
        self.residual_anchor_weight = residual_anchor_weight

        from data.schema import OUTPUT_INDEX
        weights = torch.ones(NUM_BROW_OUTPUTS)
        for name in ["BrowInnerUpLeft", "BrowInnerUpRight", "BrowOuterUpLeft", "BrowOuterUpRight"]:
            weights[OUTPUT_INDEX[name]] = raise_error_weight
        self.register_buffer("output_weights", weights)

    def forward(
        self,
        pred: torch.Tensor,            # (batch, 8) residual for the current window
        pred_prev: torch.Tensor,       # (batch, 8) residual one frame earlier
        rule: torch.Tensor,            # (batch, 8) rule base, current
        rule_prev: torch.Tensor,       # (batch, 8) rule base, one frame earlier
        target: torch.Tensor,          # (batch, 8) ground truth
        sample_weights: torch.Tensor,  # (batch,)
        residual_scale: float = 0.4,
    ) -> Tuple[torch.Tensor, dict]:

        combined      = torch.clamp(rule      + pred      * residual_scale, 0.0, 1.0)
        combined_prev = torch.clamp(rule_prev + pred_prev * residual_scale, 0.0, 1.0)

        sq_err          = (combined - target) ** 2
        weighted_err    = sq_err * self.output_weights
        sample_weighted = weighted_err.mean(dim=1) * sample_weights
        denom           = sample_weights.mean().clamp_min(1e-6)
        mse_loss        = sample_weighted.mean() / denom

        # Real temporal smoothness: same session, one frame apart.
        smooth_loss = ((combined - combined_prev) ** 2).mean()

        anchor_loss = (pred ** 2).mean()

        total = (
            mse_loss
            + self.smoothness_weight * smooth_loss
            + self.residual_anchor_weight * anchor_loss
        )

        return total, {
            "mse":        mse_loss.item(),
            "smoothness": smooth_loss.item(),
            "anchor":     anchor_loss.item(),
            "total":      total.item(),
        }


# ---------------------------------------------------------------------------
# Weight EMA
# ---------------------------------------------------------------------------

class WeightEMA:
    """
    Exponential moving average of model weights.

    The averaged weights sit in a flatter region of the loss surface than the
    final SGD iterate, which produces visibly less frame-to-frame twitch at
    inference for no runtime cost. Evaluation and export both use the EMA copy.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.step = 0
        self.shadow = {
            k: v.detach().clone().float()
            for k, v in model.state_dict().items()
            if v.dtype.is_floating_point
        }

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.step += 1
        # Warmup. A fixed decay of 0.999 has a ~1000-step time constant, but a
        # short run over a small dataset is only a few hundred steps total, so
        # the average stayed pinned near the (zeroed) initialisation and the
        # exported model was barely trained. Ramping the decay in makes the EMA
        # track closely at first and smooth more as training settles.
        d = min(self.decay, (1.0 + self.step) / (10.0 + self.step))
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    def state_dict(self, model: nn.Module) -> dict:
        out = copy.deepcopy(model.state_dict())
        for k in out:
            if k in self.shadow:
                out[k] = self.shadow[k].clone().to(out[k].dtype)
        return out


# ---------------------------------------------------------------------------
# Training config
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    # Data
    train_session_dir: Path = Path("data/sessions/train")
    val_session_dir:   Path = Path("data/sessions/val")
    # Extra directories globbed alongside train/. `donated/` holds opt-in user
    # contributions, which were previously written to disk and then never read
    # by anything — the donation feature produced data no training run used.
    extra_train_dirs: List[Path] = field(
        default_factory=lambda: [Path("data/sessions/donated")]
    )
    output_dir:        Path = Path("models/checkpoints")
    onnx_output:       Path = Path("models/browsync.onnx")

    # Model
    hidden_size:    int   = 64
    num_layers:     int   = 2
    dropout:        float = 0.2
    residual_scale: float = 0.4

    # Training
    epochs:               int   = 60
    batch_size:           int   = 256      # larger batches reduce Python/DataLoader overhead
    learning_rate:        float = 3e-4
    weight_decay:         float = 1e-4
    lr_patience:          int   = 8        # ReduceLROnPlateau patience
    early_stop_patience:  int   = 15
    grad_clip:            float = 1.0
    ema_decay:            float = 0.999

    # Loss
    smoothness_weight:      float = 0.1
    raise_error_weight:     float = 1.3
    residual_anchor_weight: float = 0.02

    # Device / performance
    device:      str            = "auto"  # auto | cpu | cuda | cuda:0 | mps
    use_amp:     Optional[bool] = None    # None = off by default; True = force on
    num_workers: int            = 0       # 0 = main-process; fastest on Windows for in-memory data

    # Misc
    seed: int = 42


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------

def select_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


# ---------------------------------------------------------------------------
# Norm stats computation
# ---------------------------------------------------------------------------

def compute_norm_stats(session_paths: List[Path]) -> NormStats:
    """Compute per-feature mean and std from all training sessions."""
    all_inputs = []
    for path in session_paths:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    frame = BrowFrame.from_dict(json.loads(line))
                    all_inputs.append(frame.inputs)

    if not all_inputs:
        print("[BrowSync] WARNING: No training data found, using identity norm stats")
        return NormStats.identity()

    data = np.stack(all_inputs)   # (N, NUM_INPUTS)
    mean = data.mean(axis=0).astype(np.float32)
    std  = data.std(axis=0).astype(np.float32)
    std  = np.where(std < 1e-6, 1.0, std)   # avoid division by zero for constant features
    return NormStats(mean=mean, std=std)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate(model, loader, device, residual_scale, use_amp) -> dict:
    """
    Report MAE for the model AND for the rule baseline alone.

    The baseline comparison is the metric that matters: if the model does not
    beat the rules on real-labelled frames, shipping it makes brows worse, and
    no amount of loss-curve watching will tell you that. Frames whose targets
    came from the rule estimator are excluded — their rule MAE is 0 by
    construction and would drown out the comparison.
    """
    model.eval()
    abs_err_model, abs_err_rule, resid_abs, n = None, None, None, 0

    for cur, prev, y, rule, rule_prev, w in loader:
        cur, y, rule, w = (t.to(device, non_blocking=True) for t in (cur, y, rule, w))

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            pred = model(cur)

        pred     = pred.float()
        combined = torch.clamp(rule + pred * residual_scale, 0.0, 1.0)

        # Real-label mask: rule-labelled frames carry weight LABEL_SOURCE_WEIGHTS["rule"]
        mask = (w > LABEL_SOURCE_WEIGHTS[LABEL_SOURCE_RULE] + 1e-6)
        if mask.any():
            m  = mask.unsqueeze(1)
            em = ((combined - y).abs() * m).sum(dim=0)
            er = ((rule     - y).abs() * m).sum(dim=0)
            ra = (pred.abs() * m).sum(dim=0)
            abs_err_model = em if abs_err_model is None else abs_err_model + em
            abs_err_rule  = er if abs_err_rule  is None else abs_err_rule  + er
            resid_abs     = ra if resid_abs     is None else resid_abs     + ra
            n += int(mask.sum().item())

    if n == 0:
        return {"n": 0}

    return {
        "n":            n,
        "mae_model":    (abs_err_model / n).cpu().numpy(),
        "mae_rule":     (abs_err_rule  / n).cpu().numpy(),
        "resid_abs":    (resid_abs     / n).cpu().numpy(),
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(config: TrainConfig):
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)

    n_threads = os.cpu_count() or 4
    torch.set_num_threads(n_threads)
    torch.set_num_interop_threads(max(1, n_threads // 2))

    config.output_dir.mkdir(parents=True, exist_ok=True)

    device = select_device(config.device)

    if device.type == "cuda":
        idx    = device.index if device.index is not None else 0
        name   = torch.cuda.get_device_name(idx)
        mem_gb = torch.cuda.get_device_properties(idx).total_memory / 1e9
        print(f"[BrowSync] Training on {device} ({name}, {mem_gb:.1f} GB)")
    elif device.type == "mps":
        print(f"[BrowSync] Training on {device} (Apple Silicon)")
    else:
        print(f"[BrowSync] Training on {device} ({n_threads} threads)")

    # AMP: only use if explicitly requested — this model is too small for fp16 matmul speedup
    use_amp = bool(config.use_amp)
    if use_amp and device.type != "cuda":
        print("[BrowSync] AMP requested but device is not CUDA — disabling")
        use_amp = False
    if use_amp:
        print("[BrowSync] AMP enabled (float16 mixed precision)")

    # Collect session files
    train_paths = list(config.train_session_dir.glob("*.jsonl"))
    val_paths   = list(config.val_session_dir.glob("*.jsonl"))

    for extra in config.extra_train_dirs:
        if not extra.exists():
            continue
        found = sorted(extra.glob("*.jsonl"))
        if found:
            print(f"[BrowSync] + {len(found)} session(s) from {extra}")
            train_paths.extend(found)

    print(f"[BrowSync] Sessions: {len(train_paths)} train, {len(val_paths)} val")

    if not train_paths:
        print("[BrowSync] No training data found. Run data collection first.")
        return

    # Compute normalisation stats from training data only
    norm_stats = compute_norm_stats(train_paths)
    norm_path  = config.output_dir / "norm_stats.json"
    with open(norm_path, "w") as f:
        json.dump(norm_stats.to_dict(), f)
    print(f"[BrowSync] Norm stats saved -> {norm_path}")

    print("[BrowSync] Building dataset (pre-normalising sessions)...")
    train_ds = BrowSequenceDataset(train_paths, norm_stats, augment=True)
    val_ds   = BrowSequenceDataset(val_paths,   norm_stats, augment=False)
    print(f"[BrowSync] Sequences: {len(train_ds)} train, {len(val_ds)} val")

    for src, count in sorted(train_ds.source_counts.items()):
        print(f"[BrowSync]   label_source={src:<10} {count:>9,} frames  "
              f"(loss weight {LABEL_SOURCE_WEIGHTS.get(src, 0):.2f})")

    if len(train_ds) == 0:
        print("[BrowSync] No valid training sequences (sessions too short or empty).")
        return

    if train_ds.source_counts.get(LABEL_SOURCE_RULE, 0) == sum(train_ds.source_counts.values()):
        print()
        print("[BrowSync] WARNING: every training frame is rule-pseudo-labelled.")
        print("[BrowSync] target == rule baseline, so the best possible residual is")
        print("[BrowSync] zero and this run cannot learn anything useful. Generate")
        print("[BrowSync] synthetic data or record Quest Pro sessions first.")
        print()

    pin = device.type == "cuda"
    # Uniform sampling; label provenance is handled by the loss weight rather
    # than by the sampler, so it is applied exactly once.
    train_loader = DataLoader(
        train_ds,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=pin,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=pin,
    )

    # Model
    model = BrowSyncGRU(
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)
    print(f"[BrowSync] Model parameters: {model.count_parameters():,}")

    # torch.compile — Inductor on CPU needs MSVC; CUDA Inductor works out-of-the-box
    if device.type == "cuda":
        try:
            model = torch.compile(model, mode="reduce-overhead")
            print("[BrowSync] torch.compile enabled (reduce-overhead)")
        except Exception as e:
            print(f"[BrowSync] torch.compile unavailable ({e}), running eager")
    elif device.type == "cpu":
        _can_compile = not (platform.system() == "Windows" and shutil.which("cl") is None)
        if _can_compile:
            try:
                model = torch.compile(model, mode="reduce-overhead")
                print("[BrowSync] torch.compile enabled (reduce-overhead)")
            except Exception as e:
                print(f"[BrowSync] torch.compile unavailable ({e}), running eager")
        else:
            print("[BrowSync] torch.compile skipped (MSVC cl.exe not found - install Visual Studio Build Tools to enable)")

    criterion = BrowSyncLoss(
        smoothness_weight=config.smoothness_weight,
        raise_error_weight=config.raise_error_weight,
        residual_anchor_weight=config.residual_anchor_weight,
    ).to(device)

    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, patience=config.lr_patience, factor=0.5
    )

    scaler = torch.amp.GradScaler() if use_amp else None
    ema    = WeightEMA(model, decay=config.ema_decay)

    best_val_loss    = float("inf")
    patience_counter = 0

    for epoch in range(config.epochs):
        # -- Train -----------------------------------------------------------
        model.train()
        train_losses = []

        for cur, prev, y, rule, rule_prev, w in train_loader:
            cur       = cur.to(device, non_blocking=True)
            prev      = prev.to(device, non_blocking=True)
            y         = y.to(device, non_blocking=True)
            rule      = rule.to(device, non_blocking=True)
            rule_prev = rule_prev.to(device, non_blocking=True)
            w         = w.to(device, non_blocking=True)

            optimiser.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                # Both windows go through in one batched call.
                both = torch.cat([cur, prev], dim=0)
                out  = model(both)
                pred, pred_prev = out[: cur.shape[0]], out[cur.shape[0]:]
                loss, info = criterion(
                    pred, pred_prev, rule, rule_prev, y, w, config.residual_scale
                )

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimiser)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                scaler.step(optimiser)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimiser.step()

            ema.update(model)
            train_losses.append(info["total"])

        # -- Validate (on the EMA weights) ------------------------------------
        eval_model = BrowSyncGRU(
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout,
        ).to(device)
        eval_model.load_state_dict(
            {k.removeprefix("_orig_mod."): v for k, v in ema.state_dict(model).items()}
        )

        val_losses = []
        eval_model.eval()
        with torch.no_grad():
            for cur, prev, y, rule, rule_prev, w in val_loader:
                cur       = cur.to(device, non_blocking=True)
                prev      = prev.to(device, non_blocking=True)
                y         = y.to(device, non_blocking=True)
                rule      = rule.to(device, non_blocking=True)
                rule_prev = rule_prev.to(device, non_blocking=True)
                w         = w.to(device, non_blocking=True)

                both = torch.cat([cur, prev], dim=0)
                out  = eval_model(both)
                pred, pred_prev = out[: cur.shape[0]], out[cur.shape[0]:]
                _, info = criterion(
                    pred, pred_prev, rule, rule_prev, y, w, config.residual_scale
                )
                val_losses.append(info["total"])

        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        val_loss   = float(np.mean(val_losses)) if val_losses else train_loss
        scheduler.step(val_loss)

        metrics = evaluate(eval_model, val_loader, device, config.residual_scale, False)

        line = (
            f"[BrowSync] Epoch {epoch+1:3d}/{config.epochs} | "
            f"Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
            f"LR: {optimiser.param_groups[0]['lr']:.2e}"
        )
        if metrics.get("n", 0) > 0:
            mm, mr = metrics["mae_model"].mean(), metrics["mae_rule"].mean()
            gain = (mr - mm) / mr * 100 if mr > 1e-9 else 0.0
            line += (
                f" | MAE {mm:.4f} vs rules {mr:.4f} "
                f"({gain:+.1f}%) | |res| {metrics['resid_abs'].mean():.3f}"
            )
        print(line)

        # Checkpoint
        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            patience_counter = 0
            torch.save(
                {
                    "epoch":        epoch,
                    "model_state":  ema.state_dict(model),
                    "val_loss":     val_loss,
                    "norm_stats":   norm_stats.to_dict(),
                    "config":       {k: str(v) for k, v in config.__dict__.items()},
                },
                config.output_dir / "best_model.pt",
            )
            print(f"[BrowSync]   OK New best model saved (val={val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config.early_stop_patience:
                print(f"[BrowSync] Early stopping at epoch {epoch+1}")
                break

    # -- Export best model to ONNX -------------------------------------------
    # Always export on CPU regardless of training device
    checkpoint = torch.load(config.output_dir / "best_model.pt", map_location="cpu", weights_only=False)
    raw_model  = BrowSyncGRU(
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        dropout=config.dropout,
    )
    state_dict = checkpoint["model_state"]
    # torch.compile wraps the model; state_dict keys get an '_orig_mod.' prefix.
    # Strip it so we can load into the plain BrowSyncGRU for ONNX export.
    state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
    raw_model.load_state_dict(state_dict)
    export_to_onnx(
        raw_model, norm_stats, config.onnx_output,
        residual_scale=config.residual_scale,
    )

    # -- Final report ---------------------------------------------------------
    final = evaluate(
        raw_model.to(device), val_loader, device, config.residual_scale, False
    )
    print(f"[BrowSync] Training complete. Best val loss: {best_val_loss:.4f}")
    if final.get("n", 0) > 0:
        print(f"[BrowSync] Validation on {final['n']:,} real-labelled frames:")
        print(f"[BrowSync]   {'AU':<20} {'model':>8} {'rules':>8} {'gain':>8}")
        for i, name in enumerate(BROW_OUTPUTS):
            mm, mr = final["mae_model"][i], final["mae_rule"][i]
            gain = (mr - mm) / mr * 100 if mr > 1e-9 else 0.0
            print(f"[BrowSync]   {name:<20} {mm:8.4f} {mr:8.4f} {gain:+7.1f}%")
        mm, mr = final["mae_model"].mean(), final["mae_rule"].mean()
        gain = (mr - mm) / mr * 100 if mr > 1e-9 else 0.0
        print(f"[BrowSync]   {'OVERALL':<20} {mm:8.4f} {mr:8.4f} {gain:+7.1f}%")
        if gain <= 0:
            print("[BrowSync] WARNING: the model does not beat the rule baseline. "
                  "Serving it would make brows worse — keep running rules_only.")
    else:
        print("[BrowSync] No real-labelled validation frames — cannot verify the "
              "model improves on the rule baseline.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train BrowSync GRU model")
    parser.add_argument(
        "--device", default="auto",
        help="Training device: auto, cpu, cuda, cuda:0, mps  (default: auto)"
    )
    parser.add_argument("--epochs",     type=int,   default=None, help="Override epoch count")
    parser.add_argument("--batch-size", type=int,   default=None, dest="batch_size")
    parser.add_argument("--workers",    type=int,   default=None, help="DataLoader num_workers (default: 0)")
    parser.add_argument(
        "--amp", action="store_true",
        help="Enable AMP (float16 mixed precision). Only useful on CUDA with large batches."
    )
    parser.add_argument(
        "--residual-anchor", type=float, default=None, dest="residual_anchor",
        help="L2 penalty on the residual. Higher = stays closer to the rule "
             "baseline and is more stable on unfamiliar input (default 0.02)."
    )
    args = parser.parse_args()

    cfg = TrainConfig()
    cfg.device = args.device
    if args.epochs          is not None: cfg.epochs                 = args.epochs
    if args.batch_size      is not None: cfg.batch_size             = args.batch_size
    if args.workers         is not None: cfg.num_workers            = args.workers
    if args.residual_anchor is not None: cfg.residual_anchor_weight = args.residual_anchor
    if args.amp:                         cfg.use_amp                = True

    train(cfg)
