"""
train.py — VAE training script.

Pure VAE training — no text conditioning.
Goal: learn a clean, well-structured latent space that the diffusion model
will later use for text-conditioned image generation.

Loss: L1 + LPIPS perceptual + KL (annealed) + GAN (U-Net discriminator, starts late)
An EMA copy of the weights is kept; it is used for validation and inference.

Note: LPIPS uses a pretrained VGG network. For a strictly from-scratch run,
pass --lpips_weight=0.

Usage:
    python train.py
    python train.py --init_from=resume
    python train.py --batch_size=16          # if the GPU runs out of memory
"""

import os
import sys
import time
import math
import random
import copy
import logging
import numpy as np
from contextlib import nullcontext
from ast import literal_eval

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

from model import (VAE, VAEConfig, vae_loss, UNetDiscriminator,
                   discriminator_hinge_loss, generator_hinge_loss)


# ========== Logging ==========

def get_logger(name, log_dir=None):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(log_dir, f'{name}.log'))
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ========== Training parameters ==========

# Paths
out_dir = 'out'
data_dir = 'data/cc3m'
log_dir = 'logs'
run_name = 'vae'

# Training
init_from = 'scratch'           # 'scratch' or 'resume'
max_iters = 100000
eval_interval = 1000
log_interval = 10
eval_iters = 50
always_save_checkpoint = True

# Model
image_size = 128
latent_channels = 4
latent_size = 16
base_channels = 128
channel_mults = (1, 2, 4)
n_res_blocks = 2
dropout = 0.0
mid_attention = True
residual_shortcut = True

# EMA
ema_decay = 0.999

# Perceptual loss (0 disables it)
lpips_weight = 1.0

# GAN loss (0 disables it)
gan_weight = 0.1
gan_start = 40000               # Train on reconstruction alone until then
disc_channels = 64
disc_learning_rate = 1e-4

# Optimizer
batch_size = 32
learning_rate = 1e-4
weight_decay = 1e-2
beta1 = 0.9
beta2 = 0.999
grad_clip = 1.0

# LR schedule
lr_decay = True
lr_warmup_iters = 2000
lr_decay_iters = 100000
min_lr = 1e-5

# KL annealing — ramp from 0 → kl_weight_target over kl_anneal_iters
# Start at 0 so model first learns pure reconstruction, then regularizes latent
kl_weight_start = 0.0
kl_weight_target = 1e-3
kl_anneal_start = 10000         # Start annealing KL after this many iters
kl_anneal_iters = 50000         # Ramp up over this many iters

# Loss
recon_loss_type = 'l1'

# Hardware
device = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float32'

# ========== Parse command line ==========

for arg in sys.argv[1:]:
    if '=' not in arg:
        assert not arg.startswith('--')
        with open(arg) as f:
            exec(f.read())
    else:
        assert arg.startswith('--')
        key, val = arg.split('=', 1)
        key = key[2:]
        if key in globals():
            try:
                attempt = literal_eval(val)
            except (SyntaxError, ValueError):
                attempt = val
            if type(globals()[key]) is float and type(attempt) is int:
                attempt = float(attempt)
            assert type(attempt) == type(globals()[key]), f"Wrong type for {key}"
            print(f"Overriding: {key} = {attempt}")
            globals()[key] = attempt
        else:
            raise ValueError(f"Unknown config key: {key}")

logger = get_logger(run_name, log_dir)
set_seed(42)


# ========== Data loading ==========

def load_webdataset(data_dir, split='train', image_size=128, batch_size=32):
    try:
        import webdataset as wds
        import json
        from torchvision import transforms
    except ImportError:
        logger.error("Install: pip install webdataset torchvision")
        sys.exit(1)

    manifest_path = os.path.join(data_dir, 'manifests', f'{split}.json')
    if not os.path.exists(manifest_path):
        logger.error(f"Manifest not found: {manifest_path}. Run prepare.py first.")
        sys.exit(1)

    with open(manifest_path) as f:
        shards = json.load(f)

    logger.info(f"Loading {split} set: {len(shards)} shards")

    transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),        # augmentation for train
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # → [-1, 1]
    ]) if split == 'train' else transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    def preprocess(sample):
        image = sample.get('jpg') or sample.get('png') or sample.get('jpeg')
        if image is None:
            return None
        try:
            return (transform(image.convert('RGB')),)   # tuple → batched into one tensor
        except Exception:
            return None

    dataset = (
        wds.WebDataset(shards, resampled=(split == 'train'))
        .decode('pil')
        .map(preprocess)
        .select(lambda x: x is not None)
        .batched(batch_size, partial=False)
    )

    return dataset


# ========== Schedules ==========

def get_lr(it):
    if it < lr_warmup_iters:
        return learning_rate * it / max(lr_warmup_iters, 1)
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - lr_warmup_iters) / (lr_decay_iters - lr_warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def get_kl_weight(it):
    if it < kl_anneal_start:
        return 0.0
    progress = min(1.0, (it - kl_anneal_start) / kl_anneal_iters)
    return kl_weight_start + progress * (kl_weight_target - kl_weight_start)


# ========== Plotting ==========

def save_recon_grid(ema_model, vis_images, device, out_dir, iter_num, ctx):
    images = vis_images[:8].to(device)
    with torch.no_grad(), ctx:
        recon, _, _ = model(images)

    images_dn = (images.clamp(-1, 1) + 1) / 2
    recon_dn = (recon.clamp(-1, 1) + 1) / 2

    # Interleave: original, recon, original, recon...
    interleaved = torch.stack([images_dn, recon_dn], dim=1).view(
        -1, 3, image_size, image_size
    )
    grid = make_grid(interleaved.cpu(), nrow=4, padding=2)
    grid_np = grid.permute(1, 2, 0).numpy()

    plot_dir = os.path.join(out_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)

    plt.figure(figsize=(16, 8))
    plt.imshow(grid_np)
    plt.title(f'Iter {iter_num} — Left col: Original | Right col: Reconstructed')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f'recon_{iter_num:07d}.png'), dpi=100)
    plt.close()


def plot_losses(train_losses, val_losses, recon_losses, kl_losses, iter_nums, out_dir):
    plot_dir = os.path.join(out_dir, 'plots')
    os.makedirs(plot_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(iter_nums, train_losses, label='Train')
    axes[0].plot(iter_nums, val_losses, label='Val')
    axes[0].set_title('Total Loss')
    axes[0].set_xlabel('Iter')
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(iter_nums, recon_losses, color='blue')
    axes[1].set_title('Reconstruction Loss (L1)')
    axes[1].set_xlabel('Iter')
    axes[1].grid(True)

    axes[2].plot(iter_nums, kl_losses, color='orange')
    axes[2].set_title('KL Divergence')
    axes[2].set_xlabel('Iter')
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, 'losses.png'), dpi=100)
    plt.close()


# ========== Evaluation ==========

@torch.no_grad()
def evaluate(model, val_dataset, device, ctx, kl_w):
    model.eval()
    total_loss = recon_total = kl_total = lpips_total = 0.0
    count = 0

    for i, batch in enumerate(val_dataset):
        if i >= eval_iters:
            break
        images = batch.to(device) if isinstance(batch, torch.Tensor) else batch[0].to(device)

        with ctx:
            recon, mu, logvar = model(images)
            loss, recon_l, kl = vae_loss(recon, images, mu, logvar,
                                          kl_weight=kl_w,
                                          loss_type=recon_loss_type)
            if perceptual is not None:
                p_loss = perceptual(recon, images).mean()
                loss = loss + lpips_weight * p_loss
                lpips_total += p_loss.item()

        total_loss += loss.item()
        recon_total += recon_l.item()
        kl_total += kl.item()
        count += 1

    if count == 0:
        return 0.0, 0.0, 0.0, 0.0
    return (total_loss / count, recon_total / count, kl_total / count,
            lpips_total / count)


# ========== Build model ==========

logger.info("=" * 60)
logger.info("  VAE Training")
logger.info("=" * 60)

os.makedirs(out_dir, exist_ok=True)

model_args = dict(
    image_size=image_size,
    latent_channels=latent_channels,
    latent_size=latent_size,
    base_channels=base_channels,
    channel_mults=channel_mults,
    n_res_blocks=n_res_blocks,
    dropout=dropout,
    mid_attention=mid_attention,
    residual_shortcut=residual_shortcut,
)

config = VAEConfig(**model_args)
model = VAE(config)

iter_num = 0
best_val_loss = float('inf')

checkpoint = None
if init_from == 'resume':
    ckpt_path = os.path.join(out_dir, 'ckpt.pt')
    logger.info(f"Resuming from {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    iter_num = checkpoint['iter_num'] + 1
    best_val_loss = checkpoint['best_val_loss']
    logger.info(f"Resumed at iter {iter_num}, best_val_loss={best_val_loss:.4f}")
else:
    logger.info("Initializing from scratch")

model.to(device)
optimizer = model.configure_optimizers(learning_rate, weight_decay, (beta1, beta2))

ema_model = copy.deepcopy(model).eval().requires_grad_(False)

disc = None
disc_optimizer = None
if gan_weight > 0:
    disc = UNetDiscriminator(base_channels=disc_channels).to(device)
    disc_optimizer = torch.optim.AdamW(disc.parameters(), lr=disc_learning_rate,
                                       betas=(0.5, 0.9))

perceptual = None
if lpips_weight > 0:
    try:
        import lpips
    except ImportError:
        logger.error("Install: pip install lpips   (or pass --lpips_weight=0)")
        sys.exit(1)
    perceptual = lpips.LPIPS(net='vgg').to(device).eval().requires_grad_(False)

if checkpoint is not None:
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    ema_model.load_state_dict(checkpoint['ema_state_dict'])
    if disc is not None and checkpoint.get('disc_state_dict') is not None:
        disc.load_state_dict(checkpoint['disc_state_dict'])
        disc_optimizer.load_state_dict(checkpoint['disc_optimizer_state_dict'])
    del checkpoint


@torch.no_grad()
def update_ema(it):
    # Short memory early on, so the EMA does not stay stuck near the random init
    decay = min(ema_decay, (1 + it) / (10 + it))
    for e, p in zip(ema_model.parameters(), model.parameters()):
        e.lerp_(p, 1 - decay)


# AMP
if device == 'cuda':
    amp_dtype = torch.bfloat16 if dtype == 'bfloat16' else torch.float16
    ctx = torch.amp.autocast(device_type='cuda', dtype=amp_dtype)
    scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))
else:
    ctx = nullcontext()
    scaler = torch.cuda.amp.GradScaler(enabled=False)

# ========== Data ==========

logger.info("Loading datasets...")
train_dataset = load_webdataset(data_dir, 'train', image_size, batch_size)
val_dataset = load_webdataset(data_dir, 'val', image_size, batch_size)

train_iter = iter(train_dataset)

# Cache a fixed val batch for visualization
val_iter = iter(val_dataset)
vis_batch = next(val_iter)
vis_images = vis_batch if isinstance(vis_batch, torch.Tensor) else vis_batch[0]
val_iter = iter(val_dataset)


def get_batch():
    global train_iter
    try:
        batch = next(train_iter)
    except StopIteration:
        train_iter = iter(train_dataset)
        batch = next(train_iter)
    return batch if isinstance(batch, torch.Tensor) else batch[0]


# ========== Training loop ==========

logger.info(f"Starting training from iter {iter_num}")
logger.info(f"KL annealing: 0 until iter {kl_anneal_start}, then ramps to {kl_weight_target} over {kl_anneal_iters} iters")
logger.info(f"Reconstruction grids saved every {eval_interval} iters to {out_dir}/plots/")

train_losses, val_losses_log = [], []
recon_losses_log, kl_losses_log = [], []
iter_nums_log = []

model.train()
start_time = time.time()
running_loss = running_recon = running_kl = 0.0
log_count = 0

while iter_num < max_iters:

    # Schedules
    lr = get_lr(iter_num) if lr_decay else learning_rate
    for pg in optimizer.param_groups:
        pg['lr'] = lr

    kl_w = get_kl_weight(iter_num)

    # Batch
    images = get_batch().to(device)

    use_gan = disc is not None and iter_num >= gan_start

    # Generator (VAE) step
    optimizer.zero_grad(set_to_none=True)
    with ctx:
        recon, mu, logvar = model(images)
        loss, recon_l, kl = vae_loss(recon, images, mu, logvar,
                                      kl_weight=kl_w,
                                      loss_type=recon_loss_type)
        if perceptual is not None:
            loss = loss + lpips_weight * perceptual(recon, images).mean()
        if use_gan:
            disc.requires_grad_(False)
            loss = loss + gan_weight * generator_hinge_loss(disc(recon))

    scaler.scale(loss).backward()
    if grad_clip > 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)

    # Discriminator step
    if use_gan:
        disc.requires_grad_(True)
        disc_optimizer.zero_grad(set_to_none=True)
        with ctx:
            d_loss = discriminator_hinge_loss(disc(images), disc(recon.detach()))
        scaler.scale(d_loss).backward()
        scaler.step(disc_optimizer)

    scaler.update()
    update_ema(iter_num)

    running_loss += loss.item()
    running_recon += recon_l.item()
    running_kl += kl.item()
    log_count += 1

    # Log
    if iter_num % log_interval == 0:
        avg_loss = running_loss / max(log_count, 1)
        avg_recon = running_recon / max(log_count, 1)
        avg_kl = running_kl / max(log_count, 1)
        elapsed = time.time() - start_time

        print(
            f"\rIter {iter_num}/{max_iters} | "
            f"Loss: {avg_loss:.4f} | Recon: {avg_recon:.4f} | KL: {avg_kl:.4f} | "
            f"KL_w: {kl_w:.2e} | LR: {lr:.2e} | Time: {elapsed:.0f}s",
            end='', flush=True
        )
        running_loss = running_recon = running_kl = 0.0
        log_count = 0

    # Eval + checkpoint + plots
    if iter_num % eval_interval == 0:
        val_loss, val_recon, val_kl, val_lpips = evaluate(
            ema_model, val_dataset, device, ctx, kl_w)

        train_losses.append(loss.item())
        val_losses_log.append(val_loss)
        recon_losses_log.append(val_recon)
        kl_losses_log.append(val_kl)
        iter_nums_log.append(iter_num)

        plot_losses(train_losses, val_losses_log, recon_losses_log,
                    kl_losses_log, iter_nums_log, out_dir)

        save_recon_grid(model, vis_images, device, out_dir, iter_num, ctx)

        print()
        logger.info(
            f"Iter {iter_num} | val_loss={val_loss:.4f} | "
            f"val_recon={val_recon:.4f} | val_lpips={val_lpips:.4f} | "
            f"val_kl={val_kl:.4f} | kl_w={kl_w:.2e}"
        )

        if val_loss < best_val_loss or always_save_checkpoint:
            best_val_loss = min(val_loss, best_val_loss)
            torch.save({
                'model_state_dict': model.state_dict(),
                'ema_state_dict': ema_model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'disc_state_dict': disc.state_dict() if disc is not None else None,
                'disc_optimizer_state_dict': (disc_optimizer.state_dict()
                                              if disc is not None else None),
                'model_args': model_args,
                'iter_num': iter_num,
                'best_val_loss': best_val_loss,
            }, os.path.join(out_dir, 'ckpt.pt'))
            logger.info(f"Checkpoint saved (best val_loss: {best_val_loss:.4f})")

    iter_num += 1

print()
logger.info("Training complete.")
logger.info(f"Best val loss  : {best_val_loss:.4f}")
logger.info(f"Checkpoint     : {os.path.join(out_dir, 'ckpt.pt')}")
logger.info("Next step      : train the diffusion model on these latents!")