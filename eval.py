"""
eval.py — VAE evaluation script.

Runs four evaluations:
  1. Reconstruction loss (L1 + KL) on the val set
  2. Visual reconstruction grid (original vs reconstructed)
  3. Latent space statistics (mu/sigma health check)
  4. Random sample grid (sanity check of decoder)

Usage:
    python eval.py
    python eval.py --model_path out/ckpt.pt
    python eval.py --data_dir data/cc3m --n_batches 20
    python eval.py --eval_dir out/eval
"""

import os
import sys
import json
import argparse
import logging
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from torchvision import transforms

from model import VAE, VAEConfig, reconstruction_loss, kl_loss

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


# ========== Loader ==========

def load_vae(model_path, device):
    logger.info(f"Loading VAE from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    config_dict = checkpoint.get('model_args', {})
    config = VAEConfig(**config_dict) if config_dict else VAEConfig()
    model = VAE(config)
    state_dict = {k.replace('module.', '').replace('_orig_mod.', ''): v
                  for k, v in checkpoint.get('ema_state_dict',
                                          checkpoint['model_state_dict']).items()}
    model.load_state_dict(state_dict)
    model.to(device).eval()
    iter_num = checkpoint.get('iter_num', '?')
    best_val  = checkpoint.get('best_val_loss', float('nan'))
    logger.info(f"Loaded: {model.get_num_params()/1e6:.2f}M params | iter={iter_num} | best_val={best_val:.4f}")
    return model, config


# ========== Data ==========

def load_val_batches(data_dir, image_size, batch_size, n_batches):
    try:
        import webdataset as wds
    except ImportError:
        logger.error("pip install webdataset"); sys.exit(1)

    manifest = os.path.join(data_dir, 'manifests', 'val.json')
    if not os.path.exists(manifest):
        logger.error(f"Val manifest not found: {manifest}. Run prepare.py first.")
        sys.exit(1)

    with open(manifest) as f:
        shards = json.load(f)

    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])

    def preprocess(sample):
        img = sample.get('jpg') or sample.get('jpeg') or sample.get('png')
        if img is None:
            return None
        try:
            return transform(img.convert('RGB'))
        except Exception:
            return None

    def collate(samples):
        valid = [s for s in samples if isinstance(s, torch.Tensor) and s.dim() == 3]
        return torch.stack(valid) if valid else None

    dataset = (
        wds.WebDataset(shards[:min(5, len(shards))], shardshuffle=False)
        .decode('pil')
        .map(preprocess)
        .select(lambda x: x is not None)
        .batched(batch_size, partial=False, collation_fn=collate)
        .select(lambda x: x is not None)
    )

    batches = []
    for i, batch in enumerate(dataset):
        if i >= n_batches:
            break
        batches.append(batch)

    logger.info(f"Loaded {len(batches)} val batches ({sum(b.shape[0] for b in batches)} images)")
    return batches


def denorm(x):
    return (x.clamp(-1, 1) + 1) / 2


# ========== Eval 1: Reconstruction loss ==========

@torch.no_grad()
def eval_reconstruction(model, val_batches, device):
    print("\n[1] Reconstruction Quality")
    print("-" * 50)

    l1_vals, kl_vals = [], []

    for images in val_batches:
        images = images.to(device)
        recon, mu, logvar = model(images)
        l1_vals.append(reconstruction_loss(recon, images, 'l1').item())
        kl_vals.append(kl_loss(mu, logvar).item())

    avg_l1 = np.mean(l1_vals)
    avg_kl  = np.mean(kl_vals)

    if avg_l1 < 0.05:
        quality = "Excellent ✓"
    elif avg_l1 < 0.10:
        quality = "Good ✓"
    elif avg_l1 < 0.15:
        quality = "Moderate — converging"
    elif avg_l1 < 0.20:
        quality = "Fair — still early training"
    else:
        quality = "Poor — check training logs"

    print(f"  Avg L1 recon  : {avg_l1:.4f}  → {quality}")
    print(f"  Avg KL div    : {avg_kl:.4f}")
    return avg_l1, avg_kl


# ========== Eval 2: Visual reconstruction grid ==========

@torch.no_grad()
def eval_visual_reconstruction(model, val_batches, device, eval_dir):
    print("\n[2] Visual Reconstruction Grid")
    print("-" * 50)

    images = val_batches[0][:8].to(device)
    recon, _, _ = model(images)

    orig_dn  = denorm(images)
    recon_dn = denorm(recon)

    # Interleave: orig0, recon0, orig1, recon1, ...
    interleaved = torch.stack([orig_dn, recon_dn], dim=1).view(-1, 3, images.shape[2], images.shape[3])
    grid = make_grid(interleaved.cpu(), nrow=4, padding=2)
    grid_np = grid.permute(1, 2, 0).numpy()

    path = os.path.join(eval_dir, 'reconstruction_grid.png')
    plt.figure(figsize=(16, 8))
    plt.imshow(grid_np)
    plt.title('Pairs: Original (left) | Reconstructed (right)', fontsize=12)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"  Saved: {path}")


# ========== Eval 3: Latent space statistics ==========

@torch.no_grad()
def eval_latent_stats(model, val_batches, device):
    print("\n[3] Latent Space Statistics")
    print("-" * 50)

    all_mus, all_logvars = [], []
    for images in val_batches[:5]:
        mu, logvar = model.encode(images.to(device))
        all_mus.append(mu.cpu().flatten())
        all_logvars.append(logvar.cpu().flatten())

    all_mus    = torch.cat(all_mus)
    all_logvars = torch.cat(all_logvars)
    all_stds   = (0.5 * all_logvars).exp()

    mu_mean  = all_mus.mean().item()
    mu_std   = all_mus.std().item()
    sig_mean = all_stds.mean().item()
    sig_std  = all_stds.std().item()

    print(f"  mu    — mean: {mu_mean:+.3f} | std: {mu_std:.3f}   (target: ~0, ~1)")
    print(f"  sigma — mean: {sig_mean:.3f} | std: {sig_std:.3f}   (target: ~1)")

    mu_ok  = abs(mu_mean) < 0.5
    std_ok = 0.5 < sig_mean < 2.0

    print(f"  mu near zero  : {'✓' if mu_ok  else '✗ (latent not centered)'}")
    print(f"  sigma near 1  : {'✓' if std_ok else '✗ (KL weight may be too low)'}")

    # Latent channel-wise stats
    print(f"\n  Active latent dims (|mu| > 0.1): checking...")
    # Sample first batch
    mu_batch, logvar_batch = model.encode(val_batches[0][:8].to(device))
    mu_flat = mu_batch.mean(0)  # (C, H, W)
    active  = (mu_flat.abs() > 0.1).float().mean().item()
    print(f"  Fraction of active latent elements: {active:.1%}")


# ========== Eval 4: Random sample grid ==========

@torch.no_grad()
def eval_random_samples(model, device, eval_dir, n_samples=16, temperatures=(0.7, 1.0, 1.3)):
    print("\n[4] Random Sample Grid")
    print("-" * 50)

    for temp in temperatures:
        images = model.sample(n_samples=n_samples, device=device, temperature=temp)
        images_dn = denorm(images.cpu())
        grid = make_grid(images_dn, nrow=4, padding=2)
        grid_np = grid.permute(1, 2, 0).numpy()

        path = os.path.join(eval_dir, f'random_samples_temp{temp:.1f}.png')
        plt.figure(figsize=(12, 12))
        plt.imshow(grid_np)
        plt.title(f'Random Latent Samples — temperature={temp}', fontsize=12)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(path, dpi=100)
        plt.close()
        print(f"  Saved: {path}  (temp={temp})")

    print("  Note: random samples are unstructured — the diffusion model will produce")
    print("        text-conditioned outputs using these latents.")


# ========== Summary ==========

def print_summary(avg_l1, avg_kl, eval_dir):
    print("\n" + "=" * 60)
    print("  VAE Evaluation Summary")
    print("=" * 60)
    print(f"  Recon L1      : {avg_l1:.4f}")
    print(f"  KL divergence : {avg_kl:.4f}")
    print(f"  Outputs       : {eval_dir}/")
    print()
    print("  Files:")
    for f in ['reconstruction_grid.png',
              'random_samples_temp0.7.png',
              'random_samples_temp1.0.png',
              'random_samples_temp1.3.png']:
        path = os.path.join(eval_dir, f)
        if os.path.exists(path):
            print(f"    ✓ {path}")
    print()
    print("  Next step: train the diffusion model on these latents!")
    print("=" * 60)


# ========== Main ==========

def main():
    parser = argparse.ArgumentParser(description="Evaluate VAE")
    parser.add_argument("--model_path", type=str, default="out/ckpt.pt")
    parser.add_argument("--data_dir",   type=str, default="data/cc3m")
    parser.add_argument("--device",     type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--n_batches",  type=int, default=10)
    parser.add_argument("--eval_dir",   type=str, default="out/eval")
    parser.add_argument("--n_samples",  type=int, default=16,
                        help="Number of random samples to generate in eval 4")
    args = parser.parse_args()

    os.makedirs(args.eval_dir, exist_ok=True)

    model, config = load_vae(args.model_path, args.device)

    print("=" * 60)
    print("  VAE Evaluation")
    print(f"  Params  : {model.get_num_params()/1e6:.2f}M")
    print(f"  Image   : {config.image_size}x{config.image_size}")
    print(f"  Latent  : {config.latent_channels}x{config.latent_size}x{config.latent_size}")
    print("=" * 60)

    val_batches = load_val_batches(args.data_dir, config.image_size,
                                   args.batch_size, args.n_batches)

    if not val_batches:
        logger.error("No val batches loaded — check data_dir and manifests.")
        sys.exit(1)

    avg_l1, avg_kl = eval_reconstruction(model, val_batches, args.device)
    eval_visual_reconstruction(model, val_batches, args.device, args.eval_dir)
    eval_latent_stats(model, val_batches, args.device)
    eval_random_samples(model, args.device, args.eval_dir, n_samples=args.n_samples)
    print_summary(avg_l1, avg_kl, args.eval_dir)


if __name__ == "__main__":
    main()
