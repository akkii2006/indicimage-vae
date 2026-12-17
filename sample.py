"""
sample.py — Random latent sampling from VAE.

Samples z ~ N(0, I) and decodes to images.
Note: this is a sanity check only — outputs will be random/noisy.
Meaningful text-to-image generation comes from the diffusion model (next stage),
which will produce structured latents conditioned on text embeddings.

Usage:
    python sample.py                          # 4 random samples → samples/
    python sample.py --n_samples 16           # 16 random samples
    python sample.py --temperature 0.7        # less noise, more conservative
    python sample.py --output out.png         # single output path
    python sample.py --grid                   # save as grid instead of individual files
"""

import os
import sys
import argparse
import logging
import torch
from torchvision.utils import make_grid, save_image
from PIL import Image
import matplotlib.pyplot as plt

from model import VAE, VAEConfig

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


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
    logger.info(f"Loaded: {model.get_num_params()/1e6:.2f}M params | "
                f"iter={checkpoint.get('iter_num','?')} | "
                f"best_val={checkpoint.get('best_val_loss', 0):.4f}")
    return model, config


def denorm(x):
    return (x.clamp(-1, 1) + 1) / 2


def save_grid(images, path, nrow=4, title=None):
    images_dn = denorm(images.cpu())
    grid = make_grid(images_dn, nrow=nrow, padding=2)
    grid_np = grid.permute(1, 2, 0).numpy()

    plt.figure(figsize=(nrow * 3, ((len(images) + nrow - 1) // nrow) * 3))
    plt.imshow(grid_np)
    if title:
        plt.title(title, fontsize=12)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved grid: {path}")


def save_individuals(images, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    images_dn = denorm(images.cpu())
    for i, img_t in enumerate(images_dn):
        path = os.path.join(out_dir, f'sample_{i:04d}.png')
        save_image(img_t, path)
    logger.info(f"Saved {len(images)} images to {out_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Sample from VAE latent space")
    parser.add_argument("--model_path",  type=str,   default="out/ckpt.pt")
    parser.add_argument("--n_samples",   type=int,   default=4)
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Latent noise scale (default 1.0; lower = less random)")
    parser.add_argument("--output",      type=str,   default="samples/grid.png",
                        help="Output path for grid, or directory for individual images")
    parser.add_argument("--grid",        action="store_true", default=True,
                        help="Save as a single grid image (default)")
    parser.add_argument("--individual",  action="store_true",
                        help="Save individual images instead of a grid")
    parser.add_argument("--nrow",        type=int,   default=4,
                        help="Images per row in grid")
    parser.add_argument("--seed",        type=int,   default=None,
                        help="Random seed for reproducibility")
    parser.add_argument("--device",      type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    model, config = load_vae(args.model_path, args.device)

    logger.info(f"Sampling {args.n_samples} images | temp={args.temperature} | device={args.device}")
    logger.info("Note: random samples — the diffusion model (next stage) will produce text-conditioned outputs.")

    with torch.no_grad():
        images = model.sample(
            n_samples=args.n_samples,
            device=args.device,
            temperature=args.temperature
        )

    logger.info(f"Generated: {images.shape} | range=[{images.min():.2f}, {images.max():.2f}]")

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)

    if args.individual:
        save_individuals(images, args.output)
    else:
        save_grid(
            images, args.output,
            nrow=min(args.nrow, args.n_samples),
            title=f"VAE Random Samples (temp={args.temperature})"
        )

    print(f"\nDone. Output: {args.output}")
    print("To generate meaningful images, train the diffusion model next.")


if __name__ == "__main__":
    main()
