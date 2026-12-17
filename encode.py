"""
encode.py — VAE image encode / decode / reconstruct.

Encodes images into the 4x16x16 latent space and decodes them back.
Useful for:
  - Verifying reconstruction quality
  - Inspecting latent statistics
  - Generating latent vectors to train the diffusion model

Usage:
    python encode.py --image photo.jpg                    # encode + reconstruct
    python encode.py --image photo.jpg --save_latent z.pt # save latent for diffusion
    python encode.py --decode z.pt --output out.png       # decode saved latent
    python encode.py --image photo.jpg --output recon.png # save reconstruction
    python encode.py --interactive                        # interactive mode
"""

import os
import sys
import argparse
import logging
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import matplotlib.pyplot as plt

from model import VAE, VAEConfig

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
    logger.info(f"Loaded: {model.get_num_params()/1e6:.2f}M params | "
                f"iter={checkpoint.get('iter_num','?')} | "
                f"best_val={checkpoint.get('best_val_loss', 0):.4f}")
    return model, config


# ========== Image utilities ==========

def load_image(path, image_size):
    """Load image → (1, 3, H, W) tensor in [-1, 1]."""
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    return transform(Image.open(path).convert('RGB')).unsqueeze(0)


def save_tensor_image(tensor, path):
    """Save (1|B, 3, H, W) tensor in [-1, 1]."""
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    save_image((tensor.clamp(-1, 1) + 1) / 2, path)
    logger.info(f"Saved: {path}")


def save_comparison(original, reconstructed, path):
    """Save side-by-side original vs reconstructed."""
    orig_dn = (original.clamp(-1, 1) + 1) / 2
    recon_dn = (reconstructed.clamp(-1, 1) + 1) / 2

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(orig_dn.squeeze().permute(1, 2, 0).cpu().numpy())
    axes[0].set_title('Original')
    axes[0].axis('off')
    axes[1].imshow(recon_dn.squeeze().permute(1, 2, 0).cpu().numpy())
    axes[1].set_title('Reconstructed')
    axes[1].axis('off')
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    logger.info(f"Comparison saved: {path}")


# ========== Core operations ==========

@torch.no_grad()
def encode_image(model, image_tensor, device):
    """image → (mu, logvar, z_sampled)"""
    x = image_tensor.to(device)
    mu, logvar = model.encode(x)
    z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
    return mu, logvar, z


@torch.no_grad()
def decode_latent(model, z, device):
    """latent → image"""
    return model.decode(z.to(device))


@torch.no_grad()
def reconstruct(model, image_tensor, device, use_mean=True):
    """Full encode → decode cycle."""
    x = image_tensor.to(device)
    mu, logvar = model.encode(x)
    z = mu if use_mean else mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
    return model.decode(z), mu, logvar


def print_latent_stats(mu, logvar):
    std = torch.exp(0.5 * logvar)
    print(f"  Shape  : {mu.shape}")
    print(f"  mu     — mean: {mu.mean():.4f} | std: {mu.std():.4f} | "
          f"min: {mu.min():.4f} | max: {mu.max():.4f}")
    print(f"  sigma  — mean: {std.mean():.4f} | std: {std.std():.4f}")
    print(f"  KL est : {(-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()).item():.4f}")


# ========== Interactive mode ==========

def interactive_mode(model, config, device):
    print("=" * 60)
    print("VAE — Interactive Encode/Decode")
    print(f"  Params  : {model.get_num_params()/1e6:.2f}M")
    print(f"  Image   : {config.image_size}x{config.image_size}")
    print(f"  Latent  : {config.latent_channels}x{config.latent_size}x{config.latent_size}")
    print()
    print("Commands:")
    print("  encode <img> [latent.pt]  — encode image, save latent, reconstruct")
    print("  recon  <img> [out.png]    — reconstruct image")
    print("  compare <img> [out.png]   — side-by-side original vs recon")
    print("  decode <latent.pt> [out]  — decode a saved latent")
    print("  sim    <img1> <img2>      — cosine similarity of latent means")
    print("  exit                      — quit")
    print("=" * 60)

    while True:
        try:
            user_input = input("\n> ").strip()
            if not user_input:
                continue

            parts = user_input.split()
            cmd = parts[0].lower()

            if cmd in ['exit', 'quit']:
                print("Goodbye!")
                break

            elif cmd == 'encode':
                if len(parts) < 2:
                    print("Usage: encode <image_path> [latent.pt]"); continue
                if not os.path.exists(parts[1]):
                    print(f"Not found: {parts[1]}"); continue

                # Derive default names from image filename
                img_stem = os.path.splitext(os.path.basename(parts[1]))[0]
                latent_path = parts[2] if len(parts) > 2 else f"{img_stem}.pt"
                recon_path  = f"{img_stem}_recon.png"

                x = load_image(parts[1], config.image_size)
                mu, logvar, z = encode_image(model, x, device)
                print_latent_stats(mu, logvar)

                # Save latent
                torch.save({'mu': mu.cpu(), 'logvar': logvar.cpu(), 'z': z.cpu()}, latent_path)
                print(f"  Latent saved : {latent_path}")

                # Reconstruct and save
                recon, _, _ = reconstruct(model, x, device)
                save_tensor_image(recon, recon_path)
                l1 = F.l1_loss(recon.cpu(), x).item()
                print(f"  Recon saved  : {recon_path}")
                print(f"  L1 loss      : {l1:.4f}")

            elif cmd == 'recon':
                if len(parts) < 2:
                    print("Usage: recon <image_path> [output.png]"); continue
                if not os.path.exists(parts[1]):
                    print(f"Not found: {parts[1]}"); continue
                out = parts[2] if len(parts) > 2 else 'reconstructed.png'
                x = load_image(parts[1], config.image_size)
                recon, mu, logvar = reconstruct(model, x, device)
                save_tensor_image(recon, out)
                l1 = F.l1_loss(recon.cpu(), x).item()
                print(f"  L1 loss : {l1:.4f}")

            elif cmd == 'compare':
                if len(parts) < 2:
                    print("Usage: compare <image_path> [output.png]"); continue
                if not os.path.exists(parts[1]):
                    print(f"Not found: {parts[1]}"); continue
                out = parts[2] if len(parts) > 2 else 'comparison.png'
                x = load_image(parts[1], config.image_size)
                recon, mu, logvar = reconstruct(model, x, device)
                save_comparison(x, recon, out)
                l1 = F.l1_loss(recon.cpu(), x).item()
                print(f"  L1 loss : {l1:.4f}")

            elif cmd == 'decode':
                if len(parts) < 2:
                    print("Usage: decode <latent.pt> [output.png]"); continue
                if not os.path.exists(parts[1]):
                    print(f"Not found: {parts[1]}"); continue
                out = parts[2] if len(parts) > 2 else 'decoded.png'
                data = torch.load(parts[1], map_location=device)
                z = data.get('mu', data.get('z'))
                img = decode_latent(model, z, device)
                save_tensor_image(img, out)

            elif cmd == 'sim':
                if len(parts) < 3:
                    print("Usage: sim <img1> <img2>"); continue
                for p in parts[1:3]:
                    if not os.path.exists(p):
                        print(f"Not found: {p}"); break
                else:
                    x1 = load_image(parts[1], config.image_size)
                    x2 = load_image(parts[2], config.image_size)
                    mu1, _, _ = encode_image(model, x1, device)
                    mu2, _, _ = encode_image(model, x2, device)
                    sim = F.cosine_similarity(mu1.flatten().unsqueeze(0),
                                              mu2.flatten().unsqueeze(0)).item()
                    print(f"  Cosine similarity: {sim:.4f}  (1.0=identical, 0.0=unrelated)")

            else:
                print(f"Unknown command: {cmd}. Type 'exit' to quit.")

        except KeyboardInterrupt:
            print("\nCtrl+C — type 'exit' to quit.")
        except Exception as e:
            logger.error(f"Error: {e}")


# ========== Main ==========

def main():
    parser = argparse.ArgumentParser(description="VAE encode/decode inference")
    parser.add_argument("--model_path",  type=str, default="out/ckpt.pt")
    parser.add_argument("--device",      type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--image",       type=str, default=None,
                        help="Image to encode + reconstruct")
    parser.add_argument("--decode",      type=str, default=None,
                        help="Latent .pt file to decode")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--output",      type=str, default="reconstructed.png")
    parser.add_argument("--save_latent", type=str, default=None,
                        help="Save encoded latent to this .pt file")
    parser.add_argument("--use_mean",    action="store_true", default=True,
                        help="Use mu (deterministic) instead of sampling z")
    parser.add_argument("--compare",     action="store_true",
                        help="Save side-by-side comparison instead of just recon")
    args = parser.parse_args()

    model, config = load_vae(args.model_path, args.device)

    if args.image:
        if not os.path.exists(args.image):
            logger.error(f"Image not found: {args.image}"); sys.exit(1)

        x = load_image(args.image, config.image_size)
        mu, logvar, z = encode_image(model, x, args.device)

        print(f"\nImage : {args.image}")
        print_latent_stats(mu, logvar)

        if args.save_latent:
            torch.save({'mu': mu.cpu(), 'logvar': logvar.cpu(), 'z': z.cpu()},
                       args.save_latent)
            logger.info(f"Latent saved to {args.save_latent}")

        recon, _, _ = reconstruct(model, x, args.device, args.use_mean)
        l1 = F.l1_loss(recon.cpu(), x).item()
        print(f"L1    : {l1:.4f}")

        if args.compare:
            save_comparison(x, recon, args.output)
        else:
            save_tensor_image(recon, args.output)

    elif args.decode:
        if not os.path.exists(args.decode):
            logger.error(f"Latent file not found: {args.decode}"); sys.exit(1)
        data = torch.load(args.decode, map_location=args.device)
        z = data.get('mu', data.get('z'))
        print(f"Latent shape: {z.shape}")
        img = decode_latent(model, z, args.device)
        save_tensor_image(img, args.output)

    elif args.interactive:
        interactive_mode(model, config, args.device)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()