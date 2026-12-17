"""
model.py — VAE architecture.

Pure image VAE — no text conditioning.
Text-to-image generation will be handled by the diffusion model operating in this latent space.

Architecture:
    Encoder: image (3, 128, 128) → (mu, logvar) each (latent_channels, 16, 16)
    Decoder: latent (latent_channels, 16, 16) → image (3, 128, 128)
    - 2 res blocks per level (decoder uses one extra, as in Stable Diffusion's VAE)
    - self-attention in the middle block
    - parameter-free residual shortcuts around down/upsampling (DC-AE)

Also here: UNetDiscriminator, used only during training for the GAN loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ========== Config ==========

class VAEConfig:
    def __init__(
        self,
        image_size=128,
        in_channels=3,
        latent_channels=4,       # Channels in latent space
        latent_size=16,           # Spatial size of latent (16x16)
        base_channels=128,
        channel_mults=(1, 2, 4),
        n_res_blocks=2,
        dropout=0.0,
        mid_attention=True,
        residual_shortcut=True,
    ):
        self.image_size = image_size
        self.in_channels = in_channels
        self.latent_channels = latent_channels
        self.latent_size = latent_size
        self.base_channels = base_channels
        self.channel_mults = channel_mults
        self.n_res_blocks = n_res_blocks
        self.dropout = dropout
        self.mid_attention = mid_attention
        self.residual_shortcut = residual_shortcut

        # Derived
        self.channels = [base_channels * m for m in channel_mults]
        self.n_levels = len(channel_mults)

        # Validate: image_size / 2^n_levels should equal latent_size
        expected_latent = image_size // (2 ** self.n_levels)
        assert expected_latent == latent_size, (
            f"image_size={image_size} / 2^{self.n_levels} = {expected_latent} "
            f"!= latent_size={latent_size}. "
            f"Tip: with image_size={image_size} and {self.n_levels} levels, "
            f"latent_size should be {expected_latent}."
        )


# ========== Building blocks ==========

class GroupNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        groups = min(32, channels)
        while channels % groups != 0:
            groups -= 1
        self.norm = nn.GroupNorm(groups, channels)

    def forward(self, x):
        return self.norm(x)


class ResBlock(nn.Module):
    """Simple residual block — no time embedding, no text conditioning."""

    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        self.norm1 = GroupNorm(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = GroupNorm(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = nn.Conv2d(in_channels, out_channels, 1) \
            if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        h = F.silu(self.norm1(x))
        h = self.conv1(h)
        h = self.dropout(F.silu(self.norm2(h)))
        h = self.conv2(h)
        return h + self.skip(x)


class AttnBlock(nn.Module):
    """Single-head self-attention over all spatial positions, with a residual."""

    def __init__(self, channels):
        super().__init__()
        self.norm = GroupNorm(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        # Zero init: the block starts as identity
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).flatten(2).transpose(1, 2).chunk(3, dim=-1)
        h = F.scaled_dot_product_attention(q, k, v)
        h = h.transpose(1, 2).reshape(B, C, H, W)
        return x + self.proj(h)


class Downsample(nn.Module):
    """
    Strided conv, plus (optionally) a parameter-free shortcut: move 2x2 patches
    into channels, then average channel groups back down.
    """

    def __init__(self, channels, shortcut=True):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)
        self.shortcut = shortcut

    def forward(self, x):
        h = self.conv(x)
        if self.shortcut:
            s = F.pixel_unshuffle(x, 2)                       # (B, 4C, H/2, W/2)
            B, _, H, W = s.shape
            h = h + s.reshape(B, -1, 4, H, W).mean(dim=2)     # (B, C, H/2, W/2)
        return h


class Upsample(nn.Module):
    """
    Nearest upsample + conv, plus (optionally) a parameter-free shortcut:
    repeat channels 4x, then move them into 2x2 patches.
    """

    def __init__(self, channels, shortcut=True):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)
        self.shortcut = shortcut

    def forward(self, x):
        h = self.conv(F.interpolate(x, scale_factor=2, mode='nearest'))
        if self.shortcut:
            h = h + F.pixel_shuffle(x.repeat_interleave(4, dim=1), 2)
        return h


# ========== Encoder ==========

class Encoder(nn.Module):
    """image (B, 3, 128, 128) → mu, logvar each (B, latent_channels, 16, 16)"""

    def __init__(self, config: VAEConfig):
        super().__init__()
        ch = config.channels

        self.conv_in = nn.Conv2d(config.in_channels, ch[0], 3, padding=1)

        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        in_ch = ch[0]
        for out_ch in ch:
            blocks = nn.ModuleList()
            for _ in range(config.n_res_blocks):
                blocks.append(ResBlock(in_ch, out_ch, dropout=config.dropout))
                in_ch = out_ch
            self.down_blocks.append(blocks)
            self.down_samples.append(Downsample(in_ch, config.residual_shortcut))

        self.mid_block1 = ResBlock(in_ch, in_ch, dropout=config.dropout)
        self.mid_attn = AttnBlock(in_ch) if config.mid_attention else nn.Identity()
        self.mid_block2 = ResBlock(in_ch, in_ch, dropout=config.dropout)

        self.norm_out = GroupNorm(in_ch)
        self.conv_out = nn.Conv2d(in_ch, config.latent_channels * 2, 3, padding=1)

    def forward(self, x):
        h = self.conv_in(x)

        for blocks, downsample in zip(self.down_blocks, self.down_samples):
            for block in blocks:
                h = block(h)
            h = downsample(h)

        h = self.mid_block1(h)
        h = self.mid_attn(h)
        h = self.mid_block2(h)

        h = F.silu(self.norm_out(h))
        h = self.conv_out(h)

        mu, logvar = h.chunk(2, dim=1)
        return mu, logvar


# ========== Decoder ==========

class Decoder(nn.Module):
    """latent (B, latent_channels, 16, 16) → image (B, 3, 128, 128)"""

    def __init__(self, config: VAEConfig):
        super().__init__()
        ch = list(reversed(config.channels))

        self.conv_in = nn.Conv2d(config.latent_channels, ch[0], 3, padding=1)

        self.mid_block1 = ResBlock(ch[0], ch[0], dropout=config.dropout)
        self.mid_attn = AttnBlock(ch[0]) if config.mid_attention else nn.Identity()
        self.mid_block2 = ResBlock(ch[0], ch[0], dropout=config.dropout)

        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()
        in_ch = ch[0]
        for out_ch in ch:
            blocks = nn.ModuleList()
            for _ in range(config.n_res_blocks + 1):
                blocks.append(ResBlock(in_ch, out_ch, dropout=config.dropout))
                in_ch = out_ch
            self.up_blocks.append(blocks)
            self.up_samples.append(Upsample(in_ch, config.residual_shortcut))

        self.norm_out = GroupNorm(in_ch)
        self.conv_out = nn.Conv2d(in_ch, config.in_channels, 3, padding=1)

    def forward(self, z):
        h = self.conv_in(z)

        h = self.mid_block1(h)
        h = self.mid_attn(h)
        h = self.mid_block2(h)

        for blocks, upsample in zip(self.up_blocks, self.up_samples):
            for block in blocks:
                h = block(h)
            h = upsample(h)

        h = F.silu(self.norm_out(h))
        h = self.conv_out(h)
        return torch.tanh(h)  # → [-1, 1]


# ========== VAE ==========

class VAE(nn.Module):
    """
    Pure image VAE — no text conditioning.

    Role in the full pipeline:
      - Train: compress/reconstruct images, learn a clean latent space
      - Diffusion training: encode images → mu (latent targets for the diffusion model)
      - Generation: the diffusion model produces z conditioned on text → decode → image
    """

    def __init__(self, config: VAEConfig):
        super().__init__()
        self.config = config
        self.encoder = Encoder(config)
        self.decoder = Decoder(config)

        print(f"VAE initialized:")
        print(f"  Encoder params : {sum(p.numel() for p in self.encoder.parameters()) / 1e6:.2f}M")
        print(f"  Decoder params : {sum(p.numel() for p in self.decoder.parameters()) / 1e6:.2f}M")
        print(f"  Total params   : {self.get_num_params() / 1e6:.2f}M")
        print(f"  Image size     : {config.image_size}x{config.image_size}")
        print(f"  Latent size    : {config.latent_channels}x{config.latent_size}x{config.latent_size}")

    def get_num_params(self):
        return sum(p.numel() for p in self.parameters())

    def encode(self, x):
        """image → (mu, logvar)"""
        return self.encoder(x)

    def reparameterize(self, mu, logvar):
        """z = mu + eps * std during training, mu at inference."""
        if self.training:
            return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return mu

    def decode(self, z):
        """latent → image"""
        return self.decoder(z)

    def forward(self, x):
        """Full encode → reparameterize → decode pass."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    @torch.no_grad()
    def sample(self, n_samples=1, device='cuda', temperature=1.0):
        """
        Sample random latents and decode — sanity check only.
        In the full pipeline, the diffusion model produces the latents.
        """
        self.eval()
        cfg = self.config
        z = torch.randn(
            n_samples, cfg.latent_channels, cfg.latent_size, cfg.latent_size,
            device=device
        ) * temperature
        return self.decode(z)

    def configure_optimizers(self, learning_rate, weight_decay, betas=(0.9, 0.999)):
        decay, no_decay = set(), set()
        for mn, m in self.named_modules():
            for pn, p in m.named_parameters(recurse=False):
                fpn = f'{mn}.{pn}' if mn else pn
                if pn.endswith('bias'):
                    no_decay.add(fpn)
                elif isinstance(m, (nn.LayerNorm, nn.GroupNorm, GroupNorm)):
                    no_decay.add(fpn)
                else:
                    decay.add(fpn)

        param_dict = {pn: p for pn, p in self.named_parameters()}
        inter = decay & no_decay
        assert len(inter) == 0, f"Overlap: {inter}"

        optim_groups = [
            {"params": [param_dict[pn] for pn in sorted(decay) if pn in param_dict],
             "weight_decay": weight_decay},
            {"params": [param_dict[pn] for pn in sorted(no_decay) if pn in param_dict],
             "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas)


# ========== Discriminator (training only) ==========

def _sn_conv(in_ch, out_ch, kernel=3, stride=1):
    return nn.utils.parametrizations.spectral_norm(
        nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=kernel // 2))


class UNetDiscriminator(nn.Module):
    """
    U-Net discriminator: one real/fake logit per pixel, so it judges both
    local texture and global structure.
    """

    def __init__(self, in_channels=3, base_channels=64, n_levels=3):
        super().__init__()
        ch = [base_channels * 2 ** i for i in range(n_levels + 1)]
        self.conv_in = _sn_conv(in_channels, ch[0])
        self.down = nn.ModuleList(
            [_sn_conv(ch[i], ch[i + 1], stride=2) for i in range(n_levels)])
        self.up = nn.ModuleList(
            [_sn_conv(ch[i + 1] + ch[i], ch[i]) for i in reversed(range(n_levels))])
        self.conv_out = _sn_conv(ch[0], 1)

    def forward(self, x):
        h = F.leaky_relu(self.conv_in(x), 0.2)
        skips = []
        for conv in self.down:
            skips.append(h)
            h = F.leaky_relu(conv(h), 0.2)
        for conv, skip in zip(self.up, reversed(skips)):
            h = F.interpolate(h, size=skip.shape[-2:], mode='nearest')
            h = F.leaky_relu(conv(torch.cat([h, skip], dim=1)), 0.2)
        return self.conv_out(h)


# ========== Loss functions ==========

def reconstruction_loss(recon, target, loss_type='l1'):
    if loss_type == 'l1':
        return F.l1_loss(recon, target)
    elif loss_type == 'l2':
        return F.mse_loss(recon, target)
    elif loss_type == 'mixed':
        return 0.5 * F.l1_loss(recon, target) + 0.5 * F.mse_loss(recon, target)
    raise ValueError(f"Unknown loss_type: {loss_type}")


def kl_loss(mu, logvar):
    return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())


def vae_loss(recon, target, mu, logvar, kl_weight=1e-4, loss_type='l1'):
    recon_l = reconstruction_loss(recon, target, loss_type)
    kl = kl_loss(mu, logvar)
    return recon_l + kl_weight * kl, recon_l, kl


def discriminator_hinge_loss(real_logits, fake_logits):
    return 0.5 * (F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean())


def generator_hinge_loss(fake_logits):
    return -fake_logits.mean()


# ========== Quick test ==========

if __name__ == '__main__':
    config = VAEConfig()
    model = VAE(config)

    x = torch.randn(2, 3, 128, 128)
    recon, mu, logvar = model(x)

    print(f"\nForward pass OK:")
    print(f"  Input  : {x.shape}")
    print(f"  Recon  : {recon.shape}")
    print(f"  mu     : {mu.shape}")
    print(f"  logvar : {logvar.shape}")

    loss, recon_l, kl = vae_loss(recon, x, mu, logvar)
    print(f"\nLoss OK:")
    print(f"  Total  : {loss.item():.4f}")
    print(f"  Recon  : {recon_l.item():.4f}")
    print(f"  KL     : {kl.item():.4f}")

    samples = model.sample(n_samples=2, device='cpu')
    print(f"\nSample OK: {samples.shape}")