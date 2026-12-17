"""
prepare.py — Download and process CC3M dataset for VAE training.

Downloads Conceptual Captions 3M from HuggingFace, fetches images via img2dataset,
and processes them into a format ready for VAE training.

Usage:
    python prepare.py
    python prepare.py --output_dir data/cc3m --image_size 256 --max_workers 64
"""

import os
import sys
import argparse
import logging
import json
import random
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)


# ========== Step 1: Download CC3M metadata from HuggingFace ==========

def download_cc3m_metadata(output_dir: str):
    """Download CC3M metadata (URLs + captions) from HuggingFace."""
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("Please install: pip install datasets")
        sys.exit(1)

    meta_dir = os.path.join(output_dir, 'metadata')
    os.makedirs(meta_dir, exist_ok=True)

    tsv_path = os.path.join(meta_dir, 'cc3m_train.tsv')

    if os.path.exists(tsv_path):
        logger.info(f"Metadata already exists at {tsv_path}, skipping download.")
        return tsv_path

    logger.info("Downloading CC3M metadata from HuggingFace...")
    logger.info("This downloads ~300MB of metadata (URLs + captions), not images yet.")

    dataset = load_dataset(
        "google-research-datasets/conceptual_captions",
        split="train",
        trust_remote_code=True
    )

    logger.info(f"CC3M train split: {len(dataset)} samples")

    # Write as TSV for img2dataset
    written = 0
    with open(tsv_path, 'w', encoding='utf-8') as f:
        f.write("url\tcaption\n")
        for item in dataset:
            url = item.get('image_url', item.get('url', ''))
            caption = item.get('caption', '')
            if url and caption:
                # Clean caption — remove tabs and newlines
                caption = caption.replace('\t', ' ').replace('\n', ' ').strip()
                f.write(f"{url}\t{caption}\n")
                written += 1

    logger.info(f"Wrote {written} URL/caption pairs to {tsv_path}")
    return tsv_path


# ========== Step 2: Download images via img2dataset ==========

def download_images(tsv_path: str, output_dir: str, image_size: int, max_workers: int):
    """Use img2dataset to download images from URLs in the TSV."""
    try:
        import img2dataset
    except ImportError:
        logger.error("Please install: pip install img2dataset")
        sys.exit(1)

    images_dir = os.path.join(output_dir, 'images')
    os.makedirs(images_dir, exist_ok=True)

    # Check if already downloaded
    existing = list(Path(images_dir).glob('*.tar'))
    if existing:
        logger.info(f"Found {len(existing)} existing shards in {images_dir}, skipping download.")
        logger.info("Delete the images/ directory to re-download.")
        return images_dir

    logger.info(f"Downloading images to {images_dir}...")
    logger.info(f"Image size: {image_size}px | Workers: {max_workers}")
    logger.info("This will take several hours and use ~80-100GB of disk space.")
    logger.info("Dead URLs will be skipped automatically.")

    img2dataset.download(
        url_list=tsv_path,
        input_format="tsv",
        url_col="url",
        caption_col="caption",
        output_format="webdataset",      # .tar shards, easy to stream
        output_folder=images_dir,
        image_size=image_size,
        resize_mode="keep_ratio",        # preserve aspect ratio
        resize_only_if_bigger=True,
        encode_format="jpg",
        encode_quality=95,
        number_sample_per_shard=1000,    # 1000 images per .tar shard
        processes_count=max_workers,
        thread_count=max_workers * 2,
        distributor="multiprocessing",
        retries=2,
        timeout=30,
        enable_wandb=False,
        save_additional_columns=None,
        skip_reencode=False,
    )

    shards = list(Path(images_dir).glob('*.tar'))
    logger.info(f"Download complete. {len(shards)} shards written to {images_dir}")
    return images_dir


# ========== Step 3: Verify and create split manifest ==========

def create_split_manifest(images_dir: str, output_dir: str, val_fraction: float = 0.01):
    """
    Scan all webdataset shards and create train/val split manifests.
    Manifests are JSON files listing shard paths for easy loading.
    """
    manifest_dir = os.path.join(output_dir, 'manifests')
    os.makedirs(manifest_dir, exist_ok=True)

    train_manifest = os.path.join(manifest_dir, 'train.json')
    val_manifest = os.path.join(manifest_dir, 'val.json')

    if os.path.exists(train_manifest) and os.path.exists(val_manifest):
        logger.info("Manifests already exist, skipping.")
        with open(train_manifest) as f:
            train_shards = json.load(f)
        with open(val_manifest) as f:
            val_shards = json.load(f)
        logger.info(f"Train shards: {len(train_shards)} | Val shards: {len(val_shards)}")
        return train_manifest, val_manifest

    logger.info("Scanning shards and creating train/val split...")

    shards = sorted([str(p) for p in Path(images_dir).glob('*.tar')])

    if not shards:
        logger.error(f"No .tar shards found in {images_dir}")
        logger.error("Did the image download complete successfully?")
        sys.exit(1)

    logger.info(f"Found {len(shards)} shards")

    # Shuffle and split
    random.seed(42)
    random.shuffle(shards)

    n_val = max(1, int(len(shards) * val_fraction))
    val_shards = shards[:n_val]
    train_shards = shards[n_val:]

    with open(train_manifest, 'w') as f:
        json.dump(train_shards, f, indent=2)

    with open(val_manifest, 'w') as f:
        json.dump(val_shards, f, indent=2)

    logger.info(f"Train: {len(train_shards)} shards | Val: {len(val_shards)} shards")
    logger.info(f"Estimated train images: ~{len(train_shards) * 1000:,}")
    logger.info(f"Manifests saved to {manifest_dir}")

    return train_manifest, val_manifest


# ========== Step 4: Verify a sample ==========

def verify_sample(images_dir: str, n_samples: int = 5):
    """Quick sanity check — load a few images from the shards."""
    try:
        import webdataset as wds
        from PIL import Image
        import io
    except ImportError:
        logger.warning("Install webdataset and Pillow to run verification: pip install webdataset pillow")
        return

    shards = sorted([str(p) for p in Path(images_dir).glob('*.tar')])
    if not shards:
        logger.warning("No shards to verify.")
        return

    logger.info(f"Verifying sample from {shards[0]}...")

    dataset = (
        wds.WebDataset(shards[0])
        .decode("pil")
        .to_tuple("jpg", "txt")
    )

    loaded = 0
    for img, caption in dataset:
        if loaded >= n_samples:
            break
        logger.info(f"  Sample {loaded + 1}: image={img.size} | caption='{caption[:80]}'")
        loaded += 1

    if loaded == 0:
        logger.warning("Could not load any samples — shard may be empty or corrupted.")
    else:
        logger.info(f"Verification OK — {loaded} samples loaded successfully.")


# ========== Step 5: Print dataset stats ==========

def print_stats(output_dir: str, images_dir: str):
    """Print summary stats about the downloaded dataset."""
    shards = list(Path(images_dir).glob('*.tar'))

    total_size = sum(p.stat().st_size for p in shards)
    total_size_gb = total_size / (1024 ** 3)

    manifest_dir = os.path.join(output_dir, 'manifests')
    train_manifest = os.path.join(manifest_dir, 'train.json')

    train_count = 0
    val_count = 0
    if os.path.exists(train_manifest):
        with open(train_manifest) as f:
            train_count = len(json.load(f))
        val_manifest = os.path.join(manifest_dir, 'val.json')
        with open(val_manifest) as f:
            val_count = len(json.load(f))

    print("\n" + "=" * 60)
    print("  CC3M Dataset Summary")
    print("=" * 60)
    print(f"  Total shards      : {len(shards)}")
    print(f"  Total size        : {total_size_gb:.1f} GB")
    print(f"  Train shards      : {train_count}")
    print(f"  Val shards        : {val_count}")
    print(f"  Est. train images : ~{train_count * 1000:,}")
    print(f"  Est. val images   : ~{val_count * 1000:,}")
    print(f"  Output dir        : {output_dir}")
    print("=" * 60)
    print("\nDataset is ready for VAE training.")
    print("Load shards with:")
    print("  import webdataset as wds")
    print("  dataset = wds.WebDataset('data/cc3m/images/*.tar').decode('pil')")
    print()


# ========== Main ==========

def main():
    parser = argparse.ArgumentParser(description="Prepare CC3M dataset for VAE")

    parser.add_argument("--output_dir", type=str, default="data/cc3m",
                        help="Output directory for dataset (default: data/cc3m)")
    parser.add_argument("--image_size", type=int, default=256,
                        help="Resize images to this size (default: 256)")
    parser.add_argument("--max_workers", type=int, default=32,
                        help="Number of parallel download workers (default: 32)")
    parser.add_argument("--val_fraction", type=float, default=0.01,
                        help="Fraction of shards to use for validation (default: 0.01)")
    parser.add_argument("--skip_download", action="store_true",
                        help="Skip image download (use if images already downloaded)")
    parser.add_argument("--verify", action="store_true",
                        help="Run sample verification after download")

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    logger.info("=" * 60)
    logger.info("  VAE — CC3M Data Preparation")
    logger.info("=" * 60)
    logger.info(f"Output dir  : {args.output_dir}")
    logger.info(f"Image size  : {args.image_size}px")
    logger.info(f"Workers     : {args.max_workers}")
    logger.info(f"Val split   : {args.val_fraction * 100:.1f}%")

    # Step 1: Download metadata
    tsv_path = download_cc3m_metadata(args.output_dir)

    # Step 2: Download images
    images_dir = os.path.join(args.output_dir, 'images')
    if not args.skip_download:
        images_dir = download_images(
            tsv_path,
            args.output_dir,
            args.image_size,
            args.max_workers
        )
    else:
        logger.info("Skipping image download (--skip_download set)")

    # Step 3: Create split manifests
    create_split_manifest(images_dir, args.output_dir, args.val_fraction)

    # Step 4: Verify sample
    if args.verify:
        verify_sample(images_dir)

    # Step 5: Print stats
    print_stats(args.output_dir, images_dir)


if __name__ == "__main__":
    main()