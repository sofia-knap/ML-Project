"""
FFHQ Dataset Downloader for Google Colab

This script automates downloading real FFHQ images for FID/KID evaluation.
It provides multiple options for dataset acquisition.
"""

import argparse
import os
import zipfile
from pathlib import Path
from urllib.request import urlretrieve


def download_with_progress(url, dest):
    """Download file with progress bar"""
    def progress_hook(count, block_size, total_size):
        percent = min(int(count * block_size * 100 / total_size), 100)
        print(f"\rDownloading: {percent}%", end="", flush=True)

    print(f"Downloading from {url}...")
    urlretrieve(url, dest, reporthook=progress_hook)
    print("\n✓ Download complete!")


def download_ffhq_thumbnails(output_dir, count=1000):
    """
    Download FFHQ thumbnails (128x128) from Kaggle mirror

    Args:
        output_dir: Directory to save images
        count: Number of images to download (default 1000)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Use Kaggle FFHQ thumbnails dataset (publicly accessible)
    kaggle_url = "https://www.kaggle.com/api/v1/datasets/download/arnaud58/flickrfaceshq-dataset-ffhq"

    print(f"\n{'='*60}")
    print(f"Downloading FFHQ Thumbnails Dataset")
    print(f"{'='*60}")
    print(f"Target: {count} images")
    print(f"Output: {output_dir}")
    print(f"\nNote: This will download the FFHQ thumbnails (~2.5GB)")
    print(f"You need Kaggle API credentials for this to work.")
    print(f"Alternative: Use download_ffhq_samples() for smaller download")
    print(f"{'='*60}\n")

    # Try using kaggle API if available
    try:
        import kaggle
        print("✓ Kaggle API found, downloading dataset...")
        kaggle.api.dataset_download_files(
            'arnaud58/flickrfaceshq-dataset-ffhq',
            path=str(output_dir.parent),
            unzip=True
        )
        print(f"✓ Downloaded to {output_dir}")
        return True
    except ImportError:
        print("⚠ Kaggle API not installed. Install with: pip install kaggle")
        print("⚠ Then configure credentials: https://github.com/Kaggle/kaggle-api")
        return False
    except Exception as e:
        print(f"⚠ Kaggle download failed: {e}")
        return False


def download_ffhq_samples(output_dir, count=500):
    """
    Provides instructions for downloading FFHQ samples (automatic download unreliable)

    Args:
        output_dir: Directory to save images
        count: Number of images to download (up to 1000)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"FFHQ Sample Images - Manual Download Required")
    print(f"{'='*60}")
    print(f"Target: {count} images")
    print(f"Output: {output_dir}")
    print(f"{'='*60}\n")

    print("⚠️ Note: Automatic downloads are unreliable due to server restrictions.\n")
    print("📥 RECOMMENDED DOWNLOAD OPTIONS:\n")

    print("═══════════════════════════════════════════════════════════")
    print("OPTION 1: Kaggle FFHQ (EASIEST for Colab)")
    print("═══════════════════════════════════════════════════════════")
    print("In your Colab notebook, run:\n")
    print("  !pip install -q kaggle")
    print("  from google.colab import files")
    print("  files.upload()  # Upload your kaggle.json")
    print("  !mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/")
    print("  !chmod 600 ~/.kaggle/kaggle.json")
    print("  !kaggle datasets download -d greatgamedota/ffhq-face-data-set")
    print("  !unzip -q ffhq-face-data-set.zip -d data/real_256")
    print("\n  Get kaggle.json from: https://www.kaggle.com/settings\n")

    print("═══════════════════════════════════════════════════════════")
    print("OPTION 2: Google Drive Upload (RECOMMENDED)")
    print("═══════════════════════════════════════════════════════════")
    print("1. Download FFHQ locally from one of these sources:")
    print("   - https://www.kaggle.com/datasets/greatgamedota/ffhq-face-data-set")
    print("   - https://github.com/NVlabs/ffhq-dataset")
    print("   - Or use CelebA-HQ: https://www.kaggle.com/datasets/badasstechie/celebahq-resized-256x256")
    print("\n2. Upload ~1000 images to your Google Drive")
    print("\n3. In Colab, mount Drive and copy:")
    print("   from google.colab import drive")
    print("   drive.mount('/content/drive')")
    print("   !cp -r '/content/drive/MyDrive/ffhq_images' data/real_256/")
    print()

    print("═══════════════════════════════════════════════════════════")
    print("OPTION 3: Direct Colab Upload (SMALL datasets only)")
    print("═══════════════════════════════════════════════════════════")
    print("For ~100-200 images (testing purposes):\n")
    print("  from google.colab import files")
    print("  import zipfile")
    print("  uploaded = files.upload()  # Select your images.zip")
    print("  !unzip images.zip -d data/real_256/")
    print()

    print("═══════════════════════════════════════════════════════════")
    print("OPTION 4: Use any face dataset")
    print("═══════════════════════════════════════════════════════════")
    print("Requirements:")
    print("  ✓ Minimum 100 images (1000+ recommended)")
    print("  ✓ 256x256 resolution (or will be auto-resized)")
    print("  ✓ Face-centered images")
    print("  ✓ JPG or PNG format")
    print(f"  ✓ Place in: {output_dir}")
    print()

    print(f"{'='*60}")
    print("After downloading, verify with:")
    print("  python src/download_ffhq.py --verify")
    print("Or in Colab:")
    print("  !python src/download_ffhq.py --verify")
    print(f"{'='*60}\n")

    return False


def verify_dataset(data_dir, min_images=100):
    """Verify that dataset has sufficient images"""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        print(f"⚠ Directory not found: {data_dir}")
        return False

    image_files = list(data_dir.glob("*.png")) + list(data_dir.glob("*.jpg")) + list(data_dir.glob("*.jpeg"))
    count = len(image_files)

    print(f"\n{'='*60}")
    print(f"Dataset Verification")
    print(f"{'='*60}")
    print(f"Directory: {data_dir}")
    print(f"Images found: {count}")
    print(f"Minimum required: {min_images}")

    if count >= min_images:
        print(f"✓ Dataset verification passed!")
        print(f"{'='*60}\n")
        return True
    else:
        print(f"⚠ Insufficient images (need {min_images - count} more)")
        print(f"{'='*60}\n")
        return False


def manual_upload_instructions():
    """Print instructions for manual upload in Colab"""
    print(f"\n{'='*60}")
    print(f"Manual Upload Instructions (Google Colab)")
    print(f"{'='*60}")
    print(f"""
1. Prepare FFHQ images locally:
   - Download from: https://github.com/NVlabs/ffhq-dataset
   - Or use your own face images dataset
   - Minimum 100 images recommended for reliable metrics

2. Create a ZIP file:
   - Compress all images into a single .zip file
   - Name it: ffhq_real.zip

3. Upload to Google Colab:
   - Run this code in a cell:

   from google.colab import files
   import zipfile

   uploaded = files.upload()  # Select ffhq_real.zip

   with zipfile.ZipFile('ffhq_real.zip', 'r') as zip_ref:
       zip_ref.extractall('data/real_256')

   print('✓ Upload complete!')

4. Verify:
   !ls data/real_256 | wc -l

{'='*60}\n""")


def main():
    parser = argparse.ArgumentParser(description="Download FFHQ dataset for evaluation")
    parser.add_argument("--output_dir", type=str, default="data/real_256",
                        help="Output directory for images")
    parser.add_argument("--count", type=int, default=500,
                        help="Number of images to download")
    parser.add_argument("--method", type=str, default="samples",
                        choices=["samples", "kaggle", "instructions"],
                        help="Download method: samples (fast, 1k images), kaggle (full dataset), instructions (manual)")
    parser.add_argument("--verify", action="store_true",
                        help="Only verify existing dataset")

    args = parser.parse_args()

    if args.verify:
        verify_dataset(args.output_dir)
        return

    if args.method == "samples":
        success = download_ffhq_samples(args.output_dir, args.count)
    elif args.method == "kaggle":
        success = download_ffhq_thumbnails(args.output_dir, args.count)
    elif args.method == "instructions":
        manual_upload_instructions()
        return
    else:
        print(f"⚠ Unknown method: {args.method}")
        return

    if success:
        verify_dataset(args.output_dir)


if __name__ == "__main__":
    main()
