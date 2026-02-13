"""
Progress Monitoring Tool

Quick check of generation progress and status.
"""

import argparse
import json
from pathlib import Path
from datetime import timedelta


def format_time(seconds):
    """Format seconds into human-readable time"""
    if seconds is None:
        return "N/A"
    return str(timedelta(seconds=int(seconds)))


def check_progress(results_dir):
    """Check progress of image generation"""
    results_dir = Path(results_dir)

    print(f"\n{'='*70}")
    print(f"PROGRESS REPORT")
    print(f"{'='*70}\n")

    # Check all subdirectories
    found_any = False

    for exp_dir in sorted(results_dir.glob("*")):
        if not exp_dir.is_dir():
            continue

        samples_dir = exp_dir / "samples"
        progress_file = exp_dir / "progress.json"
        meta_file = exp_dir / "meta.json"

        if not samples_dir.exists():
            continue

        found_any = True

        # Count images
        image_files = list(samples_dir.glob("*.png")) + list(samples_dir.glob("*.jpg"))
        image_count = len(image_files)

        print(f"📁 {exp_dir.name}")
        print(f"   Images: {image_count}")

        # Check progress file
        if progress_file.exists():
            try:
                with open(progress_file) as f:
                    progress = json.load(f)

                produced = progress.get("produced", image_count)
                target = progress.get("target", "?")
                percent = progress.get("percent", "?")
                elapsed = progress.get("elapsed_seconds")
                remaining = progress.get("estimated_remaining_seconds")

                print(f"   Progress: {produced}/{target} ({percent})")
                print(f"   Elapsed: {format_time(elapsed)}")
                print(f"   Estimated remaining: {format_time(remaining)}")
                print(f"   Status: 🔄 IN PROGRESS")

            except Exception as e:
                print(f"   ⚠️ Error reading progress.json: {e}")

        # Check meta file
        elif meta_file.exists():
            try:
                with open(meta_file) as f:
                    meta = json.load(f)

                total_time = meta.get("total_seconds")
                img_per_sec = meta.get("images_per_second")
                resumed_from = meta.get("resumed_from", 0)

                print(f"   Total time: {format_time(total_time)}")
                if img_per_sec:
                    print(f"   Speed: {img_per_sec:.2f} img/s")
                if resumed_from > 0:
                    print(f"   Resumed from: {resumed_from} images")
                print(f"   Status: ✅ COMPLETE")

            except Exception as e:
                print(f"   ⚠️ Error reading meta.json: {e}")
        else:
            print(f"   Status: 📊 COUNTING IMAGES ONLY")

        # Disk usage
        total_size = sum(f.stat().st_size for f in samples_dir.glob("*") if f.is_file())
        print(f"   Size: {total_size / (1024**2):.1f} MB")
        print()

    if not found_any:
        print("⚠️ No results found in", results_dir)
        print("   Make sure you've run generation scripts first.")

    print(f"{'='*70}\n")


def check_specific(progress_file):
    """Check specific progress file"""
    progress_file = Path(progress_file)

    if not progress_file.exists():
        print(f"⚠️ File not found: {progress_file}")
        return

    try:
        with open(progress_file) as f:
            progress = json.load(f)

        print(f"\n{'='*70}")
        print(f"PROGRESS FILE: {progress_file.name}")
        print(f"{'='*70}\n")
        print(json.dumps(progress, indent=2))
        print(f"\n{'='*70}\n")

    except Exception as e:
        print(f"⚠️ Error reading file: {e}")


def summary(results_dir):
    """Quick summary"""
    results_dir = Path(results_dir)

    total_images = 0
    total_size = 0
    experiments = []

    for exp_dir in sorted(results_dir.glob("*")):
        if not exp_dir.is_dir():
            continue

        samples_dir = exp_dir / "samples"
        if not samples_dir.exists():
            continue

        image_files = list(samples_dir.glob("*.png")) + list(samples_dir.glob("*.jpg"))
        image_count = len(image_files)
        size = sum(f.stat().st_size for f in samples_dir.glob("*") if f.is_file())

        total_images += image_count
        total_size += size
        experiments.append((exp_dir.name, image_count, size))

    print(f"\n{'='*70}")
    print(f"SUMMARY")
    print(f"{'='*70}\n")
    print(f"Total experiments: {len(experiments)}")
    print(f"Total images: {total_images}")
    print(f"Total size: {total_size / (1024**2):.1f} MB")
    print()

    if experiments:
        print("Breakdown:")
        for name, count, size in experiments:
            print(f"  • {name}: {count} images ({size / (1024**2):.1f} MB)")

    print(f"\n{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(description="Check generation progress")
    parser.add_argument("--results_dir", type=str, default="results",
                        help="Results directory")
    parser.add_argument("--file", type=str,
                        help="Check specific progress.json file")
    parser.add_argument("--summary", action="store_true",
                        help="Show summary only")

    args = parser.parse_args()

    if args.file:
        check_specific(args.file)
    elif args.summary:
        summary(args.results_dir)
    else:
        check_progress(args.results_dir)


if __name__ == "__main__":
    main()
