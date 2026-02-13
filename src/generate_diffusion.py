import argparse
import time
from pathlib import Path

import torch
from torchvision.transforms.functional import to_tensor

from config import ensure_dir, load_config
from utils_io import save_batch_images, set_seed, write_json


def generate_diffusers(cfg, device, out_dir):
    from diffusers import DDPMPipeline

    model_id = cfg["model_id"]
    revision = cfg.get("revision")
    dtype = cfg.get("dtype", "fp16")
    if device == "cpu":
        torch_dtype = torch.float32
    else:
        torch_dtype = torch.float16 if dtype == "fp16" else torch.float32

    pipe = DDPMPipeline.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=torch_dtype,
    )
    pipe = pipe.to(device)

    num_samples = int(cfg["num_samples"])
    batch_size = int(cfg["batch_size"])

    produced = 0
    t_start = time.perf_counter()
    while produced < num_samples:
        cur = min(batch_size, num_samples - produced)
        with torch.no_grad():
            images = pipe(batch_size=cur).images
        batch = torch.stack([to_tensor(img) for img in images])
        save_batch_images(batch, out_dir, produced)
        produced += cur
    t_end = time.perf_counter()

    write_json(
        Path(cfg["output_dir"]) / "meta.json",
        {
            "backend": "diffusers",
            "model_id": model_id,
            "num_samples": num_samples,
            "total_seconds": max(t_end - t_start, 1e-9),
            "seconds_per_image": max(t_end - t_start, 1e-9) / num_samples,
            "images_per_second": num_samples / max(t_end - t_start, 1e-9),
        },
    )


def generate_guided_diffusion(cfg, device, out_dir):
    try:
        from guided_diffusion import script_util
    except Exception as exc:
        raise SystemExit(
            "Missing guided-diffusion. Add it to PYTHONPATH or install it.\n"
            "Example: git clone https://github.com/openai/guided-diffusion"
        ) from exc

    num_samples = int(cfg["num_samples"])
    batch_size = int(cfg["batch_size"])

    checkpoint_path = Path(cfg["gd_checkpoint"])

    # Validate checkpoint file exists and is not empty
    if not checkpoint_path.exists():
        raise SystemExit(f"ERROR: Checkpoint file not found: {checkpoint_path}")

    if checkpoint_path.stat().st_size == 0:
        raise SystemExit(f"ERROR: Checkpoint file is empty: {checkpoint_path}")

    print(f"Loading Guided Diffusion model from {checkpoint_path}...")
    print(f"Checkpoint file size: {checkpoint_path.stat().st_size / (1024**2):.2f} MB")

    defaults = script_util.model_and_diffusion_defaults()
    overrides = cfg.get("gd_config", {})
    defaults.update(overrides)

    model, diffusion = script_util.create_model_and_diffusion(**defaults)

    try:
        model.load_state_dict(torch.load(str(checkpoint_path), map_location="cpu"))
    except RuntimeError as e:
        if "central directory" in str(e) or "zip archive" in str(e):
            raise SystemExit(
                f"ERROR: Checkpoint file is corrupted or incomplete: {checkpoint_path}\n"
                f"Please re-download the checkpoint file.\n"
                f"The file may have been interrupted during download or corrupted during transfer."
            ) from e
        raise

    model.to(device)
    model.eval()

    # Check for existing images to resume generation
    existing_images = sorted([p for p in out_dir.glob("*.png")])
    starting_count = len(existing_images)

    if starting_count > 0:
        print(f"\n{'='*60}")
        print(f"⚠️ RESUMING GENERATION")
        print(f"{'='*60}")
        print(f"Found {starting_count} existing images")
        print(f"Will generate {num_samples - starting_count} more images")
        print(f"{'='*60}\n")

        if starting_count >= num_samples:
            print(f"✓ Already have {starting_count} images (target: {num_samples})")
            print(f"Skipping generation!")
            return

    print(f"\n{'='*60}")
    print(f"Starting Diffusion image generation")
    print(f"{'='*60}")
    print(f"Total samples to generate: {num_samples}")
    print(f"Starting from: {starting_count}")
    print(f"Remaining: {num_samples - starting_count}")
    print(f"Batch size: {batch_size}")
    print(f"Image size: {cfg['image_size']}")
    print(f"Output directory: {out_dir}")
    print(f"{'='*60}\n")

    produced = starting_count
    t_start = time.perf_counter()

    # Save progress periodically
    progress_file = Path(cfg["output_dir"]) / "progress.json"

    while produced < num_samples:
        cur = min(batch_size, num_samples - produced)
        batch_start = time.perf_counter()
        with torch.no_grad():
            # For class-conditional models, provide dummy class labels (all zeros for unconditional generation)
            model_kwargs = {}
            if defaults.get("class_cond"):
                classes = torch.zeros(cur, dtype=torch.long, device=device)
                model_kwargs["y"] = classes

            print(f"Generating batch {produced//batch_size + 1} ({cur} images)...")
            sample = diffusion.p_sample_loop(
                model,
                (cur, 3, cfg["image_size"], cfg["image_size"]),
                clip_denoised=True,
                model_kwargs=model_kwargs,
                progress=True,  # Enable progress bar
            )
        sample = (sample + 1) / 2.0
        save_batch_images(sample, out_dir, produced)
        batch_time = time.perf_counter() - batch_start
        produced += cur

        # Save progress after each batch
        elapsed = time.perf_counter() - t_start
        write_json(
            progress_file,
            {
                "produced": produced,
                "target": num_samples,
                "percent": f"{100 * produced / num_samples:.1f}%",
                "elapsed_seconds": elapsed,
                "estimated_remaining_seconds": (elapsed / (produced - starting_count)) * (num_samples - produced) if produced > starting_count else None,
            },
        )

        print(f"[{produced}/{num_samples}] Generated batch of {cur} images in {batch_time:.2f}s ({cur/batch_time:.2f} img/s)")

    t_end = time.perf_counter()

    total_s = max(t_end - t_start, 1e-9)
    imgs_per_s = (produced - starting_count) / total_s if produced > starting_count else 0

    print(f"\n{'='*60}")
    print(f"Generation complete!")
    print(f"{'='*60}")
    print(f"Total images: {produced}")
    print(f"Generated this session: {produced - starting_count}")
    print(f"Total time: {total_s:.2f}s")
    if produced > starting_count:
        print(f"Average: {total_s/(produced - starting_count):.2f}s per image ({imgs_per_s:.2f} img/s)")
    print(f"Images saved to: {out_dir}")
    print(f"{'='*60}\n")

    write_json(
        Path(cfg["output_dir"]) / "meta.json",
        {
            "backend": "guided_diffusion",
            "checkpoint": cfg["gd_checkpoint"],
            "num_samples": produced,
            "total_seconds": max(t_end - t_start, 1e-9),
            "seconds_per_image": max(t_end - t_start, 1e-9) / (produced - starting_count) if produced > starting_count else 0,
            "images_per_second": (produced - starting_count) / max(t_end - t_start, 1e-9) if produced > starting_count else 0,
            "resumed_from": starting_count,
        },
    )

    # Clean up progress file
    if progress_file.exists():
        progress_file.unlink()


def generate(cfg):
    # Force CPU if GPU has insufficient memory for diffusion models
    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    set_seed(cfg["seed"])

    out_dir = Path(cfg["output_dir"]) / "samples"
    ensure_dir(out_dir)

    backend = cfg.get("backend", "diffusers")
    if backend == "diffusers":
        generate_diffusers(cfg, device, out_dir)
    elif backend == "guided_diffusion":
        generate_guided_diffusion(cfg, device, out_dir)
    else:
        raise SystemExit(f"Unsupported diffusion backend: {backend}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    generate(cfg)


if __name__ == "__main__":
    main()
