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

    print(f"\n{'='*60}")
    print(f"Starting Diffusion image generation")
    print(f"{'='*60}")
    print(f"Total samples to generate: {num_samples}")
    print(f"Batch size: {batch_size}")
    print(f"Image size: {cfg['image_size']}")
    print(f"Output directory: {out_dir}")
    print(f"{'='*60}\n")

    produced = 0
    t_start = time.perf_counter()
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
        print(f"[{produced}/{num_samples}] Generated batch of {cur} images in {batch_time:.2f}s ({cur/batch_time:.2f} img/s)")
    t_end = time.perf_counter()

    total_s = max(t_end - t_start, 1e-9)
    imgs_per_s = num_samples / total_s

    print(f"\n{'='*60}")
    print(f"Generation complete!")
    print(f"{'='*60}")
    print(f"Total images: {num_samples}")
    print(f"Total time: {total_s:.2f}s")
    print(f"Average: {total_s/num_samples:.2f}s per image ({imgs_per_s:.2f} img/s)")
    print(f"Images saved to: {out_dir}")
    print(f"{'='*60}\n")

    write_json(
        Path(cfg["output_dir"]) / "meta.json",
        {
            "backend": "guided_diffusion",
            "checkpoint": cfg["gd_checkpoint"],
            "num_samples": num_samples,
            "total_seconds": max(t_end - t_start, 1e-9),
            "seconds_per_image": max(t_end - t_start, 1e-9) / num_samples,
            "images_per_second": num_samples / max(t_end - t_start, 1e-9),
        },
    )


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
