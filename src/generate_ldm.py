import argparse
import time
from pathlib import Path

import torch

from config import ensure_dir, load_config
from utils_io import save_batch_images, set_seed, write_json


def generate_ldm(cfg, device, out_dir):
    try:
        from diffusers import AutoencoderKL, UNet2DModel, DDIMScheduler
    except ImportError:
        raise SystemExit(
            "Missing diffusers library. Install with: pip install diffusers"
        )

    num_samples = int(cfg["num_samples"])
    batch_size = int(cfg["batch_size"])
    image_size = int(cfg["image_size"])

    model_id = cfg.get("model_id", "CompVis/ldm-celebahq-256")
    num_inference_steps = cfg.get("num_inference_steps", 200)
    guidance_scale = cfg.get("guidance_scale", 1.0)
    scheduler_type = cfg.get("scheduler", "DDIM")  # DDIM, PNDM, or DPMSolverMultistep

    print(f"\n{'='*60}")
    print(f"Loading Latent Diffusion Model: {model_id}")
    print(f"{'='*60}")
    print(f"Image size: {image_size}x{image_size}")
    print(f"Inference steps: {num_inference_steps}")
    print(f"Scheduler: {scheduler_type}")
    print(f"Device: {device}")
    print(f"{'='*60}\n")

    torch_dtype = torch.float32
    print(f"Using float32 for CompVis LDM (float16 causes type mismatches)")

    print("Loading CompVis LDM for unconditional generation...")
    print("Using official DiffusionPipeline from Hugging Face")
    try:
        from diffusers import DiffusionPipeline
        print(f"Model: {model_id}")

        pipe = DiffusionPipeline.from_pretrained(model_id)
        pipe = pipe.to(device)

        if device == "cuda":
            try:
                pipe.enable_attention_slicing()
                print("✓ Attention slicing enabled (saves memory)")
            except:
                pass

        print(f"✓ CompVis LDM loaded successfully on {device}")

    except Exception as e:
        raise SystemExit(f"Failed to load CompVis LDM model: {e}")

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
    print(f"Starting LDM image generation")
    print(f"{'='*60}")
    print(f"Total samples to generate: {num_samples}")
    print(f"Starting from: {starting_count}")
    print(f"Remaining: {num_samples - starting_count}")
    print(f"Batch size: {batch_size}")
    print(f"Output directory: {out_dir}")
    print(f"{'='*60}\n")

    produced = starting_count
    t_start = time.perf_counter()

    progress_file = Path(cfg["output_dir"]) / "progress.json"

    # CompVis LDM is unconditional (no prompts)
    print("\nUsing unconditional generation (no prompts)\n")

    while produced < num_samples:
        cur = min(batch_size, num_samples - produced)
        batch_start = time.perf_counter()

        with torch.no_grad():
            try:
                # Generate each image individually with unique seed for better diversity
                batch_images = []
                for i in range(cur):
                    # Create unique generator for each image
                    # Use absolute index to ensure unique seeds even when resuming
                    img_seed = cfg["seed"] + produced + i

                    # CompVis LDM requires CPU generator
                    generator = torch.Generator(device="cpu").manual_seed(img_seed)

                    # CompVis LDM generation (unconditional)
                    # Official Hugging Face implementation from https://huggingface.co/CompVis/ldm-celebahq-256
                    result = pipe(num_inference_steps=num_inference_steps, generator=generator)

                    # Extract image from ImagePipelineOutput
                    image = result.images[0]

                    # Ensure image is in RGB mode
                    if image.mode != 'RGB':
                        print(f"Warning: Converting from {image.mode} to RGB")
                        image = image.convert('RGB')

                    batch_images.append(image)

                # Save PIL images directly
                for i, pil_img in enumerate(batch_images):
                    fname = out_dir / f"{produced + i:06d}.png"
                    pil_img.save(fname)

            except Exception as e:
                print(f"Error generating batch: {e}")
                print("Skipping this batch...")
                continue

        batch_time = time.perf_counter() - batch_start
        produced += cur

        # Save progress after each batch
        elapsed = time.perf_counter() - t_start
        remaining_images = num_samples - produced
        time_per_image = elapsed / (produced - starting_count) if produced > starting_count else 0
        estimated_remaining = time_per_image * remaining_images if time_per_image > 0 else None

        write_json(
            progress_file,
            {
                "produced": produced,
                "target": num_samples,
                "percent": f"{100 * produced / num_samples:.1f}%",
                "elapsed_seconds": elapsed,
                "estimated_remaining_seconds": estimated_remaining,
                "estimated_remaining_hours": estimated_remaining / 3600 if estimated_remaining else None,
            },
        )

        print(f"[{produced}/{num_samples}] Generated batch of {cur} images in {batch_time:.2f}s ({cur/batch_time:.2f} img/s)")
        if estimated_remaining:
            print(f"  Estimated time remaining: {estimated_remaining/3600:.1f} hours")

    t_end = time.perf_counter()

    total_s = max(t_end - t_start, 1e-9)
    imgs_per_s = (produced - starting_count) / total_s if produced > starting_count else 0

    print(f"\n{'='*60}")
    print(f"Generation complete!")
    print(f"{'='*60}")
    print(f"Total images: {produced}")
    print(f"Generated this session: {produced - starting_count}")
    print(f"Total time: {total_s:.2f}s ({total_s/3600:.2f} hours)")
    if produced > starting_count:
        print(f"Average: {total_s/(produced - starting_count):.2f}s per image ({imgs_per_s:.2f} img/s)")
    print(f"Images saved to: {out_dir}")
    print(f"{'='*60}\n")

    write_json(
        Path(cfg["output_dir"]) / "meta.json",
        {
            "backend": "ldm",
            "model_id": model_id,
            "num_samples": produced,
            "num_inference_steps": num_inference_steps,
            "total_seconds": total_s,
            "seconds_per_image": total_s / (produced - starting_count) if produced > starting_count else 0,
            "images_per_second": imgs_per_s,
            "resumed_from": starting_count,
        },
    )

    # Clean up progress file
    if progress_file.exists():
        progress_file.unlink()


def generate(cfg):
    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    set_seed(cfg["seed"])

    out_dir = Path(cfg["output_dir"]) / "samples"
    ensure_dir(out_dir)

    backend = cfg.get("backend", "ldm")
    if backend == "ldm":
        generate_ldm(cfg, device, out_dir)
    else:
        raise SystemExit(f"Unsupported backend: {backend}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    generate(cfg)


if __name__ == "__main__":
    main()
