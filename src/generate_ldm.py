import argparse
import time
from pathlib import Path

import torch
from torchvision.transforms.functional import to_tensor
from PIL import Image

from config import ensure_dir, load_config
from utils_io import save_batch_images, set_seed, write_json


def generate_ldm(cfg, device, out_dir):
    """
    Generate images using Latent Diffusion Model (LDM) from CompVis/Stability AI.
    Uses Stable Diffusion's VAE + UNet for high-quality face generation.
    """
    try:
        from diffusers import AutoencoderKL, UNet2DModel, DDIMScheduler
    except ImportError:
        raise SystemExit(
            "Missing diffusers library. Install with: pip install diffusers"
        )

    num_samples = int(cfg["num_samples"])
    batch_size = int(cfg["batch_size"])
    image_size = int(cfg["image_size"])

    # LDM Configuration
    model_id = cfg.get("model_id", "CompVis/ldm-celebahq-256")
    num_inference_steps = cfg.get("num_inference_steps", 200)
    guidance_scale = cfg.get("guidance_scale", 1.0)  # Unconditional by default

    print(f"\n{'='*60}")
    print(f"Loading Latent Diffusion Model: {model_id}")
    print(f"{'='*60}")
    print(f"Image size: {image_size}x{image_size}")
    print(f"Inference steps: {num_inference_steps}")
    print(f"Device: {device}")
    print(f"{'='*60}\n")

    # Determine torch dtype and device for generator
    use_fp16 = device == "cuda"
    torch_dtype = torch.float16 if use_fp16 else torch.float32

    # Important: Generator device must match model device
    # LDMPipeline might place model on CPU internally, so we need to check after loading
    generator_device = torch.device("cpu")  # Will be updated after pipe is loaded

    # Load model components
    use_sd = False
    try:
        from diffusers import LDMPipeline

        # Try to load as LDM pipeline first
        print("Attempting to load CompVis LDM pipeline...")
        pipe = LDMPipeline.from_pretrained(model_id, torch_dtype=torch_dtype)
        pipe = pipe.to(device)

        # Detect actual device of the model - MUST be torch.device object, not string
        if hasattr(pipe, 'unet'):
            generator_device = next(pipe.unet.parameters()).device
        print(f"✓ LDM loaded on device: {generator_device}")

    except Exception as e:
        print(f"Could not load as LDMPipeline: {e}")
        print("Trying alternative loading method...")

        # Alternative: Load from Stable Diffusion components
        try:
            from diffusers import StableDiffusionPipeline

            # Use SD 1.5 as base (has excellent face generation)
            sd_model_id = cfg.get("sd_model_id", "runwayml/stable-diffusion-v1-5")
            print(f"Loading Stable Diffusion: {sd_model_id}...")
            pipe = StableDiffusionPipeline.from_pretrained(
                sd_model_id,
                torch_dtype=torch_dtype,
                safety_checker=None,  # Disable for pure generation
                requires_safety_checker=False
            )
            pipe = pipe.to(device)

            # Detect actual device of the model - MUST be torch.device object, not string
            if hasattr(pipe, 'unet'):
                generator_device = next(pipe.unet.parameters()).device
            print(f"✓ SD loaded on device: {generator_device}")

            # Set to unconditional mode
            use_sd = True

        except Exception as e2:
            raise SystemExit(f"Failed to load LDM or SD model: {e2}")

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

    # Save progress periodically
    progress_file = Path(cfg["output_dir"]) / "progress.json"

    # For SD-based generation, use face-focused prompts
    face_prompts = [
        "a portrait photo of a person, high quality, detailed face",
        "professional headshot photo, neutral expression, studio lighting",
        "close-up portrait photograph, natural lighting, sharp focus",
        "face portrait, photorealistic, high resolution",
        "neutral face portrait, professional photography",
    ]

    while produced < num_samples:
        cur = min(batch_size, num_samples - produced)
        batch_start = time.perf_counter()

        with torch.no_grad():
            try:
                # Create generator on correct device (convert torch.device to string for torch.Generator)
                gen_device_str = str(generator_device).split(':')[0]  # "cuda:0" -> "cuda"
                generator = torch.Generator(device=gen_device_str).manual_seed(cfg["seed"] + produced)

                print(f"DEBUG: Model device: {generator_device}, Generator device: {gen_device_str}")

                # Try LDM pipeline first
                if hasattr(pipe, 'unet') and not hasattr(pipe, 'text_encoder'):
                    # Pure LDM pipeline
                    images = pipe(
                        batch_size=cur,
                        num_inference_steps=num_inference_steps,
                        generator=generator,
                    ).images
                else:
                    # SD-based pipeline - use minimal prompts for face generation
                    prompt = face_prompts[produced % len(face_prompts)]
                    images = pipe(
                        prompt=[prompt] * cur,
                        num_inference_steps=num_inference_steps,
                        guidance_scale=guidance_scale,
                        height=image_size,
                        width=image_size,
                        generator=generator,
                    ).images

                # Convert PIL images to tensor
                batch = torch.stack([to_tensor(img) for img in images])
                save_batch_images(batch, out_dir, produced)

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
