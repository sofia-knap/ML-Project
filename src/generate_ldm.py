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
    scheduler_type = cfg.get("scheduler", "DDIM")  # DDIM, PNDM, or DPMSolverMultistep

    print(f"\n{'='*60}")
    print(f"Loading Latent Diffusion Model: {model_id}")
    print(f"{'='*60}")
    print(f"Image size: {image_size}x{image_size}")
    print(f"Inference steps: {num_inference_steps}")
    print(f"Scheduler: {scheduler_type}")
    print(f"Device: {device}")
    print(f"{'='*60}\n")

    # Determine which model to use based on config
    sd_model_id = cfg.get("sd_model_id", None)
    use_sd = sd_model_id is not None  # Use SD if sd_model_id is specified

    # Determine torch dtype based on model type
    # Note: CompVis LDM has issues with float16, use float32
    if use_sd:
        # Stable Diffusion works well with float16
        use_fp16 = device == "cuda"
        torch_dtype = torch.float16 if use_fp16 else torch.float32
    else:
        # CompVis LDM: use float32 to avoid mixed precision errors
        torch_dtype = torch.float32
        print(f"Using float32 for CompVis LDM (float16 causes type mismatches)")

    if use_sd:
        # Use Stable Diffusion (text-conditional)
        print("Loading Stable Diffusion for text-conditional generation...")
        try:
            from diffusers import StableDiffusionPipeline
            print(f"Model: {sd_model_id}")

            pipe = StableDiffusionPipeline.from_pretrained(
                sd_model_id,
                torch_dtype=torch_dtype,
                safety_checker=None,  # Disable for pure generation
                requires_safety_checker=False
            )
            pipe = pipe.to(device)

            # Enable memory optimizations for Colab
            if device == "cuda":
                try:
                    pipe.enable_attention_slicing()
                    print("✓ Attention slicing enabled (saves memory)")
                except:
                    pass

            print(f"✓ Stable Diffusion loaded successfully on {device}")

        except Exception as e:
            raise SystemExit(f"Failed to load Stable Diffusion model: {e}")
    else:
        # Use CompVis LDM (unconditional)
        print("Loading CompVis LDM for unconditional generation...")
        try:
            from diffusers import LDMPipeline
            print(f"Model: {model_id}")

            pipe = LDMPipeline.from_pretrained(
                model_id,
                torch_dtype=torch_dtype
            )
            pipe = pipe.to(device)

            # Configure scheduler for better color quality
            if scheduler_type != "DDIM":
                print(f"Switching scheduler from DDIM to {scheduler_type}...")
                if scheduler_type == "PNDM":
                    from diffusers import PNDMScheduler
                    pipe.scheduler = PNDMScheduler.from_config(pipe.scheduler.config)
                    print("✓ PNDM scheduler loaded (better color stability)")
                elif scheduler_type == "DPMSolverMultistep":
                    from diffusers import DPMSolverMultistepScheduler
                    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
                    print("✓ DPM-Solver++ scheduler loaded (faster convergence)")
                else:
                    print(f"⚠ Unknown scheduler '{scheduler_type}', using default DDIM")

            # Enable memory optimizations for Colab
            if device == "cuda":
                try:
                    pipe.enable_attention_slicing()
                    print("✓ Attention slicing enabled (saves memory)")
                except:
                    pass

            print(f"✓ CompVis LDM loaded successfully on {device}")

        except Exception as e:
            raise SystemExit(f"Failed to load CompVis LDM model: {e}")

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

    # Configure prompts based on model type
    if use_sd:
        # Stable Diffusion uses text prompts
        # Use minimal prompt for fair comparison with unconditional StyleGAN3
        base_prompt = "a photo of a person's face"
        negative_prompt = ""  # No negative prompt for fairness
        print(f"\nUsing minimal prompt: '{base_prompt}'")
        print(f"No negative prompt (for fair comparison)\n")
    else:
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

                    # CRITICAL: CompVis LDM requires CPU generator, but Stable Diffusion can use CUDA
                    # The key is to use unique seeds for each image
                    if use_sd:
                        # Stable Diffusion can use device-specific generator
                        generator = torch.Generator(device=device).manual_seed(img_seed)
                    else:
                        # CompVis LDM requires CPU generator
                        generator = torch.Generator(device="cpu").manual_seed(img_seed)

                    # Generate single image
                    if use_sd:
                        # Stable Diffusion generation (text-conditional)
                        image = pipe(
                            prompt=base_prompt,
                            negative_prompt=negative_prompt,
                            num_inference_steps=num_inference_steps,
                            guidance_scale=guidance_scale,
                            height=image_size,
                            width=image_size,
                            generator=generator,
                        ).images[0]
                    else:
                        # CompVis LDM generation (unconditional)
                        # CRITICAL: Pass generator to ensure different images each time
                        image = pipe(
                            batch_size=1,
                            num_inference_steps=num_inference_steps,
                            generator=generator,
                            output_type="pil"
                        ).images[0]

                    # Ensure image is in RGB mode
                    if image.mode != 'RGB':
                        print(f"Warning: Converting from {image.mode} to RGB")
                        image = image.convert('RGB')

                    # Color correction for LDM (optional, can be toggled in config)
                    if cfg.get("apply_color_correction", False):
                        import numpy as np
                        from PIL import ImageEnhance

                        # Convert to numpy for analysis
                        img_array = np.array(image).astype(np.float32)

                        # Check for color cast by analyzing channel means
                        r_mean, g_mean, b_mean = img_array.mean(axis=(0,1))

                        # If green channel is significantly higher, reduce it
                        if g_mean > r_mean * 1.1 and g_mean > b_mean * 1.1:
                            print(f"  Detected green cast (R:{r_mean:.1f}, G:{g_mean:.1f}, B:{b_mean:.1f}), correcting...")
                            # Reduce green channel proportionally
                            correction_factor = (r_mean + b_mean) / (2 * g_mean)
                            img_array[:,:,1] = img_array[:,:,1] * correction_factor
                            img_array = np.clip(img_array, 0, 255).astype(np.uint8)
                            image = Image.fromarray(img_array)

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
