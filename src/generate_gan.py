import argparse
import os
import sys
import time
from pathlib import Path

# MUST set this BEFORE importing torch to disable custom CUDA ops
os.environ['TORCH_EXTENSIONS_DIR'] = str(Path(__file__).parent.parent / '.torch_extensions')
os.environ['PYOPENCL_NO_CACHE'] = '1'
# Disable StyleGAN3 custom CUDA ops (fallback to PyTorch ops)
os.environ['NVIDIA_STYLEGAN3_FORCE_CPU_OPS'] = '1'

import torch

from config import ensure_dir, load_config
from utils_io import save_batch_images, set_seed, write_json


def load_stylegan(model_path, device):
    # Add stylegan3 to path if it exists locally
    stylegan3_path = Path(__file__).parent.parent / "stylegan3"

    # Debug: print path info
    print(f"Looking for StyleGAN3 at: {stylegan3_path}")
    print(f"Path exists: {stylegan3_path.exists()}")

    if stylegan3_path.exists():
        stylegan3_str = str(stylegan3_path.resolve())
        if stylegan3_str not in sys.path:
            sys.path.insert(0, stylegan3_str)
            print(f"Added to sys.path: {stylegan3_str}")
    else:
        print(f"WARNING: StyleGAN3 path not found!")
        print(f"Current working directory: {Path.cwd()}")
        print(f"Script location: {Path(__file__).resolve()}")

    try:
        import legacy  # from stylegan2-ada-pytorch or stylegan3
        import dnnlib

        # Disable custom ops by patching torch_utils.ops modules
        try:
            from torch_utils import ops
            # Patch bias_act to never use cuda impl
            if hasattr(ops, 'bias_act'):
                original_bias_act = ops.bias_act.bias_act
                def patched_bias_act(x, b=None, dim=1, act='linear', alpha=None, gain=None, clamp=None, impl='ref'):
                    # Force reference implementation
                    return original_bias_act(x, b, dim, act, alpha, gain, clamp, impl='ref')
                ops.bias_act.bias_act = patched_bias_act

            # Patch upfirdn2d to never use cuda impl
            if hasattr(ops, 'upfirdn2d'):
                original_upfirdn2d = ops.upfirdn2d.upfirdn2d
                def patched_upfirdn2d(x, f, up=1, down=1, padding=0, flip_filter=False, gain=1, impl='ref'):
                    # Force reference implementation
                    return original_upfirdn2d(x, f, up, down, padding, flip_filter, gain, impl='ref')
                ops.upfirdn2d.upfirdn2d = patched_upfirdn2d

            print("✓ Custom CUDA ops disabled, using reference implementations")
        except Exception as e:
            print(f"Warning: Could not patch custom ops: {e}")
    except ImportError as exc:
        print(f"\nImport failed. Current sys.path:")
        for p in sys.path[:5]:
            print(f"  - {p}")
        raise SystemExit(
            f"\nMissing StyleGAN repo. Add stylegan3 or stylegan2-ada-pytorch to PYTHONPATH.\n"
            f"Example: git clone https://github.com/NVlabs/stylegan3\n"
            f"Error: {exc}"
        ) from exc

    print(f"Loading StyleGAN3 model from {model_path}...")
    with dnnlib.util.open_url(model_path) as f:
        network = legacy.load_network_pkl(f)

    # Use GPU if available, CPU as fallback
    G = network["G_ema"].to(device)

    return G


def generate(cfg):
    # Use GPU if available, CPU as fallback
    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    set_seed(cfg["seed"])

    out_dir = Path(cfg["output_dir"]) / "samples"
    ensure_dir(out_dir)

    if cfg["backend"] not in {"stylegan2_ada_pytorch", "stylegan3"}:
        raise SystemExit(f"Unsupported GAN backend: {cfg['backend']}")

    G = load_stylegan(cfg["model_path"], device)
    G.eval()

    num_samples = int(cfg["num_samples"])
    batch_size = int(cfg["batch_size"])
    truncation_psi = float(cfg.get("truncation_psi", 1.0))

    print(f"\n{'='*60}")
    print(f"Starting GAN image generation")
    print(f"{'='*60}")
    print(f"Total samples to generate: {num_samples}")
    print(f"Batch size: {batch_size}")
    print(f"Truncation PSI: {truncation_psi}")
    print(f"Output directory: {out_dir}")
    print(f"{'='*60}\n")

    produced = 0
    t_start = time.perf_counter()
    while produced < num_samples:
        cur = min(batch_size, num_samples - produced)
        batch_start = time.perf_counter()
        z = torch.randn([cur, G.z_dim], device=device)
        c = None
        with torch.no_grad():
            imgs = G(z, c, truncation_psi=truncation_psi, noise_mode="const")
        imgs = (imgs + 1) / 2.0
        save_batch_images(imgs, out_dir, produced)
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
            "backend": cfg["backend"],
            "model_path": cfg["model_path"],
            "num_samples": num_samples,
            "total_seconds": total_s,
            "seconds_per_image": total_s / num_samples,
            "images_per_second": imgs_per_s,
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    generate(cfg)


if __name__ == "__main__":
    main()
