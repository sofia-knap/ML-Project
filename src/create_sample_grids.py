import os
from PIL import Image
import numpy as np
import random

def create_sample_grid(samples_dir, output_path, num_samples=16, grid_size=(4, 4)):
    """
    Creates a grid of sample images.

    Args:
        samples_dir: Directory containing sample images
        output_path: Path to save the output grid
        num_samples: Number of samples to include
        grid_size: Tuple (rows, cols) for grid layout
    """
    # Get list of sample files
    sample_files = sorted([f for f in os.listdir(samples_dir) if f.endswith('.png')])[:num_samples]

    if len(sample_files) == 0:
        print(f"No samples found in {samples_dir}")
        return

    # Load first image to get dimensions
    first_img = Image.open(os.path.join(samples_dir, sample_files[0]))
    img_width, img_height = first_img.size

    # Calculate grid dimensions
    rows, cols = grid_size
    grid_width = cols * img_width
    grid_height = rows * img_height

    # Create blank grid
    grid = Image.new('RGB', (grid_width, grid_height))

    # Fill grid with samples
    for idx, sample_file in enumerate(sample_files):
        if idx >= rows * cols:
            break

        img = Image.open(os.path.join(samples_dir, sample_file))

        # Calculate position
        row = idx // cols
        col = idx % cols
        x = col * img_width
        y = row * img_height

        # Paste image
        grid.paste(img, (x, y))

    # Save grid
    grid.save(output_path, quality=95)
    print(f"Saved grid to {output_path}")

def create_side_by_side_grid(samples_dir1, samples_dir2, output_path, num_samples=8, grid_size=(4, 2), spacing=10, labels=None):
    """
    Creates a side-by-side comparison grid of two models.

    Args:
        samples_dir1: Directory containing first model samples
        samples_dir2: Directory containing second model samples
        output_path: Path to save the output grid
        num_samples: Number of samples per model
        grid_size: Tuple (rows, cols) for grid layout per model
        spacing: Spacing in pixels between the two grids
        labels: Tuple of (label1, label2) for model names
    """
    from PIL import ImageDraw, ImageFont

    # Get list of sample files and randomly select
    all_files1 = [f for f in os.listdir(samples_dir1) if f.endswith('.png')]
    all_files2 = [f for f in os.listdir(samples_dir2) if f.endswith('.png')]

    sample_files1 = random.sample(all_files1, min(num_samples, len(all_files1)))
    sample_files2 = random.sample(all_files2, min(num_samples, len(all_files2)))

    if len(sample_files1) == 0 or len(sample_files2) == 0:
        print("No samples found")
        return

    # Load first image to get dimensions
    first_img = Image.open(os.path.join(samples_dir1, sample_files1[0]))
    img_width, img_height = first_img.size

    # Calculate grid dimensions
    rows, cols = grid_size
    single_grid_width = cols * img_width
    single_grid_height = rows * img_height

    # Calculate total dimensions with spacing and labels
    label_height = 60 if labels else 0
    total_width = 2 * single_grid_width + spacing
    total_height = single_grid_height + label_height

    # Create blank canvas
    canvas = Image.new('RGB', (total_width, total_height), 'white')
    draw = ImageDraw.Draw(canvas) if labels else None

    # Add labels if provided
    if labels:
        try:
            font = ImageFont.truetype("arialbd.ttf", 36)
        except:
            try:
                font = ImageFont.truetype("Arial.ttf", 36)
            except:
                font = ImageFont.load_default()

        # Label for first grid
        text1 = labels[0]
        bbox1 = draw.textbbox((0, 0), text1, font=font)
        text_width1 = bbox1[2] - bbox1[0]
        x1 = (single_grid_width - text_width1) // 2
        draw.text((x1, 15), text1, fill='black', font=font)

        # Label for second grid
        text2 = labels[1]
        bbox2 = draw.textbbox((0, 0), text2, font=font)
        text_width2 = bbox2[2] - bbox2[0]
        x2 = single_grid_width + spacing + (single_grid_width - text_width2) // 2
        draw.text((x2, 15), text2, fill='black', font=font)

    # Fill first grid (left side)
    for idx, sample_file in enumerate(sample_files1):
        if idx >= rows * cols:
            break

        img = Image.open(os.path.join(samples_dir1, sample_file))

        row = idx // cols
        col = idx % cols
        x = col * img_width
        y = row * img_height + label_height

        canvas.paste(img, (x, y))

    # Fill second grid (right side)
    for idx, sample_file in enumerate(sample_files2):
        if idx >= rows * cols:
            break

        img = Image.open(os.path.join(samples_dir2, sample_file))

        row = idx // cols
        col = idx % cols
        x = single_grid_width + spacing + col * img_width
        y = row * img_height + label_height

        canvas.paste(img, (x, y))

    # Save canvas
    canvas.save(output_path, quality=95)
    print(f"Saved side-by-side grid to {output_path}")

if __name__ == "__main__":
    # Create side-by-side comparison grid
    print("Creating side-by-side comparison grid...")
    create_side_by_side_grid(
        samples_dir1="results/gan_stylegan3_ffhq_256/samples",
        samples_dir2="results/ldm_ffhq_256/samples",
        output_path="../results/comparison_grid.png",
        num_samples=25,
        grid_size=(5, 5),
        spacing=20,
        labels=("StyleGAN3", "Latent Diffusion Model")
    )

    print("Done!")
