import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models import Inception_V3_Weights, inception_v3
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.transforms import Compose, Resize, ToTensor
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity


class ImageFolderFlat(Dataset):
    def __init__(self, root, image_size):
        self.root = Path(root)
        self.paths = sorted([p for p in self.root.rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}])
        self.transform = Compose([Resize((image_size, image_size)), ToTensor()])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img)


def load_image_tensor(path, image_size):
    img = Image.open(path).convert("RGB")
    tensor = ToTensor()(img)
    if image_size is not None:
        tensor = Resize((image_size, image_size))(tensor)
    return tensor


def compute_fid_kid(real_dir, fake_dir, image_size, batch_size, device):
    print(f"\n{'='*60}")
    print(f"Computing FID & KID")
    print(f"{'='*60}")
    print(f"Loading datasets...")
    real_ds = ImageFolderFlat(real_dir, image_size)
    fake_ds = ImageFolderFlat(fake_dir, image_size)
    print(f"Real images: {len(real_ds)}")
    print(f"Fake images: {len(fake_ds)}")

    real_loader = DataLoader(real_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    fake_loader = DataLoader(fake_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"Initializing metrics on {device}...")
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    kid = KernelInceptionDistance(subset_size=50, normalize=True).to(device)

    print(f"Processing real images...")
    for i, batch in enumerate(real_loader, 1):
        fid.update(batch.to(device), real=True)
        kid.update(batch.to(device), real=True)
        if i % 10 == 0:
            print(f"  Processed {i * batch_size}/{len(real_ds)} real images")

    print(f"Processing fake images...")
    for i, batch in enumerate(fake_loader, 1):
        fid.update(batch.to(device), real=False)
        kid.update(batch.to(device), real=False)
        if i % 10 == 0:
            print(f"  Processed {i * batch_size}/{len(fake_ds)} fake images")

    print(f"Computing final scores...")
    fid_score = float(fid.compute().cpu().item())
    kid_mean, kid_std = kid.compute()

    print(f"\nResults:")
    print(f"  FID: {fid_score:.4f}")
    print(f"  KID: {float(kid_mean.cpu().item()):.6f} ± {float(kid_std.cpu().item()):.6f}")
    print(f"{'='*60}\n")

    return {
        "fid": fid_score,
        "kid_mean": float(kid_mean.cpu().item()),
        "kid_std": float(kid_std.cpu().item()),
        "real_count": len(real_ds),
        "fake_count": len(fake_ds),
    }


def extract_inception_features(paths, batch_size, device):
    weights = Inception_V3_Weights.DEFAULT
    model = inception_v3(weights=weights, aux_logits=True)  # Changed to True for newer torchvision
    model.eval()
    feature_extractor = create_feature_extractor(model, return_nodes={"avgpool": "features"}).to(device)

    transform = weights.transforms()

    def _load(path):
        img = Image.open(path).convert("RGB")
        return transform(img)

    features = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            batch_paths = paths[i : i + batch_size]
            batch = torch.stack([_load(p) for p in batch_paths]).to(device)
            feats = feature_extractor(batch)["features"]
            feats = feats.squeeze(-1).squeeze(-1)
            features.append(feats.cpu())
    return torch.cat(features, dim=0)


def compute_prdc(real_paths, fake_paths, batch_size, device, k=5):
    print(f"\n{'='*60}")
    print(f"Computing PRDC (Precision, Recall, Density, Coverage)")
    print(f"{'='*60}")
    print(f"Extracting features from {len(real_paths)} real images...")
    real_feats = extract_inception_features(real_paths, batch_size, device)
    print(f"Extracting features from {len(fake_paths)} fake images...")
    fake_feats = extract_inception_features(fake_paths, batch_size, device)

    if real_feats.size(0) < 2 or fake_feats.size(0) < 2:
        raise SystemExit("PRDC requires at least 2 samples in each set.")

    k = int(k)
    k = min(k, real_feats.size(0) - 1, fake_feats.size(0) - 1)
    if k < 1:
        raise SystemExit("PRDC k is too large for the dataset size.")

    real_feats = real_feats.to(device)
    fake_feats = fake_feats.to(device)

    dist_rr = torch.cdist(real_feats, real_feats)
    dist_ff = torch.cdist(fake_feats, fake_feats)

    dist_rr.fill_diagonal_(float("inf"))
    dist_ff.fill_diagonal_(float("inf"))

    real_radii = torch.topk(dist_rr, k, largest=False).values[:, -1]
    fake_radii = torch.topk(dist_ff, k, largest=False).values[:, -1]

    dist_rf = torch.cdist(real_feats, fake_feats)
    min_dist_fake, nn_real = dist_rf.min(dim=0)
    min_dist_real, nn_fake = dist_rf.min(dim=1)

    print(f"Computing PRDC metrics with k={k}...")
    precision = (min_dist_fake <= real_radii[nn_real]).float().mean().item()
    recall = (min_dist_real <= fake_radii[nn_fake]).float().mean().item()

    density = (dist_rf <= real_radii[:, None]).float().sum(dim=0).mean().item() / k
    coverage = (min_dist_real <= real_radii).float().mean().item()

    print(f"\nResults:")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  Density: {density:.4f}")
    print(f"  Coverage: {coverage:.4f}")
    print(f"{'='*60}\n")

    return {
        "prdc_precision": float(precision),
        "prdc_recall": float(recall),
        "prdc_density": float(density),
        "prdc_coverage": float(coverage),
        "prdc_k": k,
        "real_count_prdc": int(real_feats.size(0)),
        "fake_count_prdc": int(fake_feats.size(0)),
    }


def compute_lpips_diversity(fake_paths, image_size, pairs, batch_size, device):
    print(f"\n{'='*60}")
    print(f"Computing LPIPS Diversity")
    print(f"{'='*60}")
    print(f"Loading LPIPS metric...")
    metric = LearnedPerceptualImagePatchSimilarity(net_type="alex").to(device)
    metric.eval()

    if len(fake_paths) < 2:
        raise SystemExit("LPIPS diversity requires at least 2 fake samples.")

    total_pairs = int(pairs)
    total_pairs = max(total_pairs, 1)
    batch_size = max(int(batch_size), 1)

    print(f"Computing diversity over {total_pairs} random image pairs...")
    generator = torch.Generator().manual_seed(0)
    idx = torch.randint(0, len(fake_paths), (total_pairs, 2), generator=generator)

    def _load_pair(i, j):
        img1 = load_image_tensor(fake_paths[i], image_size) * 2 - 1
        img2 = load_image_tensor(fake_paths[j], image_size) * 2 - 1
        return img1, img2

    scores = []
    with torch.no_grad():
        for i in range(0, total_pairs, batch_size):
            batch_idx = idx[i : i + batch_size]
            batch_a = []
            batch_b = []
            for a, b in batch_idx:
                img1, img2 = _load_pair(int(a), int(b))
                batch_a.append(img1)
                batch_b.append(img2)
            batch_a = torch.stack(batch_a).to(device)
            batch_b = torch.stack(batch_b).to(device)
            lp = metric(batch_a, batch_b)
            # Ensure lp is always 1D tensor
            if lp.dim() == 0:
                lp = lp.unsqueeze(0)
            scores.append(lp.detach().cpu())
            if (i + batch_size) % (batch_size * 10) == 0:
                print(f"  Processed {min(i + batch_size, total_pairs)}/{total_pairs} pairs")

    score = torch.cat(scores).mean().item()
    print(f"\nResults:")
    print(f"  LPIPS Diversity: {score:.4f} (higher = more diverse)")
    print(f"{'='*60}\n")
    return {"lpips_diversity": float(score), "lpips_pairs": total_pairs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", required=True)
    parser.add_argument("--fake", required=True)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--metrics", default="fid,kid,prdc,lpips")
    parser.add_argument("--prdc_k", type=int, default=5)
    parser.add_argument("--prdc_max_samples", type=int, default=5000)
    parser.add_argument("--lpips_pairs", type=int, default=1000)
    parser.add_argument("--lpips_batch", type=int, default=8)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*60}")
    print(f"Image Quality Evaluation")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Real images: {args.real}")
    print(f"Fake images: {args.fake}")
    print(f"Metrics: {args.metrics}")
    print(f"{'='*60}\n")

    metrics_requested = {m.strip() for m in args.metrics.split(",") if m.strip()}

    metrics = {}
    if {"fid", "kid"} & metrics_requested:
        metrics.update(compute_fid_kid(args.real, args.fake, args.image_size, args.batch_size, device))

    if "prdc" in metrics_requested or "lpips" in metrics_requested:
        real_paths = sorted(
            [p for p in Path(args.real).rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
        )
        fake_paths = sorted(
            [p for p in Path(args.fake).rglob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
        )

    if "prdc" in metrics_requested:
        max_samples = int(args.prdc_max_samples)
        if len(real_paths) > max_samples:
            real_idx = torch.randperm(len(real_paths))[:max_samples].tolist()
            real_paths = [real_paths[i] for i in real_idx]
        if len(fake_paths) > max_samples:
            fake_idx = torch.randperm(len(fake_paths))[:max_samples].tolist()
            fake_paths = [fake_paths[i] for i in fake_idx]
        metrics.update(compute_prdc(real_paths, fake_paths, args.batch_size, device, k=args.prdc_k))

    if "lpips" in metrics_requested:
        metrics.update(
            compute_lpips_diversity(fake_paths, args.image_size, args.lpips_pairs, args.lpips_batch, device)
        )

    out_path = args.out or str(Path(args.fake).parent / "metrics.json")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n{'='*60}")
    print(f"All metrics computed successfully!")
    print(f"{'='*60}")
    print(f"Results saved to: {out_path}")
    print(f"\nSummary:")
    print(json.dumps(metrics, indent=2))
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
