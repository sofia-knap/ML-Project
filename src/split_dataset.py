import argparse
import random
import shutil
from pathlib import Path


def collect_images(root):
    exts = {".png", ".jpg", ".jpeg"}
    return sorted([p for p in Path(root).rglob("*") if p.suffix.lower() in exts])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--train_out", required=True)
    parser.add_argument("--test_out", required=True)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--move", action="store_true")
    args = parser.parse_args()

    paths = collect_images(args.input)
    if not paths:
        raise SystemExit("No images found in input directory.")

    rng = random.Random(args.seed)
    rng.shuffle(paths)

    test_count = int(len(paths) * args.test_ratio)
    test_paths = paths[:test_count]
    train_paths = paths[test_count:]

    train_out = Path(args.train_out)
    test_out = Path(args.test_out)
    train_out.mkdir(parents=True, exist_ok=True)
    test_out.mkdir(parents=True, exist_ok=True)

    op = shutil.move if args.move else shutil.copy2
    for p in train_paths:
        op(p, train_out / p.name)
    for p in test_paths:
        op(p, test_out / p.name)

    print(f"Train: {len(train_paths)} images -> {train_out}")
    print(f"Test:  {len(test_paths)} images -> {test_out}")


if __name__ == "__main__":
    main()
