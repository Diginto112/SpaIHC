#!/usr/bin/env python3
import argparse
from pathlib import Path
from PIL import Image, ImageOps
import csv

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

SPLITS = [
    {
        "split": "train",
        "src_a": "trainA",
        "src_b": "trainB",
        "out_a": "trainA",
        "out_b": "trainB",
    },
    {
        "split": "test",
        "src_a": "valA",
        "src_b": "valB",
        "out_a": "testA",
        "out_b": "testB",
    },
]

def list_images(d: Path):
    return sorted(
        [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS],
        key=lambda x: x.name,
    )

def resize_one(src: Path, dst: Path, size: int = 512):
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(src).convert("RGB")
    img = ImageOps.exif_transpose(img)
    img = img.resize((size, size), Image.Resampling.LANCZOS)
    img.save(dst, quality=95)

def check_pair(split_name: str, a_dir: Path, b_dir: Path):
    a_files = list_images(a_dir)
    b_files = list_images(b_dir)

    a_map = {p.name: p for p in a_files}
    b_map = {p.name: p for p in b_files}

    a_names = set(a_map)
    b_names = set(b_map)

    missing_b = sorted(a_names - b_names)
    missing_a = sorted(b_names - a_names)

    print(f"\n===== {split_name} =====")
    print("A dir:", a_dir)
    print("B dir:", b_dir)
    print("A images:", len(a_files))
    print("B images:", len(b_files))
    print("paired names:", len(a_names & b_names))
    print("missing in B:", len(missing_b))
    print("missing in A:", len(missing_a))

    if missing_b[:10]:
        print("first missing in B:", missing_b[:10])
    if missing_a[:10]:
        print("first missing in A:", missing_a[:10])

    if missing_b or missing_a:
        raise RuntimeError(f"Pair mismatch in {split_name}")

    return [(a_map[name], b_map[name]) for name in sorted(a_names)]

def main():
    parser = argparse.ArgumentParser(description="Prepare paired MIST HER2 images at a fixed square resolution.")
    parser.add_argument("--source_root", required=True, help="Directory containing trainA/trainB/valA/valB")
    parser.add_argument("--output_root", required=True, help="New output directory; non-empty directories are refused")
    parser.add_argument("--size", type=int, default=512)
    args = parser.parse_args()
    src_root = Path(args.source_root)
    out_root = Path(args.output_root)

    if out_root.exists() and any(out_root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite existing output contents: {out_root}")
    if not src_root.exists():
        raise FileNotFoundError(f"Missing source root: {src_root}")

    out_root.mkdir(parents=True, exist_ok=True)

    manifest_rows = []

    for item in SPLITS:
        split = item["split"]
        a_dir = src_root / item["src_a"]
        b_dir = src_root / item["src_b"]

        if not a_dir.exists():
            raise FileNotFoundError(f"Missing: {a_dir}")
        if not b_dir.exists():
            raise FileNotFoundError(f"Missing: {b_dir}")

        pairs = check_pair(split, a_dir, b_dir)

        out_a = out_root / item["out_a"]
        out_b = out_root / item["out_b"]

        for idx, (a_path, b_path) in enumerate(pairs, start=1):
            dst_a = out_a / a_path.name
            dst_b = out_b / b_path.name

            resize_one(a_path, dst_a, args.size)
            resize_one(b_path, dst_b, args.size)

            manifest_rows.append({
                "dataset": "MIST",
                "marker": "HER2",
                "split": split,
                "filename": a_path.name,
                "he_path": str(dst_a),
                "ihc_path": str(dst_b),
            })

            if idx % 500 == 0 or idx == len(pairs):
                print(f"{split}: resized {idx}/{len(pairs)}")

    manifest_path = out_root / "manifest.csv"
    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["dataset", "marker", "split", "filename", "he_path", "ihc_path"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print("\n===== DONE =====")
    print("Output root:", out_root)
    print("Manifest:", manifest_path)
    print("Total pairs:", len(manifest_rows))

if __name__ == "__main__":
    main()
