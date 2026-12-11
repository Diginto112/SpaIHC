#!/usr/bin/env python
import argparse
from pathlib import Path
import numpy as np


def list_images(d):
    exts = {'.jpg', '.jpeg', '.png'}
    return sorted([p for p in Path(d).iterdir() if p.is_file() and p.suffix.lower() in exts])


def find_embedding(emb_dir, image_path):
    emb_dir = Path(emb_dir)
    candidates = [emb_dir / f'{image_path.stem}.npy', emb_dir / f'{image_path.name}.npy']
    for c in candidates:
        if c.exists():
            return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image_dir', required=True, help='Directory with HE images')
    ap.add_argument('--embedding_dir', required=True, help='Directory with .npy embeddings')
    ap.add_argument('--max_check', type=int, default=20, help='How many embeddings to load and validate')
    args = ap.parse_args()

    images = list_images(args.image_dir)
    if not images:
        raise SystemExit(f'No images found in {args.image_dir}')

    missing = []
    matched = []
    for p in images:
        e = find_embedding(args.embedding_dir, p)
        if e is None:
            missing.append(p.name)
        else:
            matched.append((p, e))

    print(f'images: {len(images)}')
    print(f'matched embeddings: {len(matched)}')
    print(f'missing embeddings: {len(missing)}')
    if missing:
        print('missing examples:', missing[:10])
        raise SystemExit(1)

    dims = []
    for _, e in matched[:args.max_check]:
        arr = np.load(e).reshape(-1)
        if not np.isfinite(arr).all():
            raise SystemExit(f'NaN/Inf found in {e}')
        dims.append(arr.shape[0])

    print(f'checked files: {min(len(matched), args.max_check)}')
    print(f'embedding dims seen: {sorted(set(dims))}')
    if len(set(dims)) != 1:
        raise SystemExit('Embedding dimensions are not consistent.')
    print('OK')


if __name__ == '__main__':
    main()
