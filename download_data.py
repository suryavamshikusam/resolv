"""
Download real, lossless Super-Resolution PNG datasets for training & benchmarking:
1. Set5   (5 iconic SR benchmark PNGs: baby, bird, butterfly, head, woman) -> `data/set5_val/`
2. BSD100 (100 crisp natural-scene PNG photos from Berkeley)              -> `data/bsd100_train/`

Source: Jia-Bin Huang's canonical SelfExSR benchmark mirror on GitHub (`jbhuang0604/SelfExSR`),
which is the standard pre-aligned lossless PNG suite used across SRCNN, VDSR, and SRResNet papers.

Why lossless PNGs instead of JPEGs?
JPEG compression introduces 8x8 blocky artifacts. Training SRCNN on lossless PNGs ensures
the convolutional filters learn clean natural edges and textures rather than JPEG blocks!
"""

from __future__ import annotations

import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_BASE = "https://raw.githubusercontent.com/jbhuang0604/SelfExSR/master/data"

SET5_NAMES = [
    (1, "baby.png"),
    (2, "bird.png"),
    (3, "butterfly.png"),
    (4, "head.png"),
    (5, "woman.png"),
]


def _fetch_one(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return dest


def download_set5(target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    existing = list(target_dir.glob("*.png"))
    if len(existing) >= 5:
        print(f"[Set5] Already have {len(existing)} PNGs in '{target_dir}'.")
        return

    print(f"[Set5] Downloading 5 lossless benchmark PNGs -> '{target_dir}'...")
    for idx, filename in SET5_NAMES:
        url = f"{RAW_BASE}/Set5/image_SRF_3/img_{idx:03d}_SRF_3_HR.png"
        _fetch_one(url, target_dir / filename)
    print("[Set5] Done! (baby, bird, butterfly, head, woman)")


def download_bsd100(target_dir: Path, num_images: int = 100) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    existing = list(target_dir.glob("*.png"))
    if len(existing) >= num_images:
        print(f"[BSD100] Already have {len(existing)} PNGs in '{target_dir}'.")
        return

    print(f"[BSD100] Downloading {num_images} lossless natural-photo PNGs -> '{target_dir}'...")
    tasks = [
        (f"{RAW_BASE}/BSD100/image_SRF_3/img_{i:03d}_SRF_3_HR.png", target_dir / f"bsd_{i:03d}.png")
        for i in range(1, num_images + 1)
    ]

    completed = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_fetch_one, url, dest) for url, dest in tasks]
        for fut in as_completed(futures):
            fut.result()
            completed += 1
            if completed % 25 == 0 or completed == num_images:
                print(f"  Downloaded {completed}/{num_images} images...")

    print("[BSD100] Done!")


def main() -> None:
    download_set5(PROJECT_ROOT / "data/set5_val")
    download_bsd100(PROJECT_ROOT / "data/bsd100_train", num_images=100)
    print("\nAll real-photo datasets ready!")


if __name__ == "__main__":
    main()
