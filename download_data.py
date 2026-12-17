"""
Download the official PhysioNet 2019 Sepsis Prediction Challenge PSV files
from https://physionet.org/files/challenge-2019/1.0.0/training/ into ./data/raw/.
"""

from __future__ import annotations

import argparse
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional

BASE_TRAINING_URLS = {
    "training_setA": "https://physionet.org/files/challenge-2019/1.0.0/training/training_setA/",
    "training_setB": "https://physionet.org/files/challenge-2019/1.0.0/training/training_setB/",
}

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data" / "raw"


def _list_remote_psv_files(directory_url: str) -> List[str]:
    """Fetch and parse the list of .psv filenames from a PhysioNet directory index."""
    with urllib.request.urlopen(directory_url, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    filenames = sorted(set(re.findall(r"p\d+\.psv", html)))
    return filenames


def _download_one_file(url: str, dest_path: Path) -> str:
    """Download a single PSV file if it does not already exist locally."""
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return "skipped"
    tmp_path = dest_path.with_suffix(".psv.part")
    urllib.request.urlretrieve(url, tmp_path)
    tmp_path.replace(dest_path)
    return "downloaded"


def download_physionet_2019(
    data_dir: Path = DEFAULT_DATA_DIR,
    max_per_set: Optional[int] = None,
    workers: int = 8,
) -> None:
    """Download PhysioNet 2019 training_setA and training_setB PSV files."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    for set_name, base_url in BASE_TRAINING_URLS.items():
        target_dir = data_dir / set_name
        target_dir.mkdir(parents=True, exist_ok=True)

        print(f"[INDEXING] Fetching file list from {base_url} ...")
        filenames = _list_remote_psv_files(base_url)
        if max_per_set is not None:
            filenames = filenames[:max_per_set]

        total = len(filenames)
        print(f"[DOWNLOADING] {set_name}: {total:,} PSV files -> {target_dir}")

        downloaded = 0
        skipped = 0
        failed = 0

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_download_one_file, base_url + fname, target_dir / fname): fname
                for fname in filenames
            }
            for idx, future in enumerate(as_completed(futures), start=1):
                try:
                    status = future.result()
                    if status == "downloaded":
                        downloaded += 1
                    else:
                        skipped += 1
                except Exception as exc:
                    failed += 1
                    print(f"  [WARN] Failed {futures[future]}: {exc}")

                if idx % 500 == 0 or idx == total:
                    print(
                        f"  {set_name}: {idx:,}/{total:,} "
                        f"(downloaded={downloaded:,}, skipped={skipped:,}, failed={failed:,})"
                    )

    total_local = len(list(data_dir.rglob("*.psv")))
    print(f"[DONE] Total local PSV files in {data_dir.resolve()}: {total_local:,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download PhysioNet 2019 Sepsis Challenge PSV dataset."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Destination folder for downloaded PSV files (default: data/raw).",
    )
    parser.add_argument(
        "--max-per-set",
        type=int,
        default=None,
        help="Optional limit of patient files per set (e.g. 1000 for quick testing).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel download threads (default: 8).",
    )
    args = parser.parse_args()
    download_physionet_2019(
        data_dir=args.data_dir,
        max_per_set=args.max_per_set,
        workers=args.workers,
    )
