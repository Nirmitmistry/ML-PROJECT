"""
scripts/download_sleep_edf.py
─────────────────────────────
Downloads the Sleep-EDF Expanded (Sleep Cassette) dataset from PhysioNet.

Records downloaded: SC*  (153 nights, Cassette study only)
Each night has two files:
  SCXXXXE0-PSG.edf        polysomnogram (EEG Fpz-Cz, Pz-Oz, EOG, EMG, ...)
  SCXXXXE?-Hypnogram.edf  sleep annotations (suffix varies per record)

Total size: ~6 GB

Usage (from repo root, with venv active):
    python scripts/download_sleep_edf.py
    python scripts/download_sleep_edf.py --dest data/raw/sleep_edf --workers 4
    python scripts/download_sleep_edf.py --limit 2   # test with 2 nights
"""

import argparse
import io
import os
import re
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# Force UTF-8 output on Windows regardless of terminal code page
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import requests
from tqdm import tqdm

PHYSIONET_BASE = "https://physionet.org/files/sleep-edfx/1.0.0"
CASSETTE_DIR   = f"{PHYSIONET_BASE}/sleep-cassette"


def fetch_file_list() -> list[str]:
    """
    Parse the PhysioNet directory listing to get every SC* filename
    (both PSG and Hypnogram).  Returns list of bare filenames.
    """
    print(f"Fetching file list from {CASSETTE_DIR}/ ...")
    r = requests.get(f"{CASSETTE_DIR}/", timeout=30)
    r.raise_for_status()
    # Links look like: <a href="SC4001E0-PSG.edf">SC4001E0-PSG.edf</a>
    names = re.findall(r'href="(SC[^"]+\.edf)"', r.text)
    print(f"  Found {len(names)} files ({len(names)//2} PSG+Hypnogram pairs).")
    return names


def download_file(url: str, dest: Path, retries: int = 3) -> bool:
    """Stream-download url -> dest.  Skip if already present and non-empty."""
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            return True
        except Exception as exc:
            print(f"\n  Attempt {attempt}/{retries} failed for {url}: {exc}")
            time.sleep(2 ** attempt)
            if dest.exists():
                dest.unlink()
    return False


def download_one(filename: str, dest_dir: Path) -> tuple[str, bool]:
    url  = f"{CASSETTE_DIR}/{filename}"
    dest = dest_dir / filename
    ok   = download_file(url, dest)
    return filename, ok


def main():
    parser = argparse.ArgumentParser(description="Download Sleep-EDF Cassette")
    parser.add_argument("--dest",    default="data/raw/sleep_edf",
                        help="Destination directory (default: data/raw/sleep_edf)")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel download threads (default: 4)")
    parser.add_argument("--limit",   type=int, default=None,
                        help="Only download first N PSG/Hypnogram pairs (for testing)")
    args = parser.parse_args()

    dest_dir = Path(args.dest)
    dest_dir.mkdir(parents=True, exist_ok=True)

    all_files = fetch_file_list()
    if args.limit:
        # Keep the first N*2 files (each pair is consecutive in the listing)
        all_files = all_files[: args.limit * 2]
        print(f"  (limited to first {args.limit} pairs = {len(all_files)} files)")

    print(f"\nDownloading {len(all_files)} files -> {dest_dir}")
    print("Total ~6 GB.  Resumable: re-run to continue if interrupted.\n")

    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, f, dest_dir): f for f in all_files}
        with tqdm(total=len(futures), unit="file") as bar:
            for fut in as_completed(futures):
                fname, ok = fut.result()
                bar.set_postfix(file=fname[-30:])
                bar.update(1)
                if not ok:
                    failed.append(fname)

    print(f"\nOK  Finished.  {len(all_files) - len(failed)}/{len(all_files)} files OK.")
    if failed:
        print("FAILED files:")
        for f in failed:
            print(f"    {f}")
        sys.exit(1)


if __name__ == "__main__":
    main()
