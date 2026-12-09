"""
scripts/download_chbmit.py
──────────────────────────
Downloads the CHB-MIT Scalp EEG dataset from PhysioNet.

24 paediatric subjects (chb01 – chb24).  Each subject folder contains:
  chbXX_YY.edf      – EEG recording (1–9 hours each)
  chbXX-summary.txt – seizure onset/offset annotations
  (some subjects also have an ictal / interictal split)

Total uncompressed size: ~43 GB

Usage (from repo root, with venv active):
    python scripts/download_chbmit.py
    python scripts/download_chbmit.py --dest data/raw/chbmit --workers 4
    python scripts/download_chbmit.py --subjects chb01 chb02   # only 2 subjects
"""

import argparse
import os
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import requests
from tqdm import tqdm

PHYSIONET_BASE = "https://physionet.org/files/chbmit/1.0.0"
INDEX_URL      = f"{PHYSIONET_BASE}/RECORDS"

ALL_SUBJECTS = [f"chb{i:02d}" for i in range(1, 25)]   # chb01 … chb24


def fetch_subject_files(subject: str) -> list[str]:
    """Return all file paths under a subject directory via PhysioNet index."""
    index_url = f"{PHYSIONET_BASE}/{subject}/"
    try:
        r = requests.get(index_url, timeout=30)
        r.raise_for_status()
        # PhysioNet directory listing is HTML; parse href lines for .edf and .txt
        files = []
        for line in r.text.splitlines():
            for ext in (".edf", "-summary.txt", ".seizures"):
                if f'href="{subject}' in line and ext in line:
                    # extract filename from href="chbXX_YY.edf"
                    start = line.index('href="') + 6
                    end   = line.index('"', start)
                    fname = line[start:end]
                    if not fname.startswith("http"):
                        files.append(f"{subject}/{fname}")
        return files
    except Exception as exc:
        print(f"\n  Could not list files for {subject}: {exc}")
        return []


def fetch_all_records() -> dict[str, list[str]]:
    """Fetch the global RECORDS file and group by subject."""
    print(f"Fetching RECORDS index from {INDEX_URL} ...")
    r = requests.get(INDEX_URL, timeout=30)
    r.raise_for_status()
    subject_files: dict[str, list[str]] = {s: [] for s in ALL_SUBJECTS}
    for line in r.text.splitlines():
        line = line.strip()
        for subj in ALL_SUBJECTS:
            if line.startswith(subj + "/"):
                subject_files[subj].append(line)
                break
    return subject_files


def download_file(url: str, dest: Path, retries: int = 3) -> bool:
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


def download_subject_file(rel_path: str, dest_dir: Path) -> tuple[str, bool]:
    url  = f"{PHYSIONET_BASE}/{rel_path}"
    dest = dest_dir / rel_path
    ok   = download_file(url, dest)
    return rel_path, ok


def main():
    parser = argparse.ArgumentParser(description="Download CHB-MIT Scalp EEG")
    parser.add_argument("--dest",     default="data/raw/chbmit",
                        help="Destination directory (default: data/raw/chbmit)")
    parser.add_argument("--workers",  type=int,    default=4)
    parser.add_argument("--subjects", nargs="+", default=ALL_SUBJECTS,
                        metavar="SUBJ",
                        help="Subjects to download, e.g. --subjects chb01 chb02")
    args = parser.parse_args()

    dest_dir = Path(args.dest)
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Validate subject names
    invalid = [s for s in args.subjects if s not in ALL_SUBJECTS]
    if invalid:
        print(f"Unknown subjects: {invalid}")
        sys.exit(1)

    subject_files = fetch_all_records()

    all_files = []
    for subj in args.subjects:
        files = subject_files.get(subj, [])
        if not files:
            print(f"  Warning: no files found for {subj}")
        all_files.extend(files)

    if not all_files:
        print("No files to download.  Check your --subjects list or network.")
        sys.exit(1)

    print(f"\nDownloading {len(all_files)} files for subjects: {args.subjects}")
    print(f"Destination: {dest_dir}")
    print("Total size: ~43 GB (all subjects) — this will take a while.\n")

    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_subject_file, f, dest_dir): f
                   for f in all_files}
        with tqdm(total=len(futures), unit="file") as bar:
            for fut in as_completed(futures):
                rel_path, ok = fut.result()
                bar.set_postfix(file=Path(rel_path).name[-20:])
                bar.update(1)
                if not ok:
                    failed.append(rel_path)

    print(f"\nOK  Finished.  {len(all_files) - len(failed)}/{len(all_files)} files OK.")
    if failed:
        print("FAILED files:")
        for f in failed:
            print(f"    {f}")
        sys.exit(1)


if __name__ == "__main__":
    main()
