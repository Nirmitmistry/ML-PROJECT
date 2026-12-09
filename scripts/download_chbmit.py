"""
scripts/download_chbmit.py
──────────────────────────
Downloads the CHB-MIT Scalp EEG dataset from PhysioNet.

24 paediatric subjects (chb01 - chb24).  Each subject folder contains:
  chbXX_YY.edf           EEG recording (1-9 hours each)
  chbXX-summary.txt      seizure onset/offset annotations
  (some subjects also have .seizures or ictal split files)

Total uncompressed size: ~43 GB

Usage (from repo root, with venv active):
    python scripts/download_chbmit.py
    python scripts/download_chbmit.py --dest data/raw/chbmit --workers 4
    python scripts/download_chbmit.py --subjects chb01 chb02   # only 2 subjects
"""

import argparse
import io
import os
import re
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import requests
from tqdm import tqdm

PHYSIONET_BASE = "https://physionet.org/files/chbmit/1.0.0"
ALL_SUBJECTS   = [f"chb{i:02d}" for i in range(1, 25)]


def fetch_subject_files(subject: str) -> list[str]:
    """
    Parse the PhysioNet directory listing for a subject.
    Returns list of relative paths like 'chb01/chb01_01.edf'.
    """
    url = f"{PHYSIONET_BASE}/{subject}/"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    # Match href="chbXX_..." or href="chbXX-summary..."
    pattern = rf'href="({re.escape(subject)}[^"]+)"'
    names = re.findall(pattern, r.text)
    return [f"{subject}/{n}" for n in names]


def download_file(url: str, dest: Path, retries: int = 3) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=180) as r:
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


def download_one(rel_path: str, dest_dir: Path) -> tuple[str, bool]:
    url  = f"{PHYSIONET_BASE}/{rel_path}"
    dest = dest_dir / rel_path
    ok   = download_file(url, dest)
    return rel_path, ok


def main():
    parser = argparse.ArgumentParser(description="Download CHB-MIT Scalp EEG")
    parser.add_argument("--dest",     default="data/raw/chbmit",
                        help="Destination directory (default: data/raw/chbmit)")
    parser.add_argument("--workers",  type=int, default=4)
    parser.add_argument("--subjects", nargs="+", default=ALL_SUBJECTS,
                        metavar="SUBJ",
                        help="Subjects to download, e.g. --subjects chb01 chb02")
    args = parser.parse_args()

    dest_dir = Path(args.dest)
    dest_dir.mkdir(parents=True, exist_ok=True)

    invalid = [s for s in args.subjects if s not in ALL_SUBJECTS]
    if invalid:
        print(f"Unknown subjects: {invalid}")
        sys.exit(1)

    print("Collecting file lists for each subject...")
    all_files = []
    for subj in args.subjects:
        try:
            files = fetch_subject_files(subj)
            # Only keep EDF and summary/annotation files
            files = [f for f in files if f.endswith((".edf", ".txt", ".seizures"))]
            print(f"  {subj}: {len(files)} files")
            all_files.extend(files)
        except Exception as exc:
            print(f"  {subj}: FAILED to list ({exc})")

    if not all_files:
        print("No files found. Check network or PhysioNet access.")
        sys.exit(1)

    print(f"\nDownloading {len(all_files)} files for {len(args.subjects)} subjects")
    print(f"Destination: {dest_dir}")
    print("Total size: ~43 GB (all subjects).  Resumable: re-run to continue.\n")

    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_one, f, dest_dir): f for f in all_files}
        with tqdm(total=len(futures), unit="file") as bar:
            for fut in as_completed(futures):
                rel_path, ok = fut.result()
                bar.set_postfix(file=Path(rel_path).name[-25:])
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
