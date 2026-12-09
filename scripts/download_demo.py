"""
scripts/download_demo.py
────────────────────────
Minimal hackathon demo download:
  Sleep-EDF: 10 subjects x 2 nights = 20 nights  (~1 GB)
  CHB-MIT  : 2 subjects (chb01, chb02)             (~3.5 GB)

Skips files already on disk.  Run from repo root with venv active:
    python scripts/download_demo.py
"""

import os
import io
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

# ── Config ────────────────────────────────────────────────────────────────────
SLEEP_BASE   = "https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette"
CHBMIT_BASE  = "https://physionet.org/files/chbmit/1.0.0"

SLEEP_DEST   = Path("data/raw/sleep_edf")
CHBMIT_DEST  = Path("data/raw/chbmit")

# 10 subjects (SC40 00-09), each has 2 nights
SLEEP_SUBJECTS = [f"SC40{i:02d}" for i in range(10)]   # SC4000-SC4009 -> SC4001..SC4092
# Actually Sleep-EDF subject IDs: SC4001, SC4002, SC4011, SC4012, ... SC4091, SC4092
# Format is SC40 + subject_tens + night_digit: subjects 0-9, nights 1-2
# i.e. SC40{subject}1 and SC40{subject}2 for subject in 0..9
# We'll derive from the directory listing instead.

CHB_SUBJECTS = ["chb01", "chb02"]

WORKERS = 4


# ── Helpers ───────────────────────────────────────────────────────────────────

def download_file(url: str, dest: Path, retries: int = 3) -> bool:
    if dest.exists() and dest.stat().st_size > 10_000:   # skip if >10 KB on disk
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
                dest.unlink(missing_ok=True)
    return False


def run_downloads(tasks: list[tuple[str, Path]], label: str):
    """tasks: list of (url, dest_path)"""
    failed = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(download_file, url, dest): (url, dest)
                   for url, dest in tasks}
        with tqdm(total=len(futures), desc=label, unit="file") as bar:
            for fut in as_completed(futures):
                url, dest = futures[fut]
                ok = fut.result()
                bar.set_postfix(f=dest.name[-28:])
                bar.update(1)
                if not ok:
                    failed.append(url)
    return failed


# ── Sleep-EDF: 10 subjects, 2 nights each ────────────────────────────────────

def get_sleep_demo_files() -> list[tuple[str, Path]]:
    """
    Fetch the cassette directory listing and pick the first 10 subjects
    (each subject = 2 consecutive PSG+Hypnogram pairs).
    Returns list of (url, local_path).
    """
    print(f"Fetching Sleep-EDF file list...")
    r = requests.get(f"{SLEEP_BASE}/", timeout=30)
    r.raise_for_status()
    all_names = re.findall(r'href="(SC[^"]+\.edf)"', r.text)

    # Group into pairs: PSG and matching Hypnogram share the same subject+night prefix
    # PSG:  SC4001E0-PSG.edf
    # Hyp:  SC4001EC-Hypnogram.edf  (stem is SC4001E*)
    # Sort so they come in order; extract unique subject-night IDs (first 6 chars: SC4001)
    seen_nights = []
    ordered = []
    for name in all_names:
        night_id = name[:6]   # e.g. SC4001
        if night_id not in seen_nights:
            seen_nights.append(night_id)
        ordered.append(name)

    # We want 20 nights = 10 subjects x 2 nights
    # Nights are already paired (SC4001 night1, SC4002 night2 = same subject)
    # Take first 20 night-IDs -> up to 40 files
    target_nights = set(seen_nights[:20])
    selected = [n for n in ordered if n[:6] in target_nights]

    print(f"  Selected {len(selected)} files for 20 nights (10 subjects)")
    tasks = []
    for name in selected:
        url  = f"{SLEEP_BASE}/{name}"
        dest = SLEEP_DEST / name
        tasks.append((url, dest))
    return tasks


# ── CHB-MIT: chb01 + chb02 ───────────────────────────────────────────────────

def get_chbmit_demo_files() -> list[tuple[str, Path]]:
    tasks = []
    for subj in CHB_SUBJECTS:
        print(f"  Fetching CHB-MIT file list for {subj}...")
        url = f"{CHBMIT_BASE}/{subj}/"
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        pattern = rf'href="({re.escape(subj)}[^"]+)"'
        names = re.findall(pattern, r.text)
        for name in names:
            if name.endswith((".edf", ".txt", ".seizures")):
                file_url  = f"{CHBMIT_BASE}/{subj}/{name}"
                file_dest = CHBMIT_DEST / subj / name
                tasks.append((file_url, file_dest))
        print(f"    {subj}: {len([n for n in names if n.endswith(('.edf','.txt','.seizures'))])} files")
    return tasks


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Hackathon demo download")
    print("  Sleep-EDF : 10 subjects x 2 nights  (~1 GB)")
    print("  CHB-MIT   : chb01 + chb02            (~3.5 GB)")
    print("  Total     : ~4.5 GB")
    print("=" * 60)

    # Sleep-EDF
    sleep_tasks = get_sleep_demo_files()
    sleep_failed = run_downloads(sleep_tasks, "Sleep-EDF")

    # CHB-MIT
    print("\nFetching CHB-MIT file lists...")
    chb_tasks   = get_chbmit_demo_files()
    chb_failed  = run_downloads(chb_tasks, "CHB-MIT  ")

    # Summary
    print("\n" + "=" * 60)
    total = len(sleep_tasks) + len(chb_tasks)
    n_failed = len(sleep_failed) + len(chb_failed)
    print(f"Done: {total - n_failed}/{total} files OK")

    if sleep_failed or chb_failed:
        print("Failed:")
        for u in sleep_failed + chb_failed:
            print(f"  {u}")
        sys.exit(1)

    # Print actual disk usage
    sleep_mb = sum(f.stat().st_size for f in SLEEP_DEST.rglob("*.edf")) / 1e6
    chb_mb   = sum(f.stat().st_size for f in CHBMIT_DEST.rglob("*.edf")) / 1e6
    print(f"\nDisk: Sleep-EDF {sleep_mb:.0f} MB  |  CHB-MIT {chb_mb:.0f} MB")


if __name__ == "__main__":
    main()
