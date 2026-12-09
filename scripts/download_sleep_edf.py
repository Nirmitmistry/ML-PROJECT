"""
scripts/download_sleep_edf.py
─────────────────────────────
Downloads the Sleep-EDF Expanded (Sleep Cassette) dataset from PhysioNet.

Records downloaded: SC*  (153 nights, Cassette study only)
Each record comes as two files:
  <record>PSG.edf   – polysomnogram (EEG Fpz-Cz, Pz-Oz, EOG, EMG, Resp, Temp)
  <record>Hypnogram.edf – annotation file

Total size: ~6 GB

Usage (from repo root, with venv active):
    python scripts/download_sleep_edf.py
    python scripts/download_sleep_edf.py --dest data/raw/sleep_edf --workers 4
"""

import argparse
import os
import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# Ensure UTF-8 output on Windows regardless of terminal code page
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

import requests
from tqdm import tqdm

# ── PhysioNet Sleep-EDF Expanded index ───────────────────────────────────────
PHYSIONET_BASE = "https://physionet.org/files/sleep-edfx/1.0.0"
INDEX_URL = f"{PHYSIONET_BASE}/RECORDS"
# Only Cassette (SC) records; skip Telemetry (ST) records
RECORD_PREFIX = "sleep-cassette/SC"


def fetch_record_list(prefix: str) -> list[str]:
    """Return all RECORDS lines that begin with the given prefix."""
    print(f"Fetching record index from {INDEX_URL} ...")
    r = requests.get(INDEX_URL, timeout=30)
    r.raise_for_status()
    records = [line.strip() for line in r.text.splitlines()
               if line.strip().startswith(prefix)]
    print(f"  Found {len(records)} Cassette records.")
    return records


def download_file(url: str, dest: Path, retries: int = 3) -> bool:
    """Stream-download url → dest. Skip if already present and non-empty."""
    if dest.exists() and dest.stat().st_size > 0:
        return True  # already done

    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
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


def download_record(record: str, dest_dir: Path) -> tuple[str, bool]:
    """Download both PSG and Hypnogram EDF files for a record."""
    # record looks like: sleep-cassette/SC4001E0
    name = Path(record).name           # SC4001E0
    psg_url  = f"{PHYSIONET_BASE}/{record}PSG.edf"
    hyp_url  = f"{PHYSIONET_BASE}/{record}Hypnogram.edf"
    psg_dest = dest_dir / f"{name}PSG.edf"
    hyp_dest = dest_dir / f"{name}Hypnogram.edf"

    ok_psg = download_file(psg_url,  psg_dest)
    ok_hyp = download_file(hyp_url,  hyp_dest)
    return record, (ok_psg and ok_hyp)


def main():
    parser = argparse.ArgumentParser(description="Download Sleep-EDF Cassette")
    parser.add_argument("--dest",    default="data/raw/sleep_edf",
                        help="Destination directory (default: data/raw/sleep_edf)")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel download threads (default: 4)")
    parser.add_argument("--limit",   type=int, default=None,
                        help="Only download the first N records (for testing)")
    args = parser.parse_args()

    dest_dir = Path(args.dest)
    dest_dir.mkdir(parents=True, exist_ok=True)

    records = fetch_record_list(RECORD_PREFIX)
    if args.limit:
        records = records[: args.limit]
        print(f"  (limited to first {args.limit} records)")

    print(f"\nDownloading {len(records)} records -> {dest_dir}")
    print("Each record = 2 files (PSG + Hypnogram).  Total ~6 GB.\n")

    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download_record, r, dest_dir): r for r in records}
        with tqdm(total=len(futures), unit="record") as bar:
            for fut in as_completed(futures):
                record, ok = fut.result()
                bar.set_postfix(record=Path(record).name)
                bar.update(1)
                if not ok:
                    failed.append(record)

    print(f"\nOK  Finished.  {len(records) - len(failed)}/{len(records)} records OK.")
    if failed:
        print("FAILED records:")
        for r in failed:
            print(f"    {r}")
        sys.exit(1)


if __name__ == "__main__":
    main()
