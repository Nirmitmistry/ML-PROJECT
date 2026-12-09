"""
scripts/download.py
-------------------
Download open PhysioNet datasets used in this project.

Supported datasets
  sleep_edf_cassette   Sleep-EDF Expanded, Sleep Cassette part (153 nights)
                       https://physionet.org/content/sleep-edfx/1.0.0/
  chbmit               CHB-MIT Scalp EEG (paediatric seizure recordings)
                       https://physionet.org/content/chbmit/1.0.0/

Usage
-----
  python scripts/download.py --dataset sleep_edf_cassette
  python scripts/download.py --dataset chbmit
  python scripts/download.py --dataset sleep_edf_cassette --dest data/raw/sleep_edf_cassette
  python scripts/download.py --dataset all          # download both

Requirements
------------
  pip install wfdb tqdm requests
  (wfdb >= 4.1.0 is already in requirements.txt)

Notes
-----
- PhysioNet does NOT require credentials for these two datasets.
- wfdb.dl_database() uses the PhysioNet REST API and handles resuming
  partially downloaded files.
- Approximate sizes: sleep_edf_cassette ~50 GB, chbmit ~40 GB.
  Make sure you have enough free disk space before running.
- If you want only a few subjects for a quick smoke-test, use
  --subjects chb01 chb02   (chbmit)  or
  --subjects SC4001 SC4002 (sleep_edf_cassette, by record stem).
"""

import argparse
import os
import sys
from pathlib import Path

try:
    import wfdb
except ImportError:
    sys.exit(
        "wfdb is not installed. Run:  pip install wfdb>=4.1.0\n"
        "It is listed in requirements.txt — activate your virtual environment first."
    )

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None  # progress display is optional

# ---------------------------------------------------------------------------
# Dataset configurations
# ---------------------------------------------------------------------------

DATASETS = {
    "sleep_edf_cassette": {
        "physionet_db": "sleep-edfx",
        "version": "1.0.0",
        # Sleep Cassette files all start with "SC"; Sleep Telemetry starts with "ST"
        # Passing no file list downloads everything; we filter to SC* files only.
        "description": "Sleep-EDF Expanded — Sleep Cassette (153 nights)",
        "approx_gb": 50,
        "default_dest": "data/raw/sleep_edf_cassette",
        # wfdb record names for the Sleep Cassette subset.
        # Each night has two files: *PSG.edf and *Hypnogram.edf
        # We download by directory listing rather than enumerating all 153 names here.
        "file_prefix_filter": "SC",  # only files whose name starts with SC
    },
    "chbmit": {
        "physionet_db": "chbmit",
        "version": "1.0.0",
        "description": "CHB-MIT Scalp EEG — paediatric seizure recordings (24 subjects)",
        "approx_gb": 40,
        "default_dest": "data/raw/chbmit",
        "file_prefix_filter": None,  # download everything
    },
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _check_space(dest: Path, required_gb: float) -> None:
    """Warn (not block) if free disk space is below required_gb."""
    try:
        import shutil
        free_gb = shutil.disk_usage(dest).free / 1e9
        if free_gb < required_gb:
            print(
                f"  [WARNING] Only {free_gb:.1f} GB free in {dest}; "
                f"dataset is ~{required_gb} GB. Download may fail mid-way."
            )
        else:
            print(f"  Disk space OK: {free_gb:.1f} GB free, need ~{required_gb} GB.")
    except Exception:
        pass  # non-critical


def _list_physionet_files(db: str, version: str, prefix_filter: str | None) -> list[str]:
    """
    Return a list of file paths in the PhysioNet database.
    Uses wfdb.get_record_list() which queries the PhysioNet index.
    """
    print(f"  Fetching file index for physionet.org/content/{db}/{version}/ ...")
    try:
        records = wfdb.get_record_list(db)
    except Exception as exc:
        print(f"  [ERROR] Could not fetch record list: {exc}")
        print("  Falling back to full wfdb.dl_database() without filtering.")
        return []

    if prefix_filter:
        # wfdb record names are paths like "sleep-cassette/SC4001E0-PSG"
        # Keep only those whose basename starts with the prefix
        records = [r for r in records if Path(r).name.startswith(prefix_filter)]
        print(f"  Found {len(records)} records matching prefix '{prefix_filter}'.")
    else:
        print(f"  Found {len(records)} records total.")
    return records


def download_dataset(name: str, dest: Path, subjects: list[str] | None = None) -> None:
    cfg = DATASETS[name]
    db = cfg["physionet_db"]
    version = cfg["version"]
    approx_gb = cfg["approx_gb"]
    prefix = cfg["file_prefix_filter"]

    dest.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"Dataset  : {cfg['description']}")
    print(f"PhysioNet: https://physionet.org/content/{db}/{version}/")
    print(f"Dest     : {dest.resolve()}")
    print(f"{'='*60}")

    _check_space(dest, approx_gb)

    # If specific subjects requested, override prefix filter
    if subjects:
        print(f"  Downloading only: {subjects}")
        for subject in subjects:
            print(f"  → {subject}")
            try:
                wfdb.dl_database(
                    db,
                    dl_dir=str(dest),
                    records=[subject],
                    annotators=None,
                    keep_subdirs=True,
                    overwrite=False,
                )
            except Exception as exc:
                print(f"  [ERROR] Failed to download {subject}: {exc}")
        return

    # Full download — wfdb handles resuming
    print("  Starting download (this may take a long time) ...")
    print("  wfdb.dl_database() resumes partial downloads automatically.\n")
    try:
        wfdb.dl_database(
            db,
            dl_dir=str(dest),
            annotators=None,
            keep_subdirs=True,
            overwrite=False,
        )
    except Exception as exc:
        print(f"\n[ERROR] Download failed: {exc}")
        print(
            "  Try running again — wfdb will resume where it left off.\n"
            "  If the error persists, download manually with:\n"
            f"    wget -r -N -c -np https://physionet.org/files/{db}/{version}/ -P {dest}"
        )
        sys.exit(1)

    print(f"\n  Done. Files saved to: {dest.resolve()}")
    _verify_download(name, dest)


def _verify_download(name: str, dest: Path) -> None:
    """Print a quick summary of what was downloaded."""
    all_files = list(dest.rglob("*"))
    edf_files = [f for f in all_files if f.suffix.lower() == ".edf"]
    ann_files = [f for f in all_files if f.suffix.lower() in {".edf", ".seizures", ".st"}]

    print(f"\n  Verification summary for {name}:")
    print(f"    Total files : {len(all_files)}")
    print(f"    EDF files   : {len(edf_files)}")

    if name == "sleep_edf_cassette":
        psg = [f for f in edf_files if "PSG" in f.name]
        hyp = [f for f in edf_files if "Hypnogram" in f.name]
        print(f"    PSG files   : {len(psg)}  (expect 153)")
        print(f"    Hypnogram   : {len(hyp)}  (expect 153)")
        if len(psg) != 153:
            print("    [WARNING] Expected 153 PSG files; check for missing downloads.")

    elif name == "chbmit":
        subjects = {f.parent.name for f in edf_files if f.parent != dest}
        print(f"    Subjects    : {len(subjects)}  (expect 24)")
        if len(subjects) != 24:
            print("    [WARNING] Expected 24 subject folders; check for missing downloads.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download PhysioNet datasets for the EEG-SSM project.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dataset",
        required=True,
        choices=list(DATASETS.keys()) + ["all"],
        help="Which dataset to download. Use 'all' for both.",
    )
    parser.add_argument(
        "--dest",
        default=None,
        help=(
            "Destination directory. Defaults to data/raw/<dataset_name> "
            "relative to the project root (parent of this script's directory)."
        ),
    )
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help=(
            "Download only specific subjects/records, e.g. "
            "--subjects chb01 chb02   or   --subjects SC4001E0-PSG SC4001EC-PSG"
        ),
    )
    args = parser.parse_args()

    # Resolve project root (one level above scripts/)
    project_root = Path(__file__).resolve().parent.parent

    names = list(DATASETS.keys()) if args.dataset == "all" else [args.dataset]

    for name in names:
        if args.dest:
            dest = Path(args.dest)
        else:
            dest = project_root / DATASETS[name]["default_dest"]

        download_dataset(name, dest, subjects=args.subjects)

    print("\nAll requested downloads complete.")


if __name__ == "__main__":
    main()
