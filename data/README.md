# data/

This directory holds all dataset files. It is split into two levels:

```
data/
├── raw/                        # Downloaded original files — do not modify
│   ├── sleep_edf_cassette/     # Sleep-EDF Expanded, Sleep Cassette part (153 nights)
│   └── chbmit/                 # CHB-MIT Scalp EEG (paediatric seizure recordings)
└── processed/                  # Preprocessed float16 arrays + split manifests
    ├── sleep_edf_cassette/
    └── chbmit/
```

> **Neither `raw/` nor `processed/` are tracked by git.**
> Add both to `.gitignore` once the directories are populated.

---

## Datasets

### Sleep-EDF Expanded — Sleep Cassette
- **Source:** <https://physionet.org/content/sleep-edfx/1.0.0/>
- **Licence:** ODC-By 1.0 (open)
- **Size:** 153 PSG recordings (≈ 50 GB raw EDF + hypnogram files)
- **Channels used:** Fpz-Cz, Pz-Oz EEG
- **Sampling rate:** 100 Hz
- **Labels:** R&K staging → merge S3+S4 into N3 for AASM compatibility
- **Download:** `python scripts/download.py --dataset sleep_edf_cassette`

### CHB-MIT Scalp EEG
- **Source:** <https://physionet.org/content/chbmit/1.0.0/>
- **Licence:** ODC-By 1.0 (open)
- **Size:** 24 subjects, multi-hour EDF recordings (≈ 40 GB raw)
- **Channels used:** common bipolar montage across subjects
- **Sampling rate:** 256 Hz (most subjects)
- **Labels:** seizure onset/offset annotations in `.seizures` files
- **Download:** `python scripts/download.py --dataset chbmit`

---

## Processed layout (after running preprocessing)

```
processed/
└── sleep_edf_cassette/
│   ├── epochs/          # float16 .npy arrays, one file per recording
│   ├── labels/          # integer label arrays aligned to epochs
│   └── splits.json      # subject-wise train/val/test fold definitions
└── chbmit/
    ├── windows/         # float16 .npy arrays, fixed-length windows
    ├── labels/          # binary seizure/non-seizure per window
    └── splits.json      # LOSO subject assignments
```

Run preprocessing with:
```bash
python -m src.data.preprocess --config configs/sleep_edf.yaml
python -m src.data.preprocess --config configs/chbmit.yaml
```
