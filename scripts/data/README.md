# scripts/data: run by YOU (not the agent), in this order. Full guide: docs/DATA_ACQUISITION.md

| Script | Step | What it does |
|---|---|---|
| `01_download_small_files.sh` | 3 | MIMIC-CXR-JPG CSVs + checksums, MIMIC-CXR reports zip (no DICOM), Chest ImaGenome, ReXVal, ReXErr, MS-CXR |
| `02_build_manifests.py` | 4 | Download lists: val/test all views; train frontal per folder p10..p19; split sanity check |
| `03_download_valtest.sh` | 5 | Val/test images at original resolution, checksum-verified, resumable |
| `05_verify.py` | 6, 9 | Writes `secure_data/data_inventory.json` (counts only) |
| `06_check_iu_and_r2gen.py` | 7 | Checks the manually downloaded IU-Xray / R2Gen files |
| `07_download_rexgradient_test.py` | 7b | ReXGradient-160K public test split only (HF licence + token) |
| `04_download_train_frontal_resized.sh` | 8 | Train frontal images, one folder at a time: download, checksum, resize to 512 px, delete originals |
| `common.sh`, `resize_images.py`, `verify_checksums.py` | helpers | |

All scripts need `export SECURE_DATA=/abs/path/to/secure_data` and a private `~/.netrc` (Step 2).
