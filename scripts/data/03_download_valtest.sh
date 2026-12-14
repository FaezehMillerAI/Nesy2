#!/usr/bin/env bash
# Step 5: official validate + test images, all views, ORIGINAL resolution (~8k images, roughly 10-15 GB).
# Resumable: just re-run. Corrupt files are detected by checksum, deleted, and re-downloaded.
source "$(dirname "$0")/common.sh"
check_netrc; check_repo_separation
LIST="$MANIFEST_DIR/mimic_valtest_all.txt"
SUMS="$JPG_DIR/SHA256SUMS.txt"
[[ -f "$LIST" ]] || { echo "Run 02_build_manifests.py first."; exit 1; }
[[ -f "$SUMS" ]] || { echo "Missing $SUMS. Run 01_download_small_files.sh first."; exit 1; }
echo "Free space on data drive: $(free_gb "$SECURE_DATA") GB (need ~20 GB)"
for attempt in 1 2 3; do
  echo "== Attempt $attempt"
  download_list "$LIST" "$JPG_BASE" "$JPG_DIR"
  if python3 "$SCRIPT_DIR/verify_checksums.py" --root "$JPG_DIR" --list "$LIST" --sums "$SUMS" --delete-bad; then break; fi
done
python3 "$SCRIPT_DIR/05_verify.py" --stage valtest
