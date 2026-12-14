#!/usr/bin/env bash
# Step 8 (needed from Phase A2): official TRAIN frontal images, downloaded one top folder at a time,
# checksum-verified, resized to ${RESIZE_TO}px (longest side), originals deleted.
# Peak disk ~40-60 GB; final ~15-25 GB. Run inside tmux/screen; it is resumable (just re-run).
# Usage: bash 04_download_train_frontal_resized.sh            # all folders p10..p19
#        bash 04_download_train_frontal_resized.sh p10 p11    # selected folders
source "$(dirname "$0")/common.sh"
check_netrc; check_repo_separation
FOLDERS=("$@"); [[ ${#FOLDERS[@]} -eq 0 ]] && FOLDERS=(p10 p11 p12 p13 p14 p15 p16 p17 p18 p19)
SUMS="$JPG_DIR/SHA256SUMS.txt"
[[ -f "$SUMS" ]] || { echo "Missing $SUMS. Run 01_download_small_files.sh first."; exit 1; }

for top in "${FOLDERS[@]}"; do
  LIST="$MANIFEST_DIR/mimic_train_frontal_${top}.txt"
  DONE_FLAG="$JPG512_DIR/.done_${top}"
  [[ -f "$DONE_FLAG" ]] && { echo "== $top already done, skipping"; continue; }
  [[ -f "$LIST" ]] || { echo "== $top: no manifest (no train frontal images there, or run 02_build_manifests.py). Skipping."; continue; }
  echo "== $top: $(wc -l < "$LIST" | tr -d ' ') frontal train images; free space $(free_gb "$SECURE_DATA") GB"
  for attempt in 1 2 3; do
    download_list "$LIST" "$JPG_BASE" "$TMP_DIR"
    if python3 "$SCRIPT_DIR/verify_checksums.py" --root "$TMP_DIR" --list "$LIST" --sums "$SUMS" --delete-bad; then break; fi
    echo "  re-trying failed/corrupt files (attempt $attempt)"
  done
  nice -n 10 python3 "$SCRIPT_DIR/resize_images.py" --src "$TMP_DIR" --dst "$JPG512_DIR" --list "$LIST" --size "$RESIZE_TO"
  # delete originals of this folder only after every resized file exists
  missing=$(while IFS= read -r rel; do [[ -s "$JPG512_DIR/$rel" ]] || echo x; done < "$LIST" | wc -l | tr -d ' ')
  if [[ "$missing" == "0" ]]; then
    rm -rf "$TMP_DIR/files/$top"; touch "$DONE_FLAG"; echo "  $top done (originals deleted)"
  else
    echo "  WARNING: $missing resized files missing for $top; originals kept in $TMP_DIR. Re-run the script."
  fi
done
python3 "$SCRIPT_DIR/05_verify.py" --stage train
