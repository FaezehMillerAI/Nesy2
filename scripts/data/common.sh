#!/usr/bin/env bash
# Shared settings for the data scripts. Source this file; do not run it directly.
set -euo pipefail

: "${SECURE_DATA:?Set SECURE_DATA to the absolute path of your secure_data folder, e.g. export SECURE_DATA=/home/me/projects/secure_data}"

PHYSIONET="${PHYSIONET_URL:-https://physionet.org/files}"   # override only for testing
JPG_VER="${JPG_VER:-2.1.0}"          # MIMIC-CXR-JPG
CXR_VER="${CXR_VER:-2.1.0}"          # MIMIC-CXR (reports only)
IMAGENOME_VER="${IMAGENOME_VER:-1.0.0}"
REXVAL_VER="${REXVAL_VER:-1.0.0}"
REXERR_VER="${REXERR_VER:-1.0.0}"
MSCXR_VER="${MSCXR_VER:-1.1.0}"      # check the MS-CXR page for the latest version and override if needed
PARALLEL="${PARALLEL:-4}"            # simultaneous downloads; 4 is polite to PhysioNet, max ~8
RESIZE_TO="${RESIZE_TO:-512}"

JPG_BASE="$PHYSIONET/mimic-cxr-jpg/$JPG_VER"
JPG_DIR="$SECURE_DATA/mimic-cxr-jpg"            # original-resolution JPGs (val/test)
JPG512_DIR="$SECURE_DATA/mimic-cxr-jpg-512"     # resized JPGs (train, frontal)
MANIFEST_DIR="$SECURE_DATA/manifests"
TMP_DIR="$SECURE_DATA/_tmp_download"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

check_netrc() {
  local f="$HOME/.netrc"
  if [[ ! -f "$f" ]] || ! grep -q "machine physionet.org" "$f"; then
    echo "ERROR: ~/.netrc with your PhysioNet login is missing. See docs/DATA_ACQUISITION.md Step 2." >&2; exit 1
  fi
  local perm; perm=$(stat -c %a "$f" 2>/dev/null || stat -f %Lp "$f")
  if [[ "$perm" != "600" && "$perm" != "400" ]]; then
    echo "ERROR: ~/.netrc must be private. Run: chmod 600 ~/.netrc" >&2; exit 1
  fi
}

check_repo_separation() {
  local repo; repo="$(cd "$SCRIPT_DIR/../.." && pwd)"
  case "$SECURE_DATA" in "$repo"*) echo "ERROR: SECURE_DATA must be OUTSIDE the repo ($repo)." >&2; exit 1;; esac
}

free_gb() { df -Pk "$1" | awk 'NR==2 {printf "%d", $4/1024/1024}'; }

# Download a list of relative paths (one per line) from a PhysioNet base URL into a destination root,
# skipping files that already exist with non-zero size. Parallel, resumable.
download_list() {
  local list="$1" base="$2" dest="$3"
  mkdir -p "$dest"
  local pending; pending="$(mktemp)"
  while IFS= read -r rel; do
    [[ -z "$rel" ]] && continue
    [[ -s "$dest/$rel" ]] || echo "$rel"
  done < "$list" > "$pending"
  local n; n=$(wc -l < "$pending" | tr -d ' ')
  echo "  $n files to download (of $(wc -l < "$list" | tr -d ' ')) -> $dest"
  if [[ "$n" -gt 0 ]]; then
    # --cut-dirs=3 turns /files/<project>/<version>/files/pXX/... into files/pXX/...
    xargs -P "$PARALLEL" -I{} wget -q -c -x -nH --cut-dirs=3 -P "$dest" "$base/{}" < "$pending" || true
  fi
  rm -f "$pending"
}
