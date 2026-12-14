#!/usr/bin/env bash
# Step 3: metadata CSVs, reports, and the annotation-only datasets. No images.
source "$(dirname "$0")/common.sh"
check_netrc; check_repo_separation

echo "== MIMIC-CXR-JPG $JPG_VER: top-level CSVs and checksums (no images)"
mkdir -p "$JPG_DIR"
wget -r -l 1 -np -nH --cut-dirs=3 -N -c -e robots=off \
     -A "*.csv.gz,*.csv,SHA256SUMS.txt,LICENSE.txt,README*" -R "index.html*" \
     -P "$JPG_DIR" "$JPG_BASE/"

echo "== MIMIC-CXR $CXR_VER: reports zip + record lists only (NO DICOM)"
mkdir -p "$SECURE_DATA/mimic-cxr-reports"
wget -r -l 1 -np -nH --cut-dirs=3 -N -c -e robots=off \
     -A "mimic-cxr-reports.zip,*.csv.gz,SHA256SUMS.txt,LICENSE.txt" -R "index.html*" \
     -P "$SECURE_DATA/mimic-cxr-reports" "$PHYSIONET/mimic-cxr/$CXR_VER/"

fetch_project() {   # whole small annotation-only project
  local slug="$1" ver="$2" dest="$3"
  echo "== $slug $ver -> $dest"
  mkdir -p "$dest"
  wget -r -np -nH --cut-dirs=3 -N -c -e robots=off -R "index.html*" -P "$dest" "$PHYSIONET/$slug/$ver/" \
    || echo "  WARNING: $slug failed. Did you sign its DUA on PhysioNet? (see Troubleshooting)"
}
fetch_project chest-imagenome "$IMAGENOME_VER" "$SECURE_DATA/chest-imagenome"
fetch_project rexval-dataset  "$REXVAL_VER"    "$SECURE_DATA/rexval"
fetch_project rexerr-v1       "$REXERR_VER"    "$SECURE_DATA/rexerr"
fetch_project ms-cxr          "$MSCXR_VER"     "$SECURE_DATA/ms-cxr"

echo "== Sizes"
du -sh "$JPG_DIR" "$SECURE_DATA/mimic-cxr-reports" "$SECURE_DATA/chest-imagenome" \
       "$SECURE_DATA/rexval" "$SECURE_DATA/rexerr" "$SECURE_DATA/ms-cxr" 2>/dev/null || true
echo "Done. Next: python3 scripts/data/02_build_manifests.py"
