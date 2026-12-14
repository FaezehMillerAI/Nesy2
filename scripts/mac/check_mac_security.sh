#!/usr/bin/env bash
# PhysioNet-DUA hygiene checks for a Mac. Usage: bash scripts/mac/check_mac_security.sh /abs/path/to/secure_data
set -uo pipefail
DATA="${1:-${SECURE_DATA:-}}"; ok=1
[[ -z "$DATA" ]] && { echo "Give the secure_data path."; exit 1; }
[[ "$(uname)" != "Darwin" ]] && { echo "Not macOS; skipping Mac checks."; exit 0; }
if fdesetup status 2>/dev/null | grep -q "FileVault is On"; then echo "OK   FileVault is on"; else echo "FAIL FileVault is OFF → System Settings › Privacy & Security › FileVault"; ok=0; fi
case "$DATA" in
  "$HOME/Desktop"*|"$HOME/Documents"*) echo "WARN $DATA is under Desktop/Documents. If iCloud 'Desktop & Documents' sync is on, data would upload to iCloud. Move it (e.g., ~/research/secure_data)."; ok=0;;
  *"/Library/Mobile Documents/"*|*"/Library/CloudStorage/"*|*Dropbox*|*OneDrive*|*"Google Drive"*) echo "FAIL $DATA is inside a cloud-synced folder. Move it."; ok=0;;
  *) echo "OK   data path is not in a known synced folder";;
esac
if [[ -d "$DATA" ]]; then
  vol=$(df "$DATA" | awk 'NR==2{print $NF}')
  if diskutil info "$vol" 2>/dev/null | grep -qiE "FileVault:\s+Yes|Encrypted:\s+Yes"; then echo "OK   volume $vol is encrypted"
  else echo "WARN could not confirm encryption of volume $vol (external SSD? format as APFS (Encrypted))"; fi
  if tmutil isexcluded "$DATA" 2>/dev/null | grep -q "\[Excluded\]"; then echo "OK   excluded from Time Machine"
  else echo "INFO not excluded from Time Machine → use an ENCRYPTED backup disk, or run: sudo tmutil addexclusion -p \"$DATA\""; fi
fi
[[ $ok == 1 ]] && echo "Mac security checks passed." || echo "Fix the items above before downloading PhysioNet data."
