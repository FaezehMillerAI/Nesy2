#!/usr/bin/env python3
"""PhysioNet downloader using only the Python standard library (no wget, no Homebrew).

Resumable, parallel, and every file is checked against PhysioNet's SHA256SUMS.txt.
Prints only counts and file names, never file contents.

Usage (from the repo folder, with SECURE_DATA set):
  python3 scripts/data/pydl.py sums                     # get MIMIC-CXR-JPG SHA256SUMS.txt (needed first)
  python3 scripts/data/pydl.py valtest                  # val + test images, original resolution
  python3 scripts/data/pydl.py train                    # train frontal images, folder by folder, resized to 512 px
  python3 scripts/data/pydl.py train p10 p11            # only some folders
  python3 scripts/data/pydl.py get mimic-cxr 2.1.0 mimic-cxr-reports.zip   # any single file(s)

Login: uses ~/.netrc if present, otherwise asks for your PhysioNet username/password once per run.
"""
import argparse
import base64
import concurrent.futures as cf
import getpass
import hashlib
import netrc
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = os.environ.get("PHYSIONET_URL", "https://physionet.org/files")
JPG = ("mimic-cxr-jpg", os.environ.get("JPG_VER", "2.1.0"))
UA = os.environ.get("PYDL_UA", "Wget/1.21.4")
AUTH = None


class AuthError(Exception):
    pass


def make_auth():
    user = pw = None
    try:
        a = netrc.netrc().authenticators("physionet.org")
        if a:
            user, _, pw = a
    except (FileNotFoundError, netrc.NetrcParseError):
        pass
    if not user:
        user = input("PhysioNet username: ").strip()
        pw = getpass.getpass("PhysioNet password (nothing shows while typing): ")
    return "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode()


def fetch(url, dest=None, sha=None, retries=4):
    """Download url to dest (or return bytes if dest is None). Verifies sha256 when given."""
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Authorization": AUTH, "User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                if dest is None:
                    data = r.read()
                    if data[:200].lstrip().lower().startswith((b"<!doctype html", b"<html")) and not url.endswith("/"):
                        raise AuthError("Got a web page instead of the file (login or access problem).")
                    return data
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_name(dest.name + ".part")
                h = hashlib.sha256()
                with open(tmp, "wb") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        h.update(chunk)
            if sha and h.hexdigest() != sha:
                tmp.unlink(missing_ok=True)
                raise IOError("checksum mismatch")
            os.replace(tmp, dest)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 401:
                raise AuthError("401 Unauthorized: wrong PhysioNet username or password.")
            if e.code == 403:
                raise AuthError("403 Forbidden: sign this project's data use agreement on PhysioNet.")
            if e.code == 404:
                raise FileNotFoundError(url)
            last = e
        except AuthError:
            raise
        except Exception as e:  # network hiccup, timeout, checksum
            last = e
        time.sleep(2 * (attempt + 1))
    raise IOError(f"failed after {retries} attempts: {url} ({type(last).__name__})")


def sha_ok(path, sha):
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if not sha:
        return True
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == sha


def load_sums(path):
    sums = {}
    for line in open(path):
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            sums[parts[1]] = parts[0]
    return sums


def download_list(rels, base_url, dest_root, sums, workers):
    todo = [r for r in rels if not sha_ok(dest_root / r, sums.get(r))]
    print(f"  {len(rels) - len(todo)} already done, {len(todo)} to download -> {dest_root}")
    ok = fail = 0
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch, f"{base_url}/{r}", dest_root / r, sums.get(r)): r for r in todo}
        for i, fu in enumerate(cf.as_completed(futs), 1):
            try:
                fu.result()
                ok += 1
            except AuthError as e:
                ex.shutdown(wait=False, cancel_futures=True)
                sys.exit(f"STOPPED: {e}")
            except Exception:
                fail += 1
            if i % 200 == 0 or i == len(todo):
                rate = i / max(time.time() - t0, 1e-6)
                print(f"  {i}/{len(todo)} ({rate:.1f} files/s), failed so far: {fail}", flush=True)
    return ok, fail


def root():
    r = Path(os.environ.get("SECURE_DATA", "")).expanduser()
    if not str(r) or not r.is_dir():
        sys.exit("Set SECURE_DATA first, e.g.: export SECURE_DATA=~/research/secure_data")
    return r


def cmd_sums(args):
    r = root()
    dest = r / "mimic-cxr-jpg" / "SHA256SUMS.txt"
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"Already present: {dest}")
        return
    print("Downloading MIMIC-CXR-JPG SHA256SUMS.txt (checksum list, ~40 MB)...")
    fetch(f"{BASE}/{JPG[0]}/{JPG[1]}/SHA256SUMS.txt", dest)
    print(f"  saved: {dest} ({len(load_sums(dest))} entries)")


def jpg_setup():
    r = root()
    sums_f = r / "mimic-cxr-jpg" / "SHA256SUMS.txt"
    if not sums_f.is_file():
        sys.exit("Run first: python3 scripts/data/pydl.py sums")
    return r, load_sums(sums_f), f"{BASE}/{JPG[0]}/{JPG[1]}"


def cmd_valtest(args):
    r, sums, base = jpg_setup()
    lst = r / "manifests" / "mimic_valtest_all.txt"
    if not lst.is_file():
        sys.exit("Run first: python3 scripts/data/02_build_manifests.py")
    rels = [l.strip() for l in open(lst) if l.strip()]
    for attempt in range(3):
        ok, fail = download_list(rels, base, r / "mimic-cxr-jpg", sums, args.workers)
        if fail == 0:
            break
        print(f"  retrying {fail} failed files (round {attempt + 2})")
    missing = sum(not sha_ok(r / "mimic-cxr-jpg" / x, sums.get(x)) for x in rels)
    print(f"Val/test done: {len(rels) - missing}/{len(rels)} verified, {missing} missing.")
    if missing:
        print("Re-run the same command to fetch the missing files.")


def cmd_train(args):
    r, sums, base = jpg_setup()
    here = Path(__file__).parent
    folders = args.folders or [f"p1{i}" for i in range(10)]
    tmp, out = r / "_tmp_download", r / "mimic-cxr-jpg-512"
    for top in folders:
        lst = r / "manifests" / f"mimic_train_frontal_{top}.txt"
        flag = out / f".done_{top}"
        if flag.exists():
            print(f"== {top}: already done")
            continue
        if not lst.is_file():
            print(f"== {top}: no manifest, skipping")
            continue
        rels = [l.strip() for l in open(lst) if l.strip()]
        print(f"== {top}: {len(rels)} frontal train images")
        for attempt in range(3):
            ok, fail = download_list(rels, base, tmp, sums, args.workers)
            if fail == 0:
                break
        subprocess.run(["nice", "-n", "10", sys.executable, str(here / "resize_images.py"), "--src", str(tmp),
                        "--dst", str(out), "--list", str(lst), "--size", str(args.size)], check=False)
        missing = sum(not (out / x).is_file() for x in rels)
        if missing == 0:
            subprocess.run(["rm", "-rf", str(tmp / "files" / top)], check=False)
            flag.parent.mkdir(parents=True, exist_ok=True)
            flag.touch()
            print(f"  {top} done; originals deleted")
        else:
            print(f"  {top}: {missing} resized files missing; originals kept. Re-run later.")


def cmd_get(args):
    r = root()
    dest_names = {"mimic-cxr": "mimic-cxr-reports", "mimic-cxr-jpg": "mimic-cxr-jpg"}
    dest = r / dest_names.get(args.project, args.project)
    for rel in args.files:
        target = dest / rel
        if target.is_file() and target.stat().st_size > 0:
            print(f"  already present: {target}")
            continue
        print(f"  downloading {args.project}/{args.version}/{rel}")
        fetch(f"{BASE}/{args.project}/{args.version}/{rel}", target)
        print(f"  saved: {target}")


def main():
    global AUTH
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("PARALLEL", "4")),
                    help="parallel downloads (default 4; max 8 to be polite)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sums")
    sub.add_parser("valtest")
    t = sub.add_parser("train")
    t.add_argument("folders", nargs="*")
    t.add_argument("--size", type=int, default=int(os.environ.get("RESIZE_TO", "512")))
    g = sub.add_parser("get")
    g.add_argument("project")
    g.add_argument("version")
    g.add_argument("files", nargs="+")
    args = ap.parse_args()
    args.workers = max(1, min(args.workers, 8))
    AUTH = make_auth()
    try:
        {"sums": cmd_sums, "valtest": cmd_valtest, "train": cmd_train, "get": cmd_get}[args.cmd](args)
    except AuthError as e:
        sys.exit(f"STOPPED: {e}")
    except FileNotFoundError as e:
        sys.exit(f"Not found on PhysioNet: {e}. Check the file name/version on the project page.")


if __name__ == "__main__":
    main()
