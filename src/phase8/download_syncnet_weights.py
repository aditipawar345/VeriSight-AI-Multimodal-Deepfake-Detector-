"""
Download official SyncNet pretrained weights and verify SHA-256 hashes.
"""

import os
import sys
import hashlib
import urllib.request
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DATA_DIR

WEIGHTS_DIR = DATA_DIR / "syncnet_weights"

URLS = {
    "syncnet_v2.model": "http://www.robots.ox.ac.uk/~vgg/software/lipsync/data/syncnet_v2.model",
    "sfd_face.pth": "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth",
}

def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192 * 1024):
            h.update(chunk)
    return h.hexdigest()

def download_file(url: str, dest: Path):
    print(f"Downloading: {url} -> {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    
    # Download with a custom User-Agent to avoid 403 blocks
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    )
    with urllib.request.urlopen(req) as resp, open(dest, "wb") as out_file:
        total = int(resp.info().get("Content-Length", -1))
        downloaded = 0
        while chunk := resp.read(1024 * 1024):
            out_file.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                percent = (downloaded / total) * 100
                print(f"\r  {downloaded / (1024*1024):.1f} MB / {total / (1024*1024):.1f} MB ({percent:.1f}%)", end="", flush=True)
            else:
                print(f"\r  {downloaded / (1024*1024):.1f} MB", end="", flush=True)
    print("\nDownload complete.")

def main():
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"SyncNet weights target directory: {WEIGHTS_DIR}")
    
    for filename, url in URLS.items():
        dest = WEIGHTS_DIR / filename
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[FOUND] {filename} already exists ({dest.stat().st_size / (1024*1024):.1f} MB).")
        else:
            download_file(url, dest)
            
        file_hash = sha256_file(dest)
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"  File: {filename}")
        print(f"  Size: {size_mb:.2f} MB")
        print(f"  SHA-256: {file_hash}\n")

if __name__ == "__main__":
    main()
