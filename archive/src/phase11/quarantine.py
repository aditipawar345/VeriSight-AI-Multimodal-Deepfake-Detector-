
# Quarantine script for Phase 11
# Moves split/manifest/amendment02 files to superseded_phase11/
# Records SHA-256 and timestamps

import os, hashlib, shutil, datetime
from pathlib import Path

PROJECT = Path("C:/deepfake-detector")
MANIFESTS = PROJECT / "data" / "manifests"
DOCS = PROJECT / "docs"
DEST = MANIFESTS / "superseded_phase11"

DEST.mkdir(parents=True, exist_ok=True)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest().upper()

def file_times(path):
    st = os.stat(path)
    ct = datetime.datetime.fromtimestamp(st.st_ctime).isoformat()
    mt = datetime.datetime.fromtimestamp(st.st_mtime).isoformat()
    return ct, mt

records = []

# 1. Find all manifest/split files in data/manifests/
for f in sorted(MANIFESTS.iterdir()):
    if f.is_file() and ("split" in f.name.lower() or "manifest" in f.name.lower() or "phase11" in f.name.lower()):
        ct, mt = file_times(f)
        h = sha256(f)
        records.append((f.name, h, ct, mt, "data/manifests/"))
        shutil.move(str(f), str(DEST / f.name))

# 2. Move analysis_plan_phase11_amendment02.md
amend02 = DOCS / "analysis_plan_phase11_amendment02.md"
if amend02.exists():
    ct, mt = file_times(amend02)
    h = sha256(amend02)
    records.append((amend02.name, h, ct, mt, "docs/"))
    shutil.move(str(amend02), str(DEST / amend02.name))

# Print quarantine record
print("=" * 100)
print("QUARANTINE RECORD — Files Moved to data/manifests/superseded_phase11/")
print("=" * 100)
for name, h, ct, mt, src in records:
    print(f"File: {name}")
    print(f"  Source:       {src}")
    print(f"  SHA-256:      {h}")
    print(f"  Created:      {ct}")
    print(f"  Modified:     {mt}")
    print()

# 3. List files created/modified since amendment01 in src/phase11/, docs/, results/phase11/
amend01_mtime = os.stat(str(DOCS / "analysis_plan_phase11_amendment01.md")).st_mtime

print("=" * 100)
print("FILES CREATED OR MODIFIED SINCE analysis_plan_phase11_amendment01.md")
print(f"(amendment01 mtime: {datetime.datetime.fromtimestamp(amend01_mtime).isoformat()})")
print("=" * 100)

dirs_to_scan = [
    PROJECT / "src" / "phase11",
    DOCS,
    PROJECT / "results" / "phase8",  # claims_ledger.csv is here
]

# Also check results/phase11 if it exists
rp11 = PROJECT / "results" / "phase11"
if rp11.exists():
    dirs_to_scan.append(rp11)

for d in dirs_to_scan:
    if not d.exists():
        continue
    for f in sorted(d.rglob("*")):
        if f.is_file():
            st = os.stat(f)
            mt = st.st_mtime
            ct = st.st_ctime
            rel = f.relative_to(PROJECT)
            ct_s = datetime.datetime.fromtimestamp(ct).isoformat()
            mt_s = datetime.datetime.fromtimestamp(mt).isoformat()
            if mt >= amend01_mtime or ct >= amend01_mtime:
                print(f"{rel}")
                print(f"  Created: {ct_s}  Modified: {mt_s}")
