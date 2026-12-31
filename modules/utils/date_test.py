"""Show the creation date of every .mat file, grouped by folder. Read-only.

Usage: python mat_dates.py [data/DataIn]
"""
import os, re, sys, time

def mat_date(path):
    with open(path, "rb") as f:
        header = f.read(116).decode("latin-1")
    m = re.search(r"Created on: (\w{3} \w{3} [ \d]\d \d\d:\d\d:\d\d \d{4})", header)
    if m:
        return m.group(1), "header"
    return time.ctime(os.path.getmtime(path)), "file modified"

root = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "DataIn")
if not os.path.isdir(root):
    sys.exit(f"Folder not found: {root}")

for folder, subdirs, files in os.walk(root):
    subdirs.sort()
    mats = sorted(f for f in files if f.lower().endswith(".mat"))
    if mats:
        print(f"\n{os.path.relpath(folder, root)}  ({len(mats)} files)")
        for name in mats:
            date, source = mat_date(os.path.join(folder, name))
            print(f"  {name:30} {date}  [{source}]")