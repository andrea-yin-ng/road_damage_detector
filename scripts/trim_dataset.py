"""Delete images that are not in data/manifest.csv. Dry run unless --delete is passed."""
import os
import sys
import pandas as pd

root = "data/RDD2022"
keep = set(os.path.normpath(os.path.join(root, p))
           for p in pd.read_csv("data/manifest.csv").image.str.replace("\\", "/", regex=False))

extra, size = [], 0
for dirpath, _, files in os.walk(root):
    for f in files:
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            path = os.path.normpath(os.path.join(dirpath, f))
            if path not in keep:
                extra.append(path)
                size += os.path.getsize(path)

print(f"keep {len(keep)} images, remove {len(extra)} images ({size / 1e9:.1f} GB)")
if "--delete" in sys.argv:
    for p in extra:
        os.remove(p)
    print("deleted")