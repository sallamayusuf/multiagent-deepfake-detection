import os, csv, shutil
import numpy as np

ROOT = os.path.abspath(r"data\mavos_processed")
TEST = os.path.join(ROOT, "test")
LONG = lambda p: "\\\\?\\" + os.path.abspath(p)      # lets Windows handle paths over 260 characters

# 1) Find every .npz, whether still in a subfolder or already moved
found = {}
for dirpath, _, files in os.walk(LONG(TEST)):
    for f in files:
        if f.endswith(".npz"):
            found[f] = os.path.join(dirpath, f)
print("npz files found:", len(found))

# 2) Rename each manifest entry to a short name in test\
rows = list(csv.DictReader(open(os.path.join(ROOT, "mavos_manifest.csv"), encoding="utf-8")))
missing = 0
for i, r in enumerate(rows):
    old = os.path.basename(r["npz_path"])
    short = f"mv{i:04d}_{r['language']}_{r['generative_method']}_label_{r['label']}.npz"
    r["short_name"] = short
    src = found.get(old)
    if src is None:
        if os.path.exists(os.path.join(TEST, short)):
            continue                                   # already renamed on an earlier run
        missing += 1; print("MISSING:", old[:80]); continue
    shutil.move(src, LONG(os.path.join(TEST, short)))

# 3) Save the new manifest and remove the empty subfolders
with open(os.path.join(ROOT, "mavos_manifest_short.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
for dirpath, dirs, files in sorted(os.walk(LONG(TEST)), key=lambda x: -len(x[0])):
    if dirpath != LONG(TEST) and not os.listdir(dirpath):
        os.rmdir(dirpath)

final = [f for f in os.listdir(TEST) if f.endswith(".npz")]
print(f"In test\\ now: {len(final)} (real {sum('_label_real' in f for f in final)}, "
      f"fake {sum('_label_fake' in f for f in final)}) | missing: {missing}")

# 4) Format check against the PolyGlotFake layout: faces (n, 299, 299, 3), waveform (samples,), label (1,)
d = np.load(os.path.join(TEST, final[0]), allow_pickle=True)
print("Sample file:", final[0], {k: d[k].shape for k in d.files})