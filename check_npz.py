import sys, os, glob
from collections import Counter
import numpy as np

folder = sys.argv[1]
files = sorted(glob.glob(os.path.join(folder, "*.npz")))
others = [f for f in os.listdir(folder) if not f.endswith(".npz")]
print("Folder:", folder)
print("npz files:", len(files))
if others:
    print("Other files (possible leftovers from the crash):", len(others), others[:10])

bad, labels, face_shapes, audio_issues = [], Counter(), Counter(), []
for i, f in enumerate(files):
    try:
        with np.load(f, allow_pickle=True) as d:
            if i == 0:
                print("Keys in first file:", d.files)
            faces, wav, lab = d["faces"], d["waveform"], d["label"]
            face_shapes[faces.shape] += 1
            labels[str(lab)] += 1
            if wav.size == 0 or not np.isfinite(wav).all():
                audio_issues.append(os.path.basename(f))
    except Exception as e:
        bad.append((os.path.basename(f), repr(e)[:100]))

print("Labels:", dict(labels))
print("Face shapes:", dict(face_shapes))
print("Empty or broken audio:", len(audio_issues), audio_issues[:10])
print("Unreadable files:", len(bad))
for name, err in bad:
    print("  ", name, "->", err)