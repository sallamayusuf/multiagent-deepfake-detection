"""
Add the health-check columns to an existing results CSV without re-running
the detectors. Uses exactly the same rules as apply_health_check() in the new
src/orchestrator.py: they depend only on the .npz input and on which agents
failed (score -1), so the result is identical to a full re-score.

Usage:
    python add_health_columns.py mavos_results.csv data/mavos_processed/test mavos_results_health.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HEALTH_CONFIG = {"min_face_frames": 10, "min_audio_seconds": 1.0, "min_audio_rms": 1e-4}
SR = 16000
AGENT_COLS = ["score_Visual (Spatial)", "score_Audio (Mel+CNN)", "score_Audio Forensics (ECAPA)",
              "score_Cross-Modal (Lip-Sync)", "score_Facial Biometric (Quality)"]

in_csv, npz_dir, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
df = pd.read_csv(in_csv)
missing_cols = [c for c in AGENT_COLS if c not in df.columns]
if missing_cols:
    sys.exit(f"Missing agent columns: {missing_cols}")

rows, not_found = [], []
for i, r in df.iterrows():
    path = os.path.join(npz_dir, os.path.basename(r["filepath"]))
    if not os.path.exists(path):
        not_found.append(r["filepath"])
        rows.append({})
        continue
    with np.load(path, allow_pickle=True) as d:
        faces, wav = d["faces"], d["waveform"]
        n_faces = int(faces.shape[0]) if faces.ndim == 4 else 0
        w = wav.astype(np.float32).ravel()
        audio_s = w.size / SR if w.size else 0.0
        rms = float(np.sqrt(np.mean(w ** 2))) if w.size else 0.0

    reasons = [f"agent_failed:{c[len('score_'):]}" for c in AGENT_COLS if float(r[c]) < 0]
    if n_faces < HEALTH_CONFIG["min_face_frames"]:
        reasons.append(f"few_face_frames:{n_faces}")
    if audio_s < HEALTH_CONFIG["min_audio_seconds"]:
        reasons.append(f"short_audio:{audio_s:.2f}s")
    elif rms < HEALTH_CONFIG["min_audio_rms"]:
        reasons.append(f"silent_audio:rms={rms:.2e}")

    rows.append({
        "gated_verdict": "Insufficient evidence" if reasons else r["system_verdict"],
        "health_status": "FAIL" if reasons else "OK",
        "health_reasons": ";".join(reasons),
        "n_face_frames": n_faces,
        "audio_seconds": round(audio_s, 2),
        "audio_rms": rms,
    })
    if (i + 1) % 100 == 0:
        print(f"{i + 1}/{len(df)}")

if not_found:
    sys.exit(f"{len(not_found)} npz files not found in {npz_dir}, e.g. {not_found[:3]}")

out = pd.concat([df, pd.DataFrame(rows)], axis=1)
out.to_csv(out_csv, index=False)
fail = out["health_status"].eq("FAIL")
print(f"\nSaved {out_csv}: {len(out)} clips, {fail.sum()} marked Insufficient evidence")
kinds = out.loc[fail, "health_reasons"].str.split(";").explode().str.split(":").str[0]
print(kinds.value_counts().to_string() if len(kinds) else "  (none)")