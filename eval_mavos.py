import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

res = pd.read_csv("mavos_results.csv")
man = pd.read_csv("data/mavos_processed/mavos_manifest_short.csv")
df = res.merge(man, left_on="filepath", right_on="short_name")
print(f"Matched {len(df)} of {len(res)} results to the manifest\n")

for c in ["video_fake", "audio_fake", "open_set_model", "open_set_language"]:
    df[c] = df[c].astype(str).str.lower() == "true"

y = (df["label"] == "fake").astype(int)
s = df["final_score"]
print(f"AUC-ROC: {roc_auc_score(y, s):.3f}   (paper: 0.580)")
for t in (0.5, 0.35):
    p = (s >= t).astype(int)
    print(f"tau={t}: balanced acc {balanced_accuracy_score(y, p):.3f} | fakes caught {p[y == 1].mean():.1%} "
          f"| real flagged {((p == 1) & (y == 0)).sum()} of {(y == 0).sum()}")

fake, real = df["label"] == "fake", df["label"] == "real"
def group(mask, name):
    sub = df[mask | real]
    yy = (sub["label"] == "fake").astype(int)
    print(f"  {name:28s} n={int(mask.sum()):3d}  AUC {roc_auc_score(yy, sub['final_score']):.3f}  "
          f"caught {(df.loc[mask, 'final_score'] >= 0.5).mean():.0%}")

print("\nBy type of fake (each vs. all real clips):")
group(fake & df["video_fake"] & ~df["audio_fake"], "fake video, real audio")
group(fake & df["video_fake"] & df["audio_fake"], "fake video, fake audio")
group(fake & ~df["video_fake"] & df["audio_fake"], "real video, fake audio")

print("\nBy generator:")
for g in sorted(df.loc[fake, "generative_method"].unique()):
    group(fake & (df["generative_method"] == g), g)

print("\nOpen-set splits:")
group(fake & ~df["open_set_model"] & ~df["open_set_language"], "in-domain")
group(fake & df["open_set_model"], "unseen generator")
group(fake & df["open_set_language"], "unseen language")

print("\nPer-agent AUC:")
for c in [c for c in df.columns if c.startswith("score_")]:
    print(f"  {c:38s} {roc_auc_score(y, df[c]):.3f}")