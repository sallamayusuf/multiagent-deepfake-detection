import pandas as pd
mine = pd.read_csv("my_results_test.csv")
theirs = pd.read_csv("paper_artifacts/source_csvs/analysis_results_with_5_agents.csv")
m = mine.merge(theirs, on="filepath", suffixes=("_mine", "_theirs"))

print("How many clips differ, per score:")
for col in [c for c in mine.columns if c.startswith("score_") or c == "final_score"]:
    d = (m[f"{col}_mine"] - m[f"{col}_theirs"]).abs()
    print(f"  {col:38s} >0.001: {(d>0.001).sum():4d}   >0.01: {(d>0.01).sum():4d}   >0.1: {(d>0.1).sum():3d}   median: {d.median():.6f}")

def errors(df, thr):
    return ((df["final_score"] >= thr) != (df["ground_truth"] == "Fake")).sum()
for name, df in [("Mine", mine), ("Authors'", theirs)]:
    print(f"\n{name} CSV:  errors at 0.5 = {errors(df, 0.5)},  errors at 0.35 = {errors(df, 0.35)}")

big = m[(m["final_score_mine"] - m["final_score_theirs"]).abs() > 0.01]
print(f"\nClips whose final score differs by >0.01: {len(big)}")
print(big[["filepath", "final_score_mine", "final_score_theirs"]].head(15).to_string(index=False))