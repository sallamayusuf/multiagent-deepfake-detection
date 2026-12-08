"""
LLM orchestrator (thesis contribution, version 1).

Reads the per-clip CSV written by src/orchestrator.py (agent scores + health
check columns), asks an LLM to reason over that evidence, and writes one of
four decisions per clip:

    AUTHENTIC   - evidence is consistent with a real recording
    FRAUD       - evidence is consistent with a deepfake
    SUSPICIOUS  - evidence conflicts; send to a human reviewer
    RECAPTURE   - input too thin to judge; ask the citizen to record again

The LLM never sees video, faces or audio: only the numbers in the CSV.

Fixed safety rules (applied in code, not left to the LLM):
  * If the health check failed, AUTHENTIC is not allowed. An LLM answer of
    AUTHENTIC is changed to RECAPTURE and the change is logged.
  * If the LLM reply cannot be parsed, the clip becomes SUSPICIOUS.

The installed anthropic SDK does not accept a temperature argument, so the
model's default sampling is used. Because every reply is cached, a re-run
reuses exactly the same decisions.

Every prompt and reply is cached in a .jsonl file, so re-running the script
does not call the API again for clips it has already seen.

Usage (from the repo folder, with ANTHROPIC_API_KEY set):
    python llm_orchestrator.py my_results_val.csv --limit 20      # trial run
    python llm_orchestrator.py my_results_val.csv                 # full run
    python llm_orchestrator.py mavos_results_health.csv --model claude-sonnet-5 --limit 50
"""
import argparse
import hashlib
import json
import os
import sys
import time

import pandas as pd

AGENTS = {
    "score_Facial Biometric (Quality)":
        "Face Quality (EfficientNet-B0 on face crops + sharpness/high-frequency maps). Visual.",
    "score_Visual (Spatial)":
        "Xception on face crops; looks for spatial manipulation artefacts. Visual.",
    "score_Cross-Modal (Lip-Sync)":
        "Lip-sync model; checks whether mouth movement matches the audio. Audio-visual.",
    "score_Audio Forensics (ECAPA)":
        "ECAPA-TDNN voice embedding + 11 prosody/artefact features; detects synthetic voice. Audio.",
    "score_Audio (Mel+CNN)":
        "CNN on the mel spectrogram; detects synthetic audio. Audio.",
}

SYSTEM_PROMPT = """You are the decision agent in a deepfake-verification system used for \
citizen applications (for example pension proof-of-life videos). Five detector agents have \
already analysed a short video. You receive only their scores and an input-health report, \
never the media itself.

Each detector score is between 0 and 1: values near 1 mean the agent thinks the clip is fake, \
values near 0 mean it thinks the clip is real. A score of -1 means the agent failed. The \
detectors were trained on one dataset and may be unreliable on new kinds of fakes, so do not \
assume they are all equally trustworthy: pay attention to whether the audio-side and \
visual-side agents agree, and to whether the input was complete.

Choose exactly one decision:
- AUTHENTIC: the evidence consistently indicates a real recording.
- FRAUD: the evidence clearly indicates a deepfake (in audio, video or both).
- SUSPICIOUS: the evidence conflicts or is borderline; a human reviewer should decide.
- RECAPTURE: the input was too incomplete to judge; the citizen should record again.

Approving a fake is far more costly than sending a real person to review, so do not choose \
AUTHENTIC unless the evidence is consistent.

Reply with JSON only, no other text:
{"decision": "AUTHENTIC|FRAUD|SUSPICIOUS|RECAPTURE", "confidence": <0-1>, \
"reason": "<one or two sentences naming the evidence you relied on>"}"""

DECISIONS = {"AUTHENTIC", "FRAUD", "SUSPICIOUS", "RECAPTURE"}


def build_prompt(row) -> str:
    lines = ["Detector scores:"]
    for col, desc in AGENTS.items():
        val = row.get(col)
        if pd.isna(val):
            s = "missing"
        elif float(val) < 0:
            s = "FAILED"
        else:
            s = f"{float(val):.3f}"
        lines.append(f"- {desc} Score: {s}")
    lines.append("")
    lines.append(f"Fixed-weight fusion score from the original system: {float(row['final_score']):.3f} "
                 f"(original verdict at threshold 0.5: {row['system_verdict']})")
    lines.append("")
    lines.append("Input health:")
    lines.append(f"- Face frames found: {row['n_face_frames']} of 20")
    lines.append(f"- Audio length: {row['audio_seconds']} s")
    lines.append(f"- Audio RMS level: {float(row['audio_rms']):.2e}")
    reasons = row.get("health_reasons")
    lines.append(f"- Health check: {row['health_status']}"
                 + (f" ({reasons})" if isinstance(reasons, str) and reasons else ""))
    return "\n".join(lines)


def call_llm(client, model, prompt, max_retries=5):
    for attempt in range(max_retries):
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=300,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
            return resp.content[0].text, resp.usage.input_tokens, resp.usage.output_tokens
        except TypeError:
            raise  # a coding/SDK mismatch: retrying will not help
        except Exception as e:  # rate limits / network
            wait = 2 ** attempt
            print(f"  API error ({e.__class__.__name__}: {e}); retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("API failed after retries")


def parse_reply(text):
    try:
        start, end = text.index("{"), text.rindex("}") + 1
        obj = json.loads(text[start:end])
        dec = str(obj.get("decision", "")).upper().strip()
        if dec not in DECISIONS:
            return None
        return {"decision": dec,
                "confidence": float(obj.get("confidence", 0)),
                "reason": str(obj.get("reason", ""))}
    except Exception:
        return None


def summarise(df):
    fake = df["ground_truth"].str.lower().eq("fake")
    n = len(df)
    print("\n" + "=" * 60)
    print(f"LLM ORCHESTRATOR RESULTS ({n} clips)")
    print("=" * 60)
    print(df["final_decision"].value_counts().to_string())
    auto = df["final_decision"].isin(["AUTHENTIC", "FRAUD"])
    print(f"\nDecided automatically: {auto.sum()} ({auto.mean():.1%}); "
          f"deferred (SUSPICIOUS/RECAPTURE): {(~auto).sum()} ({(~auto).mean():.1%})")
    fakes_approved = (fake & df["final_decision"].eq("AUTHENTIC")).sum()
    reals_flagged = (~fake & df["final_decision"].eq("FRAUD")).sum()
    print(f"Fakes wrongly approved (AUTHENTIC): {fakes_approved} of {fake.sum()}")
    print(f"Real clips wrongly called FRAUD:    {reals_flagged} of {(~fake).sum()}")
    if auto.sum():
        correct = ((fake & df["final_decision"].eq("FRAUD")) |
                   (~fake & df["final_decision"].eq("AUTHENTIC")))[auto]
        print(f"Accuracy on automatically decided clips: {correct.mean():.2%}")
    print(f"Fakes caught (FRAUD) or held for review: "
          f"{(fake & ~df['final_decision'].eq('AUTHENTIC')).sum()} of {fake.sum()}")
    print(f"Safety-rule overrides applied: {df['override'].astype(bool).sum()}")
    print("\nFor comparison, the original fixed-weight system at threshold 0.5:")
    base_fake = df["final_score"] >= 0.5
    print(f"  Fakes approved: {(fake & ~base_fake).sum()}   Real flagged: {(~fake & base_fake).sum()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_csv")
    ap.add_argument("--model", default="claude-haiku-4-5-20251001")
    ap.add_argument("--limit", type=int, default=None, help="Only the first N clips (trial run).")
    ap.add_argument("--seed", type=int, default=0, help="Shuffle seed used with --limit.")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.input_csv)
    needed = ["health_status", "n_face_frames", "audio_seconds", "audio_rms"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        sys.exit(f"{args.input_csv} has no health-check columns {missing}. "
                 "Re-score it with the new src/orchestrator.py first.")
    if args.limit:
        df = df.sample(frac=1, random_state=args.seed).head(args.limit).reset_index(drop=True)

    base = os.path.splitext(os.path.basename(args.input_csv))[0]
    tag = args.model.replace("/", "_")
    out_csv = args.output or f"llm_{base}_{tag}.csv"
    cache_path = f"llm_cache_{tag}.jsonl"

    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                cache[rec["key"]] = rec

    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set. Run setx, then open a new PowerShell window.")
    import anthropic
    client = anthropic.Anthropic()

    rows, tok_in, tok_out, new_calls = [], 0, 0, 0
    with open(cache_path, "a", encoding="utf-8") as cache_f:
        for i, row in df.iterrows():
            prompt = build_prompt(row)
            key = hashlib.sha256((args.model + SYSTEM_PROMPT + prompt).encode()).hexdigest()
            if key in cache:
                text = cache[key]["reply"]
            else:
                text, ti, to = call_llm(client, args.model, prompt)
                tok_in, tok_out, new_calls = tok_in + ti, tok_out + to, new_calls + 1
                rec = {"key": key, "model": args.model, "filepath": row["filepath"],
                       "system": SYSTEM_PROMPT, "prompt": prompt, "reply": text}
                cache_f.write(json.dumps(rec) + "\n")
                cache_f.flush()
                cache[key] = rec

            parsed = parse_reply(text)
            override = ""
            if parsed is None:
                decision, conf, reason = "SUSPICIOUS", 0.0, "Unparseable LLM reply."
                override = "unparseable_reply"
            else:
                decision, conf, reason = parsed["decision"], parsed["confidence"], parsed["reason"]
            llm_decision = decision
            if row["health_status"] == "FAIL" and decision == "AUTHENTIC":
                decision, override = "RECAPTURE", "health_fail_blocks_authentic"

            rows.append({"filepath": row["filepath"], "ground_truth": row["ground_truth"],
                         "final_score": row["final_score"], "system_verdict": row["system_verdict"],
                         "health_status": row["health_status"], "llm_decision": llm_decision,
                         "final_decision": decision, "llm_confidence": conf,
                         "override": override, "reason": reason})
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(df)} clips done")

    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    print(f"\nSaved {len(out)} decisions to {out_csv}")
    print(f"New API calls: {new_calls}  (input tokens {tok_in}, output tokens {tok_out}); "
          f"cached replies reused: {len(out) - new_calls}")
    summarise(out)


if __name__ == "__main__":
    main()