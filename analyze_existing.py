# analyze_existing.py -- trial-level analysis of a frames CSV (old or new format)
#   python analyze_existing.py path/to/..._frames.csv
import sys, numpy as np, pandas as pd

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
TH = {"STOP": 2, "GO": 5, "LIFT": 8, "LOWER": 8}      # your FRAME_THRESHOLDS
GAP_S, MIN_DUR_S = 0.30, 0.50                          # merge hand-present gaps / drop blips

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "gesture_evaluation.csv")
df["t"] = df["timestamp"] - df["timestamp"].iloc[0]
df["hand"] = df["hand_detected"].astype(str).str.lower().eq("true")
dt = df["t"].diff().median()

if "accepted_event" in df.columns:                     # new format: exact accept events
    df["accept_ev"] = df["accepted_event"].fillna("NONE") != "NONE"
    df["accept_cmd"] = df["accepted_event"]
else:                                                  # old format: reconstruct from frame_count
    need = df["raw_command"].map(TH)
    df["accept_ev"] = (df["raw_command"] != "NONE") & (df["frame_count"] == need)
    df["accept_cmd"] = df["raw_command"].where(df["accept_ev"], "NONE")

# 1) presentations = runs of hand-present frames (small gaps merged)
ht = df.loc[df["hand"], "t"].to_numpy()
segs, s, e = [], ht[0], ht[0]
for t in ht[1:]:
    if t - e <= GAP_S: e = t
    else: segs.append((s, e)); s = e = t
segs.append((s, e))
segs = [(a, b) for a, b in segs if b - a >= MIN_DUR_S]

rows, gaps_all = [], []
for a, b in segs:
    f = df[(df["t"] >= a) & (df["t"] <= b)]
    exp = f["expected_command"].mode().iloc[0]
    ev = f[f["accept_ev"]]
    ok_ev = ev[ev["accept_cmd"] == exp]
    rows.append(dict(start=a, dur=b - a, expected=exp,
        match_frac=(f["raw_command"] == exp).mean(),
        success=(len(ok_ev) > 0) if exp != "NONE" else (len(ev) == 0),
        wrong=(len(ev[ev["accept_cmd"] != exp]) > 0) if exp != "NONE" else False,
        n_accepts=len(ev),
        t_to_accept=(ok_ev["t"].min() - a) if len(ok_ev) else np.nan))
    if exp != "NONE":                                   # gaps BETWEEN matching frames
        m = (f["raw_command"] == exp).to_numpy(); hand_f = f["hand"].to_numpy()
        idx = np.flatnonzero(m)
        if len(idx) > 1:
            run, lost = 0, 0
            for k in range(idx[0], idx[-1] + 1):
                if not m[k]: run += 1; lost += (not hand_f[k])
                elif run:
                    gaps_all.append((run * dt * 1000, lost / run)); run = lost = 0

seg = pd.DataFrame(rows)
print(f"{len(df)} rows, {df['t'].iloc[-1]:.0f} s, {len(seg)} presentations found")
print("NOTE: presentations where the hand was never detected are invisible here, and\n"
      "merged presentations count once -> treat 'accepted_ok_%' as an upper bound.\n")
g = seg.groupby("expected")
print(pd.DataFrame({
    "presentations": g.size(),
    "accepted_ok_%": (g["success"].mean() * 100).round(0),
    "wrong_cmd_%": (g["wrong"].mean() * 100).round(0),
    "accepts/presentation": g["n_accepts"].mean().round(1),
    "median_time_to_accept_s": g["t_to_accept"].median().round(2),
    "median_frame_match_%": (g["match_frac"].median() * 100).round(0)}))

if gaps_all:
    ms = np.array([x[0] for x in gaps_all]); lost = np.array([x[1] for x in gaps_all])
    short = ms[ms <= 1000]
    print(f"\nDropout gaps inside held gestures: n={len(ms)}  ({len(ms)-len(short)} longer than 1 s = "
          "probably pauses/neutral time, excluded below)")
    if len(short):
        print("  gaps <= 1 s: median %.0f ms, p90 %.0f ms, p95 %.0f ms" %
              tuple(np.percentile(short, [50, 90, 95])))
        for lim in (100, 200, 300, 350):
            print(f"  bridged by a {lim} ms lease: {(short <= lim).mean()*100:.0f}% of short gaps")
        print(f"  short gaps where the hand was LOST by the detector: {lost[ms<=1000].mean()*100:.0f}% of gap frames")

miss = df[(df["expected_command"] != "NONE") & (df["raw_command"] != df["expected_command"])]
print(f"\nMissed frames in gesture periods: {(~miss['hand']).mean()*100:.0f}% had NO hand detected, "
      f"{miss['hand'].mean()*100:.0f}% had a hand but no matching command")
if "top_label" in df.columns:
    mh = miss[miss["hand"]]
    print("What the model reported on those hand-present misses (top label, count, median score):")
    print(mh.groupby("top_label")["top_score"].agg(["count", "median"]).sort_values("count", ascending=False).head(6).round(2))