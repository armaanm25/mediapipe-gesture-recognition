# analyze_guided.py -- explain a guided session using its frames CSV + trials CSV
#   python analyze_guided.py  X_frames.csv  X_trials.csv
import sys, math, numpy as np, pandas as pd
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)
LABEL = {"STOP": "Open_Palm", "GO": "Pointing_Up", "LIFT": "Thumb_Up", "LOWER": "Thumb_Down"}
START_THR = {"STOP": 0.50, "GO": 0.65, "LIFT": 0.65, "LOWER": 0.65}   # match gesture_node.py
NEED = {"STOP": 2, "GO": 5, "LIFT": 8, "LOWER": 8}                   # FRAME_THRESHOLDS

def wilson_lower(k, n, z=1.96):
    if n == 0: return float("nan")
    p, d = k / n, 1 + z * z / n
    return ((p + z * z / (2 * n)) - z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d

def longest_run(mask):
    best = cur = 0
    for m in mask:
        cur = cur + 1 if m else 0; best = max(best, cur)
    return best

fr = pd.read_csv(sys.argv[1]); tr = pd.read_csv(sys.argv[2])
fr["hand"] = fr["hand_detected"].astype(str).str.lower().eq("true")
prev = dict(zip(tr["trial_id"], tr["target"].shift(1)))
rows = []
for _, t in tr.iterrows():
    f = fr[fr["trial_id"] == t["trial_id"]]
    hold, rel = f[f["phase"] == "HOLD"], f[f["phase"] == "RELEASE"]
    if hold.empty: continue
    t0, tgt = hold["timestamp"].iloc[0], t["target"]
    eff0 = hold["effective_command"].iloc[0]
    hh = hold.loc[hold["hand"], "top_label"].dropna()
    r_top = hh.mode().iloc[0] if len(hh) else "(no hand)"
    r = dict(trial=int(t["trial_id"]), target=tgt, outcome=t["outcome"], eff0=eff0,
             carry=(eff0 != "NONE"), prev_target=prev.get(t["trial_id"]), wrong_cmd=t.get("wrong_cmd"),
             hand_frac=hold["hand"].mean(),
             top_mode=r_top)
    if tgt != "NONE":
        m = hold[hold["raw_command"] == tgt]
        r["first_raw_s"] = (m["timestamp"].iloc[0] - t0) if len(m) else np.nan
        sc = hold.loc[hold["top_label"] == LABEL[tgt], "top_score"]
        r["max_target_score"] = sc.max() if len(sc) else 0.0
        r["longest_run"] = longest_run((hold["raw_command"] == tgt).tolist())
        r["accept_s"] = t.get("accept_s")
        if pd.notna(t.get("release_s")) and len(rel):
            r0 = rel["timestamp"].iloc[0]
            mm = rel[rel["raw_command"] == tgt]
            last = mm["timestamp"].iloc[-1] if len(mm) else r0
            after = rel[(rel["timestamp"] >= last) & (rel["effective_command"] == "NONE")]
            r["lowering_s"] = last - r0
            r["system_hold_s"] = (after["timestamp"].iloc[0] - last) if len(after) else np.nan
    if t["outcome"] in ("wrong", "false_positive"):
        r["origin"] = "carryover" if eff0 == t["wrong_cmd"] else "new in HOLD"
        r["direction"] = "safe (spurious STOP)" if t["wrong_cmd"] == "STOP" else "UNSAFE (motion/lift cmd)"
    rows.append(r)
d = pd.DataFrame(rows)

print(f"{len(d)} trials | outcomes: {d['outcome'].value_counts().to_dict()}")
c = d[d["carry"]]
pre = c[(c["outcome"] == "ok") & (c["eff0"] == c["target"])]
print(f"trials that STARTED with a command already active: {len(c)}  "
      f"(= {int(c['outcome'].isin(['wrong','false_positive']).sum())} wrong/FP carryovers + "
      f"{len(pre)} where the correct target was already active, i.e. pre-posed)")

bad = d[d["outcome"].isin(["wrong", "false_positive"])]
if len(bad):
    print("\nWRONG / FALSE-POSITIVE EVENTS")
    print(bad[["trial", "target", "wrong_cmd", "prev_target", "origin", "direction"]].to_string(index=False))

clean = d[~d["carry"]]
print("\nCLEAN trials only (no command active at HOLD start) -- provisional, post-hoc subset:")
rowsum = []
for tg, g in clean.groupby("target"):
    k = int((g["outcome"] == "ok").sum()); n = len(g)
    rowsum.append(dict(target=tg, n=n, ok=k, missed=int((g["outcome"] == "missed").sum()),
                       wrong_FP=int(g["outcome"].isin(["wrong", "false_positive"]).sum()),
                       ok_pct=round(100 * k / n), lower95_pct=round(100 * wilson_lower(k, n))))
K, N = sum(x["ok"] for x in rowsum), sum(x["n"] for x in rowsum)
print(pd.DataFrame(rowsum).to_string(index=False))
print(f"ALL: {K}/{N} = {100*K/N:.0f}% (95% lower bound {100*wilson_lower(K, N):.0f}%)")

gt = clean[clean["target"] != "NONE"]
print("\nReaction + detector (HOLD start -> first matching raw frame), clean trials, median s:")
print(gt.groupby("target")["first_raw_s"].median().round(2).to_string())
gt = gt.assign(extra=gt["accept_s"].astype(float) - gt["first_raw_s"])
ex = gt.groupby("target")["extra"].median().round(2)
print("\nAcceptance delay after first matching frame (median s) vs pure debounce (N-1)/30:")
print(pd.DataFrame({"measured": ex, "debounce_only": {k: round((NEED[k]-1)/30, 2) for k in ex.index}}).to_string())

allg = d[(d["target"] != "NONE") & d["lowering_s"].notna()] if "lowering_s" in d else d.iloc[0:0]
if len(allg):
    print("\nRelease split (median s): operator/hand-lowering = %.2f | system hold = %.2f" %
          (allg["lowering_s"].median(), allg["system_hold_s"].median()))
    print("system hold by command:", allg.groupby("target")["system_hold_s"].median().round(2).to_dict())

ms = d[d["outcome"] == "missed"].copy()
if len(ms):
    ms["start_thr"] = ms["target"].map(START_THR); ms["need_frames"] = ms["target"].map(NEED)
    print("\nMISSED trials: did the model ever see the gesture, and how close was acceptance?")
    print(ms[["trial", "target", "max_target_score", "start_thr", "longest_run", "need_frames",
              "hand_frac", "top_mode"]].round(2).to_string(index=False))