# guided.py -- auto-scored guided trials
import math, random, statistics as st

def wilson_lower(k, n, z=1.96):
    if n == 0: return 0.0
    p, d = k / n, 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / d

class GuidedTest:
    REST_S, HOLD_S, RELEASE_S = 2.0, 3.0, 2.0
    CLEAN_S, MAX_REST_S = 0.5, 12.0   # hands must be clear this long before a trial starts
    PRETTY = {"STOP": "OPEN PALM", "GO": "POINT UP", "LIFT": "THUMB UP",
              "LOWER": "THUMB DOWN", "NONE": "HANDS DOWN / RELAX"}

    def __init__(self, reps=10, condition="baseline", seed=None,
                 gestures=("STOP", "GO", "LIFT", "LOWER", "NONE")):
        self.queue = [g for g in gestures for _ in range(reps)]
        random.Random(seed).shuffle(self.queue)
        self.condition, self.rows, self.trial_id = condition, [], 0
        self.phase, self.done = "IDLE", False

    def _start(self, now):
        self.target = self.queue.pop(0); self.trial_id += 1
        self.phase, self.t0 = "REST", now
        self.accept_t = self.wrong = self.fp = self.release_t = None
        self.releasable = False
        self.clean_since, self.carry = None, False

    def tick(self, now, eff):
        """Call once per frame with the EFFECTIVE command. Returns (phase, target, secs_left)."""
        if self.done: return "DONE", None, 0
        if self.phase == "IDLE": self._start(now)
        dt = now - self.t0
        if self.phase == "REST":
            # CLEAN-START GATE: no command may be active for CLEAN_S before HOLD begins,
            # so a gesture lingering from the previous trial can never leak into this one.
            if eff == "NONE":
                if self.clean_since is None: self.clean_since = now
            else:
                self.clean_since = None
            clean = self.clean_since is not None and (now - self.clean_since) >= self.CLEAN_S
            if (dt >= self.REST_S and clean) or dt >= self.MAX_REST_S:
                self.carry = (eff != "NONE")          # only true if the gate timed out
                self.phase, self.t0, dt = "HOLD", now, 0.0
        elif self.phase == "HOLD":
            if self.target == "NONE":
                if eff != "NONE" and self.fp is None: self.fp = eff
            else:
                if eff == self.target and self.accept_t is None: self.accept_t = dt
                elif eff not in ("NONE", self.target) and self.wrong is None: self.wrong = eff
            if dt >= self.HOLD_S:
                self.releasable = (self.target != "NONE" and eff == self.target)
                self.phase, self.t0, dt = "RELEASE", now, 0.0
        elif self.phase == "RELEASE":
            if not self.releasable: dt = self.RELEASE_S
            elif eff == "NONE" and self.release_t is None: self.release_t = dt
            if self.release_t is not None or dt >= self.RELEASE_S:
                self._finish(now)
                return self.tick(now, eff) if not self.done else ("DONE", None, 0)
        left = {"REST": self.REST_S, "HOLD": self.HOLD_S, "RELEASE": self.RELEASE_S}[self.phase] - dt
        return self.phase, self.target, max(0.0, left)

    def _finish(self, now):
        t = self.target
        outcome = ("false_positive" if self.fp else "ok") if t == "NONE" else \
                  ("wrong" if self.wrong else "ok" if self.accept_t is not None else "missed")
        self.rows.append(dict(trial_id=self.trial_id, condition=self.condition, target=t,
                              outcome=outcome, carryover=self.carry, accept_s=self.accept_t,
                              wrong_cmd=self.wrong or self.fp, release_s=self.release_t))
        if self.queue: self._start(now)
        else: self.done = True

    def summary(self):
        def p95(v):
            v = sorted(v); return v[min(len(v) - 1, int(0.95 * len(v)))]
        out = []
        for t in ("STOP", "GO", "LIFT", "LOWER", "NONE"):
            r = [x for x in self.rows if x["target"] == t]
            if not r: continue
            k = sum(x["outcome"] == "ok" for x in r)
            line = (f"{t:6s} ok {k}/{len(r)} (95% lower bound {wilson_lower(k, len(r))*100:.0f}%)"
                    f"  missed {sum(x['outcome']=='missed' for x in r)}"
                    f"  wrong/FP {sum(x['outcome'] in ('wrong','false_positive') for x in r)}")
            acc = [x["accept_s"] for x in r if x["accept_s"] is not None]
            rel = [x["release_s"] for x in r if x["release_s"] is not None]
            if acc: line += f"  | prompt->accept median {st.median(acc):.2f}s p95 {p95(acc):.2f}s"
            if rel: line += f"  | release->stop median {st.median(rel):.2f}s p95 {p95(rel):.2f}s"
            out.append(line)
        return "\n".join(out)

if __name__ == "__main__":        # scripted fake operator, 60 fps, just to exercise the logic
    rnd = random.Random(3); g = GuidedTest(reps=10, seed=1); now = 0.0
    plan = {}
    while not g.done:
        now += 1/60
        ph, tgt, _ = g.tick(now, plan.get("eff", "NONE"))
        if ph == "HOLD" and plan.get("tid") != g.trial_id:
            plan = {"tid": g.trial_id, "eff": "NONE", "hold0": now,
                    "delay": rnd.uniform(0.15, 0.4) + (0.1 if tgt in ("LIFT","LOWER") else 0),
                    "miss": tgt != "NONE" and rnd.random() < 0.1,
                    "fp": tgt == "NONE" and rnd.random() < 0.04}
        if ph == "HOLD":
            if tgt != "NONE" and not plan["miss"] and now - plan["hold0"] > plan["delay"]: plan["eff"] = tgt
            if plan["fp"] and now - plan["hold0"] > 1.0: plan["eff"] = "LIFT"
        if ph == "RELEASE" and plan.get("rel0") != g.trial_id:
            plan["rel0"] = g.trial_id; plan["relt"] = now + 0.3
        if ph == "RELEASE" and now > plan.get("relt", 1e9): plan["eff"] = "NONE"
        if ph == "REST": plan["eff"] = "NONE"
    print(g.summary()); print("rows:", len(g.rows))