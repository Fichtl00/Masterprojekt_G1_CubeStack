"""Prueft Gate E4 automatisch (Replay >= 95 % je Physik, Schliessgrad >= 0,8, >= 500 Episoden); Exit 0 = bestanden."""
import json, glob, sys, os
S = os.path.join(os.environ.get("WORK_DIR", "./work"), "res/e4gate")
rp = {}
for f in sorted(glob.glob(f"{S}/replay_*.json")):
    d = json.load(open(f)); phys = os.path.basename(f)[7]
    rp.setdefault(phys, [0, 0]); rp[phys][0] += sum(e["success"] for e in d["episodes"]); rp[phys][1] += d["n"]
cl = json.load(open(f"{S}/closure.json"))
info = json.load(open(f"{S}/synth_expert_v1_info.json"))
ok = {"replay_A": rp.get("A", [0, 1])[0] / max(rp.get("A", [0, 1])[1], 1) >= 0.95,
      "replay_B": rp.get("B", [0, 1])[0] / max(rp.get("B", [0, 1])[1], 1) >= 0.95,
      "closure": cl["closure_hold_median_min"] is not None and cl["closure_hold_median_min"] >= 0.8,
      "episodes": info["total_episodes"] >= 500}
print(json.dumps({"replay": rp, "closure_frac_ge_0.8": cl["frac_ge_0.8"], "closure_min": cl["closure_hold_median_min"],
                  "episodes": info["total_episodes"], "checks": ok}))
sys.exit(0 if all(ok.values()) else 1)
