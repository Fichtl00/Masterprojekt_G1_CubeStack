"""Belege Abschnitt B, Punkte 4 und 7: Tabellen (CSV) Teleop-Demos und Physik A/B + Replay-Validierung.
Nur Auswertung bestehender Dateien."""
import glob, json, os
import sys as _sys, os as _os2; _sys.path.insert(0, _os2.path.dirname(_os2.path.abspath(__file__)))
from belege_style import REPO, BELEGE, HOME, GROOT_OUTPUTS, UNIFOLM_OUTPUTS, DATA_ROOT, WORK_LOGS, ext  # noqa: E402
import h5py, pandas as pd

OUT = REPO + "/Dokumentation/Praesentation/Belege/B_Simulation"
SRC = DATA_ROOT + "/cubestack_synth_handcmd_src"
E4 = REPO + "/eval_results/experiments/E4_gate"
HZ = 50  # Teleop-Env 1_cube_stack: sim.dt 1/200, decimation 4 (fixed_base_upper_body_ik_g1_env_cfg_1_cube_stack.py Z. 544-546)

# ---- Punkt 4: die 16 Teleop-Demos
rows = []
for f in ("batch01_successful_28dim_v2_actions_states.hdf5", "batch02_28dim_v2_actions_states.hdf5"):
    h = h5py.File(f"{SRC}/{f}", "r")
    for k in sorted(h["data"], key=lambda s: int(s.split("_")[1])):
        g = h["data"][k]
        n = g["actions"].shape[0]
        rows.append(dict(batch=f.split("_")[0], demo=k, success_flag=bool(g.attrs.get("success", False)), schritte=n,
                         sim_dauer_s=round(n / HZ, 2), quelle_hdf5=ext(f"{SRC}/{f}"), original=h.attrs.get("source", "")))
t = pd.DataFrame(rows)
t.to_csv(f"{OUT}/B4_teleop_demos.csv", index=False)
print(t[["batch", "demo", "schritte", "sim_dauer_s"]].to_string())
print("n", len(t), "Summe Schritte", t.schritte.sum(), "Mittel s", round(t.sim_dauer_s.mean(), 2), "min", t.sim_dauer_s.min(), "max", t.sim_dauer_s.max())

# ---- Punkt 7: Physik A/B
phys = pd.DataFrame([
    dict(parameter="Würfel Haftreibung (static)", physik_A=3.0, physik_B=1.0,
         beleg_A="fixed_base_upper_body_ik_g1_env_cfg_CubeStack_JointSpace_v2.py Z. 168 (CUBE_STATIC_FRICTION)",
         beleg_B="--diag_cube_friction 1.0 (setzt static und dynamic; eval_cubestack_groot.py Z. 56, cubestack_scripted_expert.py Z. 64, replay_expert_hdf5.py Z. 33)"),
    dict(parameter="Würfel Gleitreibung (dynamic)", physik_A=2.5, physik_B=1.0,
         beleg_A="Env-Cfg v2 Z. 169 (CUBE_DYNAMIC_FRICTION)", beleg_B="--diag_cube_friction 1.0"),
    dict(parameter="Finger Haftreibung (static)", physik_A=1.5, physik_B=1.0,
         beleg_A="Env-Cfg v2 Z. 679-687 (EventTerm increase_gripper_friction, static_friction_range)",
         beleg_B="--diag_finger_friction 1.0 (eval_cubestack_groot.py Z. 58, cubestack_scripted_expert.py Z. 65, replay_expert_hdf5.py Z. 34)"),
    dict(parameter="Finger Gleitreibung (dynamic)", physik_A=1.2, physik_B=1.0,
         beleg_A="Env-Cfg v2 Z. 687 (dynamic_friction_range)", beleg_B="--diag_finger_friction 1.0"),
    dict(parameter="Reibungs-Kombination", physik_A="max", physik_B="max",
         beleg_A="Env-Cfg v2 Z. 434/455/476 (friction_combine_mode='max'); wirksam Finger-Würfel A 3,0/2,5, B 1,0/1,0 laut eval_results/experiments/E1d_contact/README.md Z. 15",
         beleg_B="wie A"),
    dict(parameter="Würfelmasse [kg]", physik_A=0.05, physik_B=0.1,
         beleg_A="Env-Cfg v2 Z. 167 (CUBE_MASS)", beleg_B="--diag_cube_mass 0.1 (eval_cubestack_groot.py Z. 59, cubestack_scripted_expert.py Z. 66, replay_expert_hdf5.py Z. 35)"),
    dict(parameter="Würfelkante [m]", physik_A=0.04, physik_B=0.04, beleg_A="Env-Cfg v2 Z. 163 (CUBE_SIZE)", beleg_B="unverändert"),
])
phys.to_csv(f"{OUT}/B7_physik_A_B.csv", index=False)

# ---- Punkt 7: Replay-Validierung je Batch
rr = []
for kind, pat in (("Labels (actions)", "replay_labels/replay_*.json"), ("ausgeführte Aktionen (actions_executed)", "replay_executed/replay_exec_*.json")):
    for f in sorted(glob.glob(f"{E4}/{pat}")):
        d = json.load(open(f))
        n_ok = sum(1 for e in d["episodes"] if e.get("success"))
        batch = os.path.basename(f).split("_")[-1].replace(".json", "")
        rr.append(dict(replay=kind, batch=batch, physik=batch[0], erfolg=n_ok, n=d["n"], quote=d["success_rate"],
                       diag=json.dumps(d["physics"]), datei=os.path.relpath(f, REPO)))
rr = pd.DataFrame(rr)
rr.to_csv(f"{OUT}/B7_replay_validierung.csv", index=False)
print(rr.groupby(["replay", "physik"])[["erfolg", "n"]].sum())
