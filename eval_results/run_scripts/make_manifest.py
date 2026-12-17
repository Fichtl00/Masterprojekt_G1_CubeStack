"""Erzeugt eval_results/RUNS_MANIFEST.csv und RUNS_MANIFEST.md.

Ordnet jeden Trainingslauf und jeden Ergebnisordner unter eval_results/ seinem Klarnamen, Skript, Config,
Datensatz und Checkpoint zu. Erfolgszahlen werden aus den Ergebnisdateien im Repo gelesen
(results.json, summary.json, grasp.json, expert.json, open_loop.json, gate.json).
Die Checkpoint-Zuordnung je Eval stammt aus den Server-Logs (run_gr00t_server.py, "Model path") und ist
unten in CKPT_BY_EVAL fest hinterlegt, weil die Logs nicht im Repo liegen.

Aufruf (aus dem Repo-Root):  python eval_results/run_scripts/make_manifest.py
Lokale Pfade erscheinen nur als Platzhalter <GROOT_OUTPUTS> und <DATA_ROOT>.
"""
import csv, json, os, re, datetime as dt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ER = os.path.join(ROOT, "eval_results")
EXPMD = os.path.join(ROOT, "Dokumentation", "Training", "experiments.md")
EVALFIX = dt.date(2026, 12, 15)

TS = "Training/run_scripts"
CFG_ABS = "Training/GR00T_Configs/cubestack_config_abs.py"
CFG_REL = "Training/GR00T_Configs/cubestack_config_rel.py"
CFG_H40 = "Training/GR00T_Configs/cubestack_config_abs_h40.py"
EVAL_GROOT = "Simulation/IsaacLab/scripts/tools/eval_cubestack_groot.py (via eval_results/run_scripts/eval_v6.sh bzw. eval_v5.sh)"
EVAL_UNIFOLM = "Simulation/IsaacLab/scripts/tools/eval_cubestack_unifolm_vla.py"
OPENLOOP = "Simulation/IsaacLab/scripts/tools/groot_open_loop_split.py"
EXPERT = "Simulation/IsaacLab/scripts/tools/cubestack_scripted_expert.py (via Training/run_scripts/full_exp.sh)"
GRASP = "Simulation/IsaacLab/scripts/tools/cubestack_scripted_grasp.py"
REPLAY = "Simulation/IsaacLab/scripts/tools/replay_demos_in_eval_env.py"
HFX1 = "Fichtl00/GR00T-N1.7-CubeStack-X1"
DS_X1_HF = "Fichtl00/Cube_Stacking_synth_expert_v1 + unitreerobotics/G1_Dex3_BlockStacking_Dataset (Ep. 0-49)"


# --- Klarnamen ------------------------------------------------------------------------------------
def model_name(run, k=None):
    """Klarname je Lauf und Checkpoint (k = Schritt im Lauf). Gesamtschritte in Tausend."""
    k = int(k) if k else None
    if run == "X1":
        return f"Expert-Mix {(k or 30000) // 1000}k"
    if run == "X1c":
        return f"Expert-Mix {(30000 + k) // 1000}k" if k else "Expert-Mix 40k–90k"
    if run == "X1c2":
        if k == 60000 or not k:
            return "Expert-Mix 150k (Abgabemodell)" if k else "Expert-Mix 100k–150k"
        return f"Expert-Mix {(90000 + k) // 1000}k"
    if run == "X1h40":
        return f"Expert-Mix Chunk-40 {k // 1000}k" if k else "Expert-Mix Chunk-40 10k–30k"
    if run == "X1h40c":
        return f"Expert-Mix Chunk-40 {(30000 + k) // 1000}k" if k else "Expert-Mix Chunk-40 40k–90k"
    return {"Run0": "Co-Training Hand-Kommandos", "Run0b": "Co-Training Hand-Hold", "Run0c": "Co-Training Hand-Hold Synth×3",
            "S1": "Synth-only Hand-Kommandos", "Megamix": "Multitask-Megamix 324k", "synth-abs": "Synth absolut",
            "synth-rel": "Synth relativ", "cotrain-abs": "Co-Training absolut", "cotrain-rel": "Co-Training relativ",
            "UnifoLM-action-head": "UnifoLM Action-Head", "UnifoLM-real": "UnifoLM Real", "UnifoLM-mix": "UnifoLM Mix"}.get(run, run)


# --- Trainingsläufe -------------------------------------------------------------------------------
TRAIN = {
    "X1": dict(train_script=f"{TS}/chain_x1_train.sh", config=CFG_ABS, dataset="lerobot_cubestack_x1", dataset_hf=DS_X1_HF,
               base_checkpoint="nvidia/GR00T-N1.7-3B", steps="30000", date="2026-12-15",
               checkpoint_local="<GROOT_OUTPUTS>/cubestack_x1/cubestack_x1/checkpoint-{27500,30000}",
               checkpoint_hf=f"{HFX1} checkpoints/X1/checkpoint-{{27500,30000}}", experiments_md_row="X1_short_wide_A"),
    "X1c": dict(train_script=f"{TS}/chain_x1c_h40.sh", config=CFG_ABS, dataset="lerobot_cubestack_x1", dataset_hf=DS_X1_HF,
                base_checkpoint="Expert-Mix 30k (X1 checkpoint-30000), neuer Warmup", steps="60000 (gesamt 90000)", date="2026-12-15",
                checkpoint_local="<GROOT_OUTPUTS>/cubestack_x1c/cubestack_x1c/checkpoint-{10000..60000}",
                checkpoint_hf=f"{HFX1} checkpoints/X1c/checkpoint-{{10000..60000}}", experiments_md_row="X1c"),
    "X1c2": dict(train_script=f"{TS}/chain_x1c2.sh", config=CFG_ABS, dataset="lerobot_cubestack_x1", dataset_hf=DS_X1_HF,
                 base_checkpoint="Expert-Mix 90k (X1c checkpoint-60000), neuer Warmup", steps="60000 (gesamt 150000)", date="2026-12-16",
                 checkpoint_local="<GROOT_OUTPUTS>/cubestack_x1c2/cubestack_x1c2/checkpoint-{10000..60000}",
                 checkpoint_hf=f"{HFX1} checkpoints/X1c2/checkpoint-{{10000..60000}}; Repo-Root = checkpoint-60000 (Abgabemodell)",
                 experiments_md_row="X1c2", notes="Abgabemodell: Expert-Mix 150k (checkpoint-60000), 5/10"),
    "X1h40": dict(train_script=f"{TS}/chain_x1c_h40.sh", config=CFG_H40, dataset="lerobot_cubestack_x1", dataset_hf=DS_X1_HF,
                  base_checkpoint="nvidia/GR00T-N1.7-3B", steps="30000", date="2026-12-16",
                  checkpoint_local="<GROOT_OUTPUTS>/cubestack_x1h40/cubestack_x1h40/checkpoint-{10000,20000,30000}",
                  checkpoint_hf=f"{HFX1} checkpoints/X1h40/checkpoint-{{10000,20000,30000}}", experiments_md_row="X1h40",
                  notes="Action-Chunk 40"),
    "X1h40c": dict(train_script=f"{TS}/chain_x1h40c.sh", config=CFG_H40, dataset="lerobot_cubestack_x1", dataset_hf=DS_X1_HF,
                   base_checkpoint="Expert-Mix Chunk-40 30k (X1h40 checkpoint-30000), neuer Warmup", steps="60000 (gesamt 90000)",
                   date="2026-12-16", checkpoint_local="<GROOT_OUTPUTS>/cubestack_x1h40c/cubestack_x1h40c/checkpoint-{10000..60000}",
                   checkpoint_hf=f"{HFX1} checkpoints/X1h40c/checkpoint-{{10000..60000}}", experiments_md_row="X1h40c",
                   notes="Action-Chunk 40, weitertrainiert; bestes Ergebnis 2/10 (Chunk-40 90k)"),
    "Run0": dict(train_script=f"{TS}/train_handcmd.sh", config=CFG_ABS, dataset="lerobot_cubestack_groot_cotrain_handcmd_30hz",
                 base_checkpoint="nvidia/GR00T-N1.7-3B", steps="6000", date="2026-12-13",
                 checkpoint_local="<GROOT_OUTPUTS>/cubestack_cotrain_handcmd_30hz/cubestack_cotrain_handcmd_30hz/checkpoint-6000",
                 experiments_md_row="T0", notes="ID T0 / Run 0"),
    "Run0b": dict(train_script=f"{TS}/train_run0b.sh", config=CFG_ABS, dataset="lerobot_cubestack_groot_cotrain_handcmd_30hz_v2hold",
                  base_checkpoint="nvidia/GR00T-N1.7-3B", steps="6000", date="2026-12-14",
                  checkpoint_local="<GROOT_OUTPUTS>/cubestack_cotrain_v2hold_run0b/cubestack_cotrain_v2hold_run0b/checkpoint-6000",
                  experiments_md_row="T1", notes="ID T1 / Run 0b"),
    "Run0c": dict(train_script=f"{TS}/chain_run0c.sh (ruft train_run0b.sh)", config=CFG_ABS,
                  dataset="lerobot_cubestack_groot_cotrain_handcmd_30hz_v2hold_synthx3", base_checkpoint="nvidia/GR00T-N1.7-3B",
                  steps="6000", date="2026-12-14",
                  checkpoint_local="<GROOT_OUTPUTS>/cubestack_cotrain_v2hold_synthx3_run0c/cubestack_cotrain_v2hold_synthx3_run0c/checkpoint-6000",
                  experiments_md_row="T2", notes="ID T2 / Run 0c"),
    "S1": dict(train_script=f"{TS}/train_handcmd.sh", config=CFG_ABS, dataset="lerobot_cubestack_groot_abs_handcmd_30hz",
               base_checkpoint="nvidia/GR00T-N1.7-3B", steps="3000", date="2026-12-13",
               checkpoint_local="<GROOT_OUTPUTS>/cubestack_abs_handcmd_30hz/cubestack_abs_handcmd_30hz/checkpoint-3000",
               experiments_md_row="S1", notes="Closed Loop 0/5 und Open Loop O1: nur Log, kein Ergebnisordner"),
    "Megamix": dict(train_script="nicht archiviert (Aufruf in <GROOT_OUTPUTS>/finetune_megamix_full.log)", config=CFG_ABS,
                    dataset="lerobot_groot_megamix", dataset_hf="13 x unitreerobotics/G1_Dex3_* + 16 eigene Synth-Episoden",
                    base_checkpoint="nvidia/GR00T-N1.7-3B", steps="324000", date="2026-11",
                    checkpoint_hf="Fichtl00/GR00T-N1.7-CubeStack-megamix"),
    "synth-abs": dict(train_script="nicht archiviert (examples/finetune.sh, Log finetune_cubestack_abs.log)", config=CFG_ABS,
                      dataset="Cube_Stacking_synth_groot_abs", dataset_hf="Fichtl00/Cube_Stacking_synth_groot_abs",
                      base_checkpoint="nvidia/GR00T-N1.7-3B", checkpoint_hf="Fichtl00/GR00T-N1.7-CubeStack-synth-abs",
                      notes="lokaler Output gelöscht, Modell nur auf HF"),
    "synth-rel": dict(train_script="nicht archiviert (Log finetune_cubestack_rel.log)", config=CFG_REL,
                      dataset="Cube_Stacking_synth_groot_rel", dataset_hf="Fichtl00/Cube_Stacking_synth_groot_rel",
                      base_checkpoint="nvidia/GR00T-N1.7-3B", checkpoint_hf="Fichtl00/GR00T-N1.7-CubeStack-synth-rel",
                      notes="lokaler Output gelöscht, Modell nur auf HF"),
    "cotrain-abs": dict(train_script="nicht archiviert (Log finetune_cubestack_cotrain_abs.log)", config=CFG_ABS,
                        dataset="Synth abs + BlockStacking real (Cotrain)", base_checkpoint="nvidia/GR00T-N1.7-3B",
                        checkpoint_hf="Fichtl00/GR00T-N1.7-CubeStack-cotrain-abs", notes="lokaler Output gelöscht, Modell nur auf HF"),
    "cotrain-rel": dict(train_script="nicht archiviert (Log finetune_cubestack_cotrain_rel.log)", config=CFG_REL,
                        dataset="Synth rel + BlockStacking real (Cotrain)", base_checkpoint="nvidia/GR00T-N1.7-3B",
                        checkpoint_hf="Fichtl00/GR00T-N1.7-CubeStack-cotrain-rel", notes="lokaler Output gelöscht, Modell nur auf HF"),
    "UnifoLM-action-head": dict(train_script="Training/UnifoLM-VLA/scripts/run_scripts/run_unifolm_vla_train_g1_dex3.sh",
                                config="im Skript", dataset="g1_dex3_blockstacking_rlds",
                                dataset_hf="Fichtl00/g1_dex3_blockstacking_rlds_prebuilt", base_checkpoint="UnifoLM-VLM-Base"),
    "UnifoLM-real": dict(train_script="Training/Kisski_Submit/kisski_submit.sh", config="Entrypoint im Skript",
                         dataset="BlockStacking real", base_checkpoint="UnifoLM-VLM-Base", checkpoint_hf="Fichtl00/Unifolm-VLA_real"),
    "UnifoLM-mix": dict(train_script="Training/Kisski_Submit/kisski_submit_cotrain.sh", config="Entrypoint im Skript",
                        dataset="75:25-Mix real/synth", base_checkpoint="UnifoLM-VLM-Base", checkpoint_hf="Fichtl00/Unifolm-VLA_mix"),
}

# --- Checkpoint je Eval (aus run_gr00t_server-Logs) -------------------------------------------------
def x1fam(run, k):
    return f"<GROOT_OUTPUTS>/cubestack_{run.lower()}/cubestack_{run.lower()}/checkpoint-{k}"

CKPT_BY_EVAL = {}  # name -> (run, step im Lauf, checkpoint_local, checkpoint_hf)
for run, ks in (("X1c", range(10000, 60001, 10000)), ("X1c2", range(10000, 60001, 10000)),
                ("X1h40", (10000, 20000, 30000)), ("X1h40c", range(10000, 60001, 10000))):
    for k in ks:
        CKPT_BY_EVAL[f"{run}_{k}_wide_B"] = (run, k, x1fam(run, k), f"{HFX1} checkpoints/{run}/checkpoint-{k}")
for n in ("X1_short_wide_A", "X1_short2_wide_A", "X1_s20_wide_B"):
    CKPT_BY_EVAL[n] = ("X1", 30000, x1fam("X1", 30000), f"{HFX1} checkpoints/X1/checkpoint-30000")
CKPT_BY_EVAL["X1c2_60000_wide_B"] = ("X1c2", 60000, x1fam("X1c2", 60000), f"{HFX1} (Root) bzw. checkpoints/X1c2/checkpoint-60000")
R0 = TRAIN["Run0"]["checkpoint_local"]; R0B = TRAIN["Run0b"]["checkpoint_local"]; R0C = TRAIN["Run0c"]["checkpoint_local"]
for n in ("E1_run0", "E2_run0", "E2r_run0_h4", "E2r_timing", "E3_run0", "E3z_run0", "O2_run0_openloop", "O3_oracle_run0",
          "TE_h2_m001", "TE_h2_m01", "J1_arm_jitter", "L1_start_layout"):
    CKPT_BY_EVAL[n] = ("Run0", None, R0, "")
for n in ("E2_run0b", "O3v2_run0b", "O4_run0b_openloop"):
    CKPT_BY_EVAL[n] = ("Run0b", None, R0B, "")
for n in ("E2_run0c", "O3v2_run0c", "O5_run0c_openloop"):
    CKPT_BY_EVAL[n] = ("Run0c", None, R0C, "")

# --- Klassifikation der Ordner -------------------------------------------------------------------
def classify(name):
    """-> (workstream, kind, script, notes)"""
    if name in CKPT_BY_EVAL:
        if "openloop" in name.lower():
            return "Evaluation", "open_loop", OPENLOOP, ""
        if name.startswith("J1"):
            return "Evaluation", "diag", "Simulation/IsaacLab/scripts/tools/cubestack_arm_jitter.py", ""
        if name.startswith("L1"):
            return "Evaluation", "diag", "manuell", ""
        return "Evaluation", "closed_loop", EVAL_GROOT, ""
    if name == "OL_all":
        return "Evaluation", "open_loop", f"{OPENLOOP} (via eval_results/run_scripts/openloop_all.sh)", \
            "15 Checkpoints x 3 Sets (expert, real_seen, real_unseen); Checkpoint je Unterordner in open_loop.json"
    if name.startswith(("E1", "X2")):
        return "Simulation", "data", GRASP, "Skript-Experte: Griff-Gate"
    if re.match(r"^E[23]", name):
        return "Simulation", "data", EXPERT, "Skript-Experte: Gate"
    if name.startswith("E4"):
        return "Simulation", "data", "Simulation/IsaacLab/scripts/tools/replay_expert_hdf5.py, e4_gate_closure.py (via Training/run_scripts/chain_e4_resume.sh, replay.sh)", \
            "Gate E4 / Aufnahme synth_expert_v1"
    if re.match(r"^(R\d|V2hold)", name):
        return "Simulation", "replay", REPLAY, ""
    if name.startswith(("L2", "D3")):
        return "Simulation", "diag", "manuell / Ad-hoc-Analyse", ""
    return "Evaluation", "diag", "", ""

def physics_of(d):
    p = d.get("physics") if isinstance(d, dict) else None
    if isinstance(p, dict):
        m, f = p.get("diag_cube_mass"), p.get("diag_cube_friction")
        if m is None and f is None:
            return "A"
        return "B" if m is not None and f is not None and abs(m - 0.1) < 1e-6 and abs(f - 1.0) < 1e-6 else "sonstige"
    return ""

def read_result(path):
    """-> dict(n_episodes, success, physics, cube_dr, executor, eval_args, date)"""
    out = dict(n_episodes="", success="", physics="", cube_dr="", executor="", eval_args="", date="")
    for fn in ("results.json", "summary.json", "grasp.json", "expert.json", "gate.json", "open_loop.json"):
        f = os.path.join(path, fn)
        if not os.path.exists(f):
            continue
        out["date"] = dt.date.fromtimestamp(os.path.getmtime(f)).isoformat()
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if fn == "results.json":
            out.update(n_episodes=d.get("num_episodes", ""), success=f"{d.get('num_success', '')}/{d.get('num_episodes', '')}",
                       physics=physics_of(d), cube_dr=d.get("cube_dr", ""))
            ex = d.get("executor") or {}
            if ex:
                out["executor"] = f"h{ex.get('exec_horizon')} TE{ex.get('temporal_ensemble_m')} hand={ex.get('hand_mode')}/{ex.get('hand_resample')}"
            out["eval_args"] = f"action_horizon={d.get('action_horizon', '')} policy_fps={ex.get('policy_fps', '')} actuators={d.get('actuators', '')}"
        elif fn == "summary.json":
            out.update(n_episodes=d.get("n", ""), success=f"{d.get('success', '')}/{d.get('n', '')}")
        elif fn == "grasp.json":
            n = d.get("num_trials", ""); lr = d.get("lift_rate")
            out.update(n_episodes=n, success=f"lift {round(lr * n) if lr is not None and n else ''}/{n}")
        elif fn == "expert.json":
            n = d.get("num_episodes", ""); sr = d.get("success_rate")
            out.update(n_episodes=n, success=f"{round(sr * n) if sr is not None and n else ''}/{n}")
        elif fn == "gate.json":
            out["success"] = "Gate: " + ", ".join(f"{k}={'ok' if v else 'nein'}" for k, v in d.get("checks", {}).items())
        elif fn == "open_loop.json":
            a = d.get("aggregate", {})
            mse = a.get("mse") or a.get("mse_mean") or a.get("MSE")
            out["success"] = f"Open Loop MSE {mse:.4f}" if isinstance(mse, (int, float)) else "Open Loop"
        break
    return out

exp_lines = open(EXPMD, encoding="utf-8").read().split("\n")
# Ordnername -> ID in experiments.md, wo beide voneinander abweichen (E1/E2/E3 sind doppelt vergeben:
# 13.12. = Evals von Run 0, 14.12. = Gates des Skript-Experten; hier ist die erste Fundstelle die von Run 0).
ALIAS = {"E1_run0": "E1", "E2_run0": "E2", "E2r_run0_h4": "E2r", "E3_run0": "E3", "E3z_run0": "E3z", "O3_oracle_run0": "O3",
         "R3b_calib": "R3b", "R3c_contacts": "R3c", "E1d_contact_A": "E1d_contact", "E1d_contact_B": "E1d_contact",
         "E1i_pad_r2_B": "E1i_pad_r1_B", "E1i_pad_r3_B": "E1i_pad_r1_B", "E1b_tf_rot_B": "E1a/E1b/E1c (ungültig)",
         "E1b_ti_rot_B": "E1a/E1b/E1c (ungültig)", "E1b_tm_rot_B": "E1a/E1b/E1c (ungültig)",
         "R6_squeeze0.1_hold_A": "R6_squeeze0.1/0.2/0.3_hold_A", "R6_squeeze0.2_hold_A": "R6_squeeze0.1/0.2/0.3_hold_A",
         "R6_squeeze0.3_hold_A": "R6_squeeze0.1/0.2/0.3_hold_A", "E1v_gate_A_video": "E1_gate_A", "E1v_gate_B_video": "E1_gate_A",
         "groot_cubestack/eval_videos_megamix": "M-A", "groot_cubestack/validation_v3_stability_sweep": "M-A",
         "groot_cubestack/validation_v4_grid_search": "M-A"}

def md_row(name):
    """Zeile in experiments.md, deren ID-Spalte den Namen (oder seine Kurzform) enthält."""
    if name in ALIAS:
        for i, l in enumerate(exp_lines, 1):
            if l.startswith("| ") and l.split("|")[1].strip().startswith(ALIAS[name]):
                return f"experiments.md:{i}"
    keys = [name, re.sub(r"_(wide|default)_[AB]$", "", name), re.sub(r"_\d+_wide_B$", "", name)]
    for key in keys:
        for i, l in enumerate(exp_lines, 1):
            if l.startswith("| ") and re.search(r"(^|[ /`])" + re.escape(key) + r"([ /`_{]|$)", l.split("|")[1].strip()):
                return f"experiments.md:{i}"
    for i, l in enumerate(exp_lines, 1):
        if l.startswith("| ") and name in l:
            return f"experiments.md:{i}"
    return ""

COLS = ["model_name", "run_id", "result_dir", "workstream", "owner", "kind", "date", "train_script", "config", "dataset", "dataset_hf",
        "base_checkpoint", "steps", "checkpoint_local", "checkpoint_hf", "eval_script", "eval_args", "physics", "cube_dr",
        "executor", "n_episodes", "success", "valid", "experiments_md_row", "notes"]
OWNER = {"Simulation": "Andreas", "Training": "Fabian", "Evaluation": "Saeed"}
rows = []

for run, t in TRAIN.items():
    r = {c: "" for c in COLS}
    r.update(model_name=model_name(run), run_id=run, workstream="Training", owner=OWNER["Training"], kind="train", valid="n/a")
    r.update({k: v for k, v in t.items() if k in COLS})
    if t.get("experiments_md_row"):
        r["experiments_md_row"] = md_row(t["experiments_md_row"])
    rows.append(r)

def add_eval(name, rel):
    path = os.path.join(ROOT, rel)
    ws, kind, script, notes = classify(name)
    res = read_result(path)
    r = {c: "" for c in COLS}
    r.update(run_id=name, result_dir=rel, workstream=ws, owner=OWNER[ws], kind=kind, eval_script=script, notes=notes)
    r.update({k: v for k, v in res.items() if k in COLS})
    if name in CKPT_BY_EVAL:
        run, k, ck, hf = CKPT_BY_EVAL[name]
        t = TRAIN[run]
        r.update(model_name=model_name(run, k), checkpoint_local=ck, checkpoint_hf=hf, config=t["config"], dataset=t["dataset"],
                 dataset_hf=t.get("dataset_hf", ""), train_script=t["train_script"], base_checkpoint=f"Lauf {run}")
    elif name == "OL_all":
        r["model_name"] = "15 Checkpoints (Expert-Mix, Co-Training, Megamix)"
    if kind == "closed_loop":
        d = dt.date.fromisoformat(res["date"]) if res["date"] else None
        if name.startswith("X1_s20"):
            d = EVALFIX
        r["valid"] = "post EVALFIX" if (d and d >= EVALFIX and name != "X1_short_wide_A") else "pre EVALFIX (ab Ep. 2 verfälscht)"
    else:
        r["valid"] = "n/a"
    if name.startswith("X1h40c") and not os.path.exists(os.path.join(path, "results.json")):
        r["notes"] = "läuft"; r["valid"] = "ausstehend"
    if name in ("E1f_tf_A", "E1f_tf_B", "V2hold_labels", "V2hold_replay_A", "E4r_smoke_A_video"):
        r["notes"] = (r["notes"] + "; " if r["notes"] else "") + "nicht eindeutig zugeordnet, archiviert"
    if name == "X1_s20_wide_B":
        r["success"] = "0/6 (abgebrochen, aus Episoden-Logs)"; r["physics"] = "B"; r["cube_dr"] = "wide"
    r["experiments_md_row"] = md_row(name)
    rows.append(r)

for name in sorted(os.listdir(os.path.join(ER, "experiments"))):
    if os.path.isdir(os.path.join(ER, "experiments", name)):
        add_eval(name, f"eval_results/experiments/{name}")
for k in range(10000, 60001, 10000):
    n = f"X1h40c_{k}_wide_B"
    if not os.path.isdir(os.path.join(ER, "experiments", n)):
        add_eval(n, f"eval_results/experiments/{n}")

LEGACY = {"eval_videos_groot_abs": "synth-abs", "eval_videos_groot_rel": "synth-rel", "eval_videos_groot_cotrain_abs": "cotrain-abs",
          "eval_videos_groot_cotrain_rel": "cotrain-rel", "eval_videos_megamix": "Megamix", "validation_v3_stability_sweep": "Megamix",
          "validation_v4_grid_search": "Megamix", "validation_v5_executor": "Megamix"}
for sub in sorted(os.listdir(os.path.join(ER, "groot_cubestack"))):
    p = os.path.join(ER, "groot_cubestack", sub)
    if not os.path.isdir(p):
        continue
    run = LEGACY.get(sub, "")
    r = {c: "" for c in COLS}
    r.update(run_id=f"groot_cubestack/{sub}", result_dir=f"eval_results/groot_cubestack/{sub}", workstream="Evaluation",
             owner=OWNER["Evaluation"], kind="closed_loop", eval_script=EVAL_GROOT, valid="pre EVALFIX (ab Ep. 2 verfälscht)")
    j = os.path.join(ER, "groot_cubestack", "eval_results_" + sub.replace("eval_videos_", "") + ".json")
    if os.path.exists(j):
        d = json.load(open(j)); r.update(n_episodes=d.get("num_episodes", ""), success=f"{d.get('num_success')}/{d.get('num_episodes')}")
    if run:
        t = TRAIN[run]
        r.update(model_name=model_name(run), train_script=t["train_script"], config=t["config"], dataset=t["dataset"],
                 dataset_hf=t.get("dataset_hf", ""), checkpoint_hf=t.get("checkpoint_hf", ""), base_checkpoint=f"Lauf {run}")
    else:
        r.update(model_name="mehrere (Vergleich)", notes="mehrere Modelle, siehe README im Ordner")
    r["experiments_md_row"] = md_row("M-A") if sub == "validation_v5_executor" else md_row(f"groot_cubestack/{sub}")
    rows.append(r)

for sub, run in (("unifolm_vla_action_head_only", "UnifoLM-action-head"), ("unifolm_vla_mix", "UnifoLM-mix"),
                 ("unifolm_vla_real_kisski_v1_baseline", "UnifoLM-real"), ("unifolm_vla_real_kisski_v2_blackhands", "UnifoLM-real"),
                 ("unifolm_vla_real_kisski_v3_scenefix", "UnifoLM-real"), ("unifolm_vla_real_kisski_v4_softarms", "UnifoLM-real")):
    if not os.path.isdir(os.path.join(ER, sub)):
        continue
    t = TRAIN[run]; r = {c: "" for c in COLS}
    r.update(model_name=model_name(run), run_id=sub, result_dir=f"eval_results/{sub}", workstream="Evaluation", owner=OWNER["Evaluation"],
             kind="closed_loop", eval_script=EVAL_UNIFOLM, train_script=t["train_script"], config=t["config"], dataset=t["dataset"],
             dataset_hf=t.get("dataset_hf", ""), checkpoint_hf=t.get("checkpoint_hf", ""), base_checkpoint=f"Lauf {run}",
             valid="pre EVALFIX (ab Ep. 2 verfälscht)", notes="Details in der README des Ordners")
    rows.append(r)

for sub, ws, kind, script, note, key in (
        ("replay_upper_bound", "Simulation", "replay", REPLAY, "R1-R4: Replay der Teleop-Demos als Obergrenze", "R1"),
        ("data_diff", "Simulation", "data", "Simulation/IsaacLab/scripts/tools/cubestack_data_diff.py",
         "D2: Vergleich Synth vs. Real; hand_poses.json wird von allen h4-Evals genutzt", "D2")):
    r = {c: "" for c in COLS}
    r.update(run_id=sub, result_dir=f"eval_results/{sub}", workstream=ws, owner=OWNER[ws], kind=kind, eval_script=script,
             valid="n/a", notes=note, experiments_md_row=md_row(key))
    rows.append(r)

with open(os.path.join(ER, "RUNS_MANIFEST.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=COLS); w.writeheader(); w.writerows(rows)

def esc(s):
    return str(s).replace("|", "\\|")

md = ["# RUNS_MANIFEST", "",
      "Automatisch erzeugt von [`run_scripts/make_manifest.py`](run_scripts/make_manifest.py); nicht von Hand ändern.",
      f"Stand: {dt.date.today().isoformat()}. Maschinenlesbar mit allen Spalten: [`RUNS_MANIFEST.csv`](RUNS_MANIFEST.csv).", "",
      "- **Abgabemodell:** Expert-Mix 150k (Lauf X1c2, checkpoint-60000, 5/10), HF `Fichtl00/GR00T-N1.7-CubeStack-X1` (Repo-Root).",
      "- **Gültigkeit:** Policy-Evals vor dem Reset-Fix (15.12.2026) sind ab Episode 2 verfälscht (`pre EVALFIX`).",
      "- **Platzhalter:** `<GROOT_OUTPUTS>` = Output-Ordner des GR00T-Trainings (nicht im Repo), `<DATA_ROOT>` = LeRobot-Datensätze.",
      "- **Workstreams:** Simulation (Andreas), Training (Fabian), Evaluation (Saeed).",
      "- **Doku leer:** Lauf stammt aus der Zeit vor `experiments.md` (SFT-Plan v3); Beschreibung dann in der README des Ordners",
      "  bzw. in `Dokumentation/Training/*.md` (z. B. `groot_n17_megamix_finetuning.md`, `groot_vs_unifolm_vla_vergleich.md`).", "",
      "## Trainingsläufe", "",
      "| Modell | Lauf-ID | Datum | Skript | Config | Datensatz | Basis | Schritte | Checkpoint lokal | Checkpoint HF | Doku | Notiz |",
      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    if r["kind"] == "train":
        md.append("| " + " | ".join(esc(r[c]) for c in ("model_name", "run_id", "date", "train_script", "config", "dataset", "base_checkpoint",
                                                         "steps", "checkpoint_local", "checkpoint_hf", "experiments_md_row", "notes")) + " |")
md += ["", "## Ergebnisordner", "",
       "| Modell | Lauf / Ordner | Workstream | Art | Datum | Checkpoint | Skript | Physik | Würfel | Executor | Ergebnis | Gültig | Doku | Notiz |",
       "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    if r["kind"] != "train":
        link = f"[`{r['run_id']}`](../{r['result_dir']})" if os.path.isdir(os.path.join(ROOT, r["result_dir"])) else f"`{r['run_id']}`"
        ck = r["checkpoint_local"] or r["checkpoint_hf"] or r["base_checkpoint"]
        md.append("| " + " | ".join([esc(r["model_name"]), link] + [esc(x) for x in (
            r["workstream"], r["kind"], r["date"], ck, r["eval_script"].split(" (")[0], r["physics"], r["cube_dr"], r["executor"],
            r["success"], r["valid"], r["experiments_md_row"], r["notes"])]) + " |")
open(os.path.join(ER, "RUNS_MANIFEST.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print(len(rows), "Zeilen ->", os.path.join("eval_results", "RUNS_MANIFEST.{csv,md}"))
