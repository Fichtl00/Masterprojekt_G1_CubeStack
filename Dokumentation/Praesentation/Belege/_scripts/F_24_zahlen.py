"""Beleg 24: Projekt in Zahlen. Liest Trainingslaufzeiten (train_runtime aus Groot/outputs/finetune_*.log, nur CubeStack/
Megamix), UnifoLM-Laufzeiten (TensorBoard-Events), Datensatzgroessen (meta/info.json) und Eval-Episoden (results.json,
matrix.csv). Schreibt F24_*.csv nach Belege/F_Fazit/ und gibt die Summen aus.
Aufruf: python F_24_zahlen.py"""
import os, re, json, glob, csv, datetime
import sys as _sys, os as _os2; _sys.path.insert(0, _os2.path.dirname(_os2.path.abspath(__file__)))
from belege_style import REPO, BELEGE, HOME, GROOT_OUTPUTS, UNIFOLM_OUTPUTS, DATA_ROOT, WORK_LOGS, ext  # noqa: E402

MP = REPO
GO = GROOT_OUTPUTS
DS = DATA_ROOT
SP = WORK_LOGS
OUT = f"{MP}/Dokumentation/Praesentation/Belege/F_Fazit"


def runtime(log):
    m = re.findall(r"'train_runtime': ([0-9.]+)", open(log, errors="ignore").read())
    return float(m[-1]) if m else None


def tb_hours(path):
    try:
        from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
    except Exception:
        return None
    ws = [e.wall_time for e in EventFileLoader(path).Load()]
    return (max(ws) - min(ws)) / 3600 if ws else None


# ------------------------------------------------------------------ Trainingslaeufe
# (Name, Modell, Datum, Daten, Schritte, Log, Ausgabeordner, Bemerkung)
G = [
    ("synth-abs", "GR00T N1.7", "15.09.2026", "16 Synth (Teleop)", 3000, "finetune_cubestack_abs.log", "cubestack_abs", ""),
    ("synth-rel", "GR00T N1.7", "15.09.2026", "16 Synth (Teleop)", 3000, "finetune_cubestack_rel.log", "cubestack_rel", ""),
    ("cotrain-abs", "GR00T N1.7", "15.09.2026", "16 Synth + 50 Real", 6000, "finetune_cubestack_cotrain_abs.log", "cubestack_cotrain_abs", ""),
    ("cotrain-rel", "GR00T N1.7", "15.09.2026", "16 Synth + 50 Real", 6000, "finetune_cubestack_cotrain_rel.log", "cubestack_cotrain_rel", ""),
    ("Multitask-Megamix Probelauf (val1h)", "GR00T N1.7", "09.10.2026", "Megamix (3168 Ep.)", None, "finetune_megamix_val1h.log", "megamix_val1h", "Testlauf ~1 h vor dem vollen Megamix-Lauf"),
    ("Multitask-Megamix 324k", "GR00T N1.7", "09.–11.10.2026", "Megamix (3168 Ep.)", 324000, "finetune_megamix_full.log", "megamix_full", ""),
    ("Synth-abs Hand-Kommandos (S1)", "GR00T N1.7", "13.12.2026", "16 Synth, Hände korrigiert, 30 Hz", 3000, "finetune_cubestack_abs_handcmd_30hz.log", "cubestack_abs_handcmd_30hz", ""),
    ("Co-Training Hand-Kommandos (Run 0)", "GR00T N1.7", "13.12.2026", "16 Synth + 50 Real, korrigiert", 6000, "finetune_cubestack_cotrain_handcmd_30hz.log", "cubestack_cotrain_handcmd_30hz", ""),
    ("Co-Training Hand-Hold (Run 0b)", "GR00T N1.7", "14.12.2026", "v2hold (66 Ep.)", 6000, "finetune_cubestack_cotrain_v2hold_run0b.log", "cubestack_cotrain_v2hold_run0b", ""),
    ("Co-Training Hand-Hold Synth×3 (Run 0c)", "GR00T N1.7", "14.12.2026", "v2hold Synth ×3 (98 Ep.)", 6000, "finetune_cubestack_cotrain_v2hold_synthx3_run0c.log", "cubestack_cotrain_v2hold_synthx3_run0c", ""),
    ("Expert-Mix 30k (X1)", "GR00T N1.7", "15.12.2026", "541 Experte + 50 Real", 30000, "finetune_cubestack_x1.log", "cubestack_x1", ""),
    ("Expert-Mix bis 90k (X1c)", "GR00T N1.7", "15.12.2026", "541 Experte + 50 Real", 60000, "finetune_cubestack_x1c.log", "cubestack_x1c", "Weitertraining ab Expert-Mix 30k"),
    ("Expert-Mix Chunk-40 30k (X1h40)", "GR00T N1.7", "16.12.2026", "541 Experte + 50 Real", 30000, "finetune_cubestack_x1h40.log", "cubestack_x1h40", "Action-Chunk 40, ab Basis"),
    ("Expert-Mix bis 150k (X1c2)", "GR00T N1.7", "16.12.2026", "541 Experte + 50 Real", 60000, "finetune_cubestack_x1c2.log", "cubestack_x1c2", "Weitertraining ab Expert-Mix 90k; Abgabemodell = Expert-Mix 150k"),
]
rows = []
for name, model, date, data, steps, log, odir, note in G:
    rt = runtime(f"{GO}/{log}")
    exists = os.path.isdir(f"{GO}/{odir}")
    rows.append(dict(lauf=name, modell=model, datum=date, daten=data, schritte=steps or "nicht dokumentiert",
                     hardware="1× L40S", gpus=1, laufzeit_h=round(rt / 3600, 2), gpu_h=round(rt / 3600, 2),
                     checkpoint_lokal=("vorhanden" if exists else "gelöscht"), bemerkung=note,
                     quelle=f"Groot/outputs/{log} (train_runtime)"))
# UnifoLM
ah = tb_hours(sorted(glob.glob(UNIFOLM_OUTPUTS + "/g1_dex3_blockstacking_scratch/tensorboard/events.*"))[-1])
rows.append(dict(lauf="UnifoLM nur Action-Head", modell="UnifoLM-VLA", datum="15.08.2026", daten="301 Real",
                 schritte="24.000 (Abbruch, Platte voll)", hardware="1× L40S", gpus=1, laufzeit_h=round(ah, 2),
                 gpu_h=round(ah, 2), checkpoint_lokal="vorhanden (steps_2000–24000 laut Doku)",
                 bemerkung="TensorBoard-Spanne bis Schritt 26.000; Doku schätzt 2,3 h für 30k",
                 quelle="Groot/outputs_unifolm_vla/g1_dex3_blockstacking_scratch/tensorboard/events.out.tfevents.1786811585.*"))
for name, date, data, tb in [
        ("UnifoLM real", "09.–10.09.2026", "301 Real", f"{SP}/hf_real/tensorboard/events.out.tfevents.1788981097.ggpu177.2810508.0"),
        ("UnifoLM mix", "18.09.2026", "301 Real + 16 Synth (3:1)", f"{SP}/hf_mix/tensorboard/events.out.tfevents.1789721359.ggpu185.4055100.0")]:
    h = tb_hours(tb)
    rows.append(dict(lauf=name, modell="UnifoLM-VLA", datum=date, daten=data, schritte=30000, hardware="4× A100 (KISSKI)",
                     gpus=4, laufzeit_h=round(h, 2), gpu_h=round(4 * h, 2), checkpoint_lokal="HF (Fichtl00/Unifolm-VLA_" + name.split()[-1] + ")",
                     bemerkung="GPU-h = 4 × Wandzeit", quelle="HF-Repo Fichtl00/Unifolm-VLA_" + name.split()[-1] +
                     " tensorboard/ (lokale Kopie scratchpad/hf_" + name.split()[-1] + "/)"))
with open(f"{OUT}/F24_trainingslaeufe.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
l40 = sum(r["gpu_h"] for r in rows if r["hardware"] == "1× L40S")
a100 = sum(r["gpu_h"] for r in rows if "A100" in r["hardware"])
print(f"Trainingslaeufe: {len(rows)} (GR00T {sum(1 for r in rows if r['modell']=='GR00T N1.7')}, "
      f"UnifoLM {sum(1 for r in rows if r['modell']=='UnifoLM-VLA')})")
print(f"L40S Training: {l40:.1f} h, A100: {a100:.1f} GPU-h")

# ------------------------------------------------------------------ Eval-Episoden (Closed Loop, Modell)
ev = []
mx = list(csv.DictReader(open(f"{MP}/eval_results/metrics/results/matrix.csv")))
m_eps = sum(int(r["episodes"]) for r in mx if not r["identical_to"])
m_sec = sum(int(r["episodes"]) * float(r["mean_wall_seconds"]) for r in mx if not r["identical_to"])
gr = sum(int(r["episodes"]) for r in mx if not r["identical_to"] and "groot" in r["source"])
ev.append(dict(gruppe="Sept./Okt. 2026 (Bericht 0/222)", modell=f"GR00T {gr}, UnifoLM {m_eps - gr}", laeufe=sum(1 for r in mx if not r["identical_to"]),
               episoden=m_eps, erfolge=sum(int(r["successes"]) for r in mx if not r["identical_to"]),
               episodenlaufzeit_h=round(m_sec / 3600, 2), reset_korrekt="nein (wahrscheinlich)",
               quelle="eval_results/metrics/results/report.md, matrix.csv"))
for label, pat, rk in [
        ("13.12. Multitask-Megamix validation_v5_executor", f"{MP}/eval_results/groot_cubestack/validation_v5_executor/*/results.json", "nein (wahrscheinlich)"),
        ("13.–15.12. experiments vor Reset-Fix", None, "nein"),
        ("15.12. experiments mit hard_reset", None, "ja")]:
    if pat:
        fs = sorted(glob.glob(pat))
    else:
        fs = sorted(glob.glob(f"{MP}/eval_results/experiments/*/results.json"))
        fix = datetime.datetime(2026, 12, 15, 13, 0).timestamp()
        fs = [f for f in fs if (os.path.getmtime(f) >= fix) == (rk == "ja")]
    eps = [e for f in fs for e in json.load(open(f))["episodes"]]
    ev.append(dict(gruppe=label, modell="GR00T", laeufe=len(fs), episoden=len(eps), erfolge=sum(1 for e in eps if e.get("success")),
                   episodenlaufzeit_h=round(sum(e.get("duration_s", 0) for e in eps) / 3600, 2), reset_korrekt=rk,
                   quelle=("eval_results/groot_cubestack/validation_v5_executor/*/results.json" if pat else
                           "eval_results/experiments/{" + ",".join(os.path.basename(os.path.dirname(f)) for f in fs) + "}/results.json")))
# X1_s20: kein results.json (abgebrochen), Zaehlung aus dem Eval-Log
lg = open(f"{SP}/eval_v6_X1_s20_wide_B.log").read()
eps = re.findall(r"Episode \d+: (nicht erfolgreich|erfolgreich) \| \d+ Steps \| ([0-9.]+)s", lg)
ev.append(dict(gruppe="15.12. Expert-Mix 30k, X1_s20 (abgebrochen, kein results.json)", modell="GR00T", laeufe=1, episoden=len(eps),
               erfolge=sum(1 for e in eps if e[0] == "erfolgreich"), episodenlaufzeit_h=round(sum(float(e[1]) for e in eps) / 3600, 2),
               reset_korrekt="ja", quelle="scratchpad/eval_v6_X1_s20_wide_B.log"))
with open(f"{OUT}/F24_closed_loop_episoden.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(ev[0].keys())); w.writeheader(); w.writerows(ev)
tot = sum(e["episoden"] for e in ev)
print("Closed-Loop-Episoden:", tot, [(e["gruppe"][:30], e["episoden"], e["erfolge"]) for e in ev])
print("Episodenlaufzeit Evals (h):", round(sum(e["episodenlaufzeit_h"] for e in ev), 1))

# ------------------------------------------------------------------ Replays und Experte (keine Modell-Evals)
rp = []
for f in sorted(glob.glob(f"{MP}/eval_results/replay_upper_bound/*.json")) + sorted(glob.glob(f"{MP}/eval_results/experiments/*/summary.json")):
    o = json.load(open(f))
    if o.get("kind", "replay") != "replay" and "replay_upper_bound" not in f:
        continue
    n = o.get("n") or len(o.get("episodes", []))
    rp.append(("Replay Teleop-Demos", os.path.relpath(f, MP), n))
for f in sorted(glob.glob(f"{MP}/eval_results/experiments/E4_gate/replay_*/*.json")):
    rp.append(("Replay Experte (Gate E4)", os.path.relpath(f, MP), json.load(open(f))["n"]))
for f in sorted(glob.glob(f"{MP}/eval_results/experiments/*/expert.json")):
    rp.append(("Skript-Experte Gesamtaufgabe (Tests/Gates)", os.path.relpath(f, MP), json.load(open(f))["num_episodes"]))
for f in sorted(glob.glob(f"{MP}/eval_results/experiments/*/grasp.json")):
    rp.append(("Skript-Experte Einzelgriff (Tests/Gates)", os.path.relpath(f, MP), json.load(open(f))["num_trials"]))
with open(f"{OUT}/F24_replay_experte_episoden.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["art", "quelle", "episoden"]); w.writerows(rp)
agg = {}
for a, _, n in rp:
    agg[a] = agg.get(a, 0) + n
print("Replay/Experte:", agg)

# ------------------------------------------------------------------ Datensaetze
D = [("G1_Dex3_BlockStacking_Dataset_v21", "Real (Unitree), Quelle aller 50 Real-Episoden"),
     ("lerobot_cubestack_groot_abs", "16 Teleop-Demos (Synth), Sept."),
     ("lerobot_cubestack_groot_cotrain", "16 Synth + 50 Real, Sept."),
     ("lerobot_groot_megamix", "13 Unitree-Datensätze + 16 Synth"),
     ("lerobot_cubestack_groot_abs_handcmd_30hz", "Synth-abs Hand-Kommandos"),
     ("lerobot_cubestack_groot_cotrain_handcmd_30hz", "Co-Training Hand-Kommandos"),
     ("lerobot_cubestack_groot_cotrain_handcmd_30hz_v2hold", "Co-Training Hand-Hold"),
     ("lerobot_cubestack_groot_cotrain_handcmd_30hz_v2hold_synthx3", "Co-Training Hand-Hold Synth×3 (Synth-Episoden ×3)"),
     ("synth_expert_v1", "Skript-Experte, 541 Episoden (HF Fichtl00/Cube_Stacking_synth_expert_v1)"),
     ("lerobot_cubestack_x1", "Expert-Mix (alle Stufen, inkl. Chunk-40): synth_expert_v1 + 50 Real")]
dr = []
for name, note in D:
    i = json.load(open(f"{DS}/{name}/meta/info.json"))
    dr.append(dict(datensatz=name, verwendung=note, episoden=i["total_episodes"], frames=i["total_frames"], fps=i["fps"],
                   quelle=f"IsaacLab/Datasets/{name}/meta/info.json"))
with open(f"{OUT}/F24_datensaetze.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(dr[0].keys())); w.writeheader(); w.writerows(dr)
for d in dr:
    print(d["datensatz"], d["episoden"], d["frames"], d["fps"])
