"""Punkt 16: Tabelle aller Closed-Loop-Laeufe (Modell-Evals in Isaac Lab, keine Replays/Experten-Laeufe).
Quellen: eval_results/**/results.json bzw. eval_results_*.json; Episoden-Logs (npz) fuer Takt und Reset-Messung.
Datum = aelteste Dateizeit im Lauf-Ordner (Dateisystem, keine Doku-Angabe).
Reset-Messung aus D20_reset_jerk_episoden.csv (vorher D20_reset_jerk.py laufen lassen).
Neu erzeugen: python <Belege>/_scripts/D16_laeufe_tabelle.py"""
import sys, os, datetime, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from D_common import *

ER = f"{ROOT}/eval_results"
files = sorted(set(glob.glob(f"{ER}/**/results.json", recursive=True)) | set(glob.glob(f"{ER}/**/eval_results_*.json", recursive=True)))
files = [f for f in files if "/metrics/" not in f]

MODEL = [  # (Muster im Pfad, Modell/Checkpoint, Beleg)
    (r"X1h40c_(\d+)_", lambda m: f"GR00T {klar('X1h40c', int(m.group(1)))} (X1h40c ckpt-{m.group(1)})", "Ordnername; experiments.md X1h40c"),
    (r"X1h40_(\d+)_", lambda m: f"GR00T {klar('X1h40', int(m.group(1)))} (X1h40 ckpt-{m.group(1)})", "Ordnername; experiments.md X1h40"),
    (r"X1c2_(\d+)_", lambda m: f"GR00T {klar('X1c2', int(m.group(1)))} (X1c2 ckpt-{m.group(1)})", "Ordnername; experiments.md X1c2"),
    (r"X1c_(\d+)_", lambda m: f"GR00T {klar('X1c', int(m.group(1)))} (X1c ckpt-{m.group(1)})", "Ordnername; Kette-Log"),
    (r"X1_s20|X1_short", lambda m: "GR00T Expert-Mix 30k (X1 ckpt-30000)", "experiments.md:115; trainingsmethodik_belege.md:58"),
    (r"_run0b\b|run0b/", lambda m: "GR00T Co-Training Hand-Hold (Run 0b) ckpt-6000", "experiments.md:82,121"),
    (r"_run0c\b|run0c/", lambda m: "GR00T Co-Training Hand-Hold Synth×3 (Run 0c) ckpt-6000", "experiments.md:85-86"),
    (r"E1_run0|E2_run0/|E2r_|E3_run0|E3z_run0|O3_oracle_run0|TE_h2", lambda m: "GR00T Co-Training Hand-Kommandos (Run 0) ckpt-6000", "experiments.md:55-62,91-93"),
    (r"validation_v5_executor|validation_v3|validation_v4|eval_videos_megamix", lambda m: "GR00T Multitask-Megamix 324k", "closed_loop_stabilitaet.md:74; Gitter-README"),
    (r"validation_v2_hand_mult_1.2/(\w+)/", lambda m: f"GR00T {m.group(1).replace('_', '-')} (Hand x1,2)", "gesamt_validierung.md:39-41"),
    (r"eval_results_groot_(\w+)\.json", lambda m: f"GR00T {m.group(1).replace('_', '-')}", "gesamt_validierung.md:30-35"),
    (r"unifolm_vla_mix/checkpoint_comparison_\w+/(\w+)/", lambda m: f"UnifoLM-VLA mix {m.group(1)}", "gesamt_validierung.md:125-135"),
    (r"unifolm_vla_mix/eval_videos_unifolm_mix_final_default", lambda m: "UnifoLM-VLA mix final (Default-Settings)", "gesamt_validierung.md:117"),
    (r"unifolm_vla_real_kisski_(v\d_\w+)/", lambda m: f"UnifoLM-VLA real ({m.group(1)})", "gesamt_validierung.md:96-104"),
    (r"unifolm_vla_action_head_only", lambda m: "UnifoLM-VLA nur Action-Head", "gesamt_validierung.md:91"),
]


def model_of(f):
    for pat, fn, src in MODEL:
        m = re.search(pat, f)
        if m:
            return fn(m), src
    return "nicht dokumentiert", ""


reset_csv = f"{OUT}/D20_reset_jerk_episoden.csv"
RES = {}
if os.path.exists(reset_csv):
    import csv as _csv
    for r in _csv.DictReader(open(reset_csv)):
        if r["Startabweichung_Arm_rad"]:
            RES.setdefault(r["Lauf"], []).append((int(r["Episode"]), float(r["Startabweichung_Arm_rad"])))

rows, hashes = [], {}
for f in files:
    d = json.load(open(f))
    eps = d.get("episodes")
    if not isinstance(eps, list) or not eps or "success" not in eps[0]:
        continue
    run_dir = os.path.dirname(f)
    run = os.path.basename(run_dir) if f.endswith("results.json") else os.path.basename(f)[:-5]
    lab = os.path.relpath(run_dir, ER).replace("groot_cubestack/", "").replace("experiments/", "") if f.endswith("results.json") else run
    h = hashlib.md5(json.dumps(eps, sort_keys=True).encode()).hexdigest()
    dup = hashes.get(h); hashes.setdefault(h, rel(f))
    mt = min(os.path.getmtime(os.path.join(dp, x)) for dp, _, fs in os.walk(run_dir) for x in fs) if f.endswith("results.json") else os.path.getmtime(f)
    date = datetime.datetime.fromtimestamp(mt).strftime("%Y-%m-%d")
    model, msrc = model_of(f)
    npz = sorted(glob.glob(f"{run_dir}/**/episode_*.npz", recursive=True)) if f.endswith("results.json") else []
    fps = d.get("env_fps") or (d.get("executor") or {}).get("env_fps") or (float(np.load(npz[0])["env_fps"]) if npz else None)
    fps = round(fps, 1) if fps else None
    old = date < "2026-12-13"
    phys = d.get("physics")
    if phys is not None:
        physik = "B (Reibung 1,0 / 0,1 kg)" if phys.get("diag_cube_friction") == 1.0 else "A (Env-Default 3,0/2,5, 0,05 kg)"
    elif old:
        physik = "alte Env (vor Korrektur 13.12.)"
    else:
        physik = "A (Env-Default; Kopf ohne Physik-Feld)"
    streu = d.get("cube_dr") or ("nicht dokumentiert (alte Env)" if old else "default (Kopf ohne Feld; wide erst ab 14.12., status.md)")
    steps = sorted({e["num_steps"] for e in eps})
    maxst = max(steps)
    sec = f"{maxst / fps:.0f}" if fps else "nicht dokumentiert"
    nsucc = sum(bool(e["success"]) for e in eps)
    if run in CLEAN_FIXED or run.startswith(("X1c_", "X1c2_", "X1h40_", "X1h40c_")):
        rs = "nach Fix (hard_reset)"
        if run in RES:
            rs += f"; Startabw. Ep. 2+ max {max(v for e, v in RES[run] if e > 1):.2f} rad"
    elif run in RES:
        rs = f"vor Fix, betroffen ab Ep. 2; Startabw. Ep. 2+ max {max(v for e, v in RES[run] if e > 1):.2f} rad (Ep. 1: {dict(RES[run])[1]:.2f})"
    else:
        rs = "vor Fix (gleicher Reset-Aufruf, keine Logs zum Nachmessen)"
    rows.append([lab, date, model, physik, streu, maxst, fps if fps else "nicht dokumentiert", sec, len(eps), f"{nsucc}/{len(eps)}",
                 rs, ("Duplikat von " + dup) if dup else "", rel(f), msrc])
# X1_s20_wide_B: kein results.json (Lauf nach 6 von 20 Episoden abgebrochen) -> aus Episoden-Logs und Eval-Log
r = "X1_s20_wide_B"; npz = episode_npz(r)
if npz:
    log = glob.glob(f"{EXP}/{r}/logs/*.log")[0]
    succ = success_from_log(log)
    mt = min(os.path.getmtime(x) for x in npz)
    rows.append([r, datetime.datetime.fromtimestamp(mt).strftime("%Y-%m-%d"), "GR00T Expert-Mix 30k (X1 ckpt-30000)", "B (Reibung 1,0 / 0,1 kg)", "wide",
                 1200, 30.0, "40", len(npz), f"{sum(succ.get(i + 1, False) for i in range(len(npz)))}/{len(npz)}",
                 "nach Fix (hard_reset); Startabw. Ep. 2+ max " + f"{max(v for e, v in RES.get(r, [(2, float('nan'))]) if e > 1):.2f} rad",
                 "kein results.json, abgebrochen nach 6 von 20 Ep.", rel(log), "trainingsmethodik_belege.md:58; Log-Kopf"])
rows.sort(key=lambda r: (r[1], r[0]))
H = ["Lauf", "Datum (Dateizeit)", "Modell/Checkpoint", "Physik", "Wuerfel-Streuung", "Max. Schritte", "Takt [Hz]",
     "Laenge [s]", "Episoden", "Erfolg", "Reset-Status", "Hinweis", "Quelle Ergebnis", "Quelle Modell"]
write_csv(f"{OUT}/D16_laeufe_tabelle.csv", rows, H)

nd = [r for r in rows if not r[11].startswith("Duplikat")]
old = [r for r in nd if r[1] < "2026-12-13"]; new = [r for r in nd if r[1] >= "2026-12-13"]
fix = [r for r in nd if r[10].startswith("nach Fix")]
s = lambda R: (sum(r[8] for r in R), sum(int(r[9].split("/")[0]) for r in R))
with open(f"{OUT}/D16_laeufe_tabelle.md", "w") as fo:
    fo.write("# Alle Closed-Loop-Läufe (Modell-Evals)\n\n")
    fo.write(f"Erzeugt von `Dokumentation/Praesentation/Belege/_scripts/D16_laeufe_tabelle.py` am "
             f"{datetime.datetime.now():%d.%m.%Y %H:%M}. Datum = älteste Dateizeit im Ergebnisordner. "
             "Takt aus `env_fps` im Kopf bzw. aus den Episoden-Logs; fehlt beides: nicht dokumentiert.\n\n")
    fo.write(f"- Läufe: {len(nd)} (ohne {len(rows) - len(nd)} Duplikat, s. Hinweis), Episoden {s(nd)[0]}, Erfolge {s(nd)[1]}\n")
    fo.write(f"- bis Oktober (alte Env): {len(old)} Läufe, {s(old)[0]} Episoden, {s(old)[1]} Erfolge\n")
    fo.write(f"- ab 13.12.: {len(new)} Läufe, {s(new)[0]} Episoden, {s(new)[1]} Erfolge; davon nach Reset-Fix: "
             f"{len(fix)} Läufe, {s(fix)[0]} Episoden, {s(fix)[1]} Erfolge\n")
    fo.write("- Startabweichung = Arm-Gelenke nach dem ersten Env-Schritt gegen die Unitree-Startpose (D20). "
             "Auch bei korrektem Reset liegt sie bei 0,03–0,24 rad, weil der erste Schritt schon eine Bewegung enthält.\n\n")
    cols = [0, 1, 2, 3, 4, 7, 8, 9, 10, 11]
    fo.write("| " + " | ".join(H[c] for c in cols) + " |\n|" + "---|" * len(cols) + "\n")
    for r in rows:
        fo.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")
    fo.write("\nQuellen je Zeile (Ergebnisdatei, Modellzuordnung) stehen in `D16_laeufe_tabelle.csv`.\n")
print("MD", f"{OUT}/D16_laeufe_tabelle.md")
