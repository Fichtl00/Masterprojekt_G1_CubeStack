"""Gemeinsame Hilfen fuer die Belege in D_Evaluation (Punkte 14-20).
Nur Auswertung vorhandener Dateien, keine Evals. Pfade absolut."""
import glob, json, os, re, csv
import sys as _sys, os as _os2; _sys.path.insert(0, _os2.path.dirname(_os2.path.abspath(__file__)))
from belege_style import REPO, BELEGE, HOME, GROOT_OUTPUTS, UNIFOLM_OUTPUTS, DATA_ROOT, WORK_LOGS, ext  # noqa: E402
import numpy as np

ROOT = REPO
EXP = f"{ROOT}/eval_results/experiments"
OUT = f"{ROOT}/Dokumentation/Praesentation/Belege/D_Evaluation"
PHASES = ("reach", "contact", "grip_closed", "lift", "place_2", "place_3")
PHASE_DE = {"reach": "Annäherung (reach)", "contact": "Kontakt (contact)", "grip_closed": "Griff geschlossen (grip_closed)",
            "lift": "Anheben (lift)", "place_2": "Gelb auf Rot (place_2)", "place_3": "Grün auf Gelb (place_3)",
            "success": "Erfolg (Kriterium)"}

# Arm-Startpose (Unitree-Datensatz), Kopie aus
# Simulation/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomanipulation/pick_place/g1_dex3_cfg_1_cube_stack.py:88-93
DATASET_INIT_ARMS = np.array([-0.05662, 0.31445, 0.12487, -0.28736, 0.20897, 0.13095, -0.09767,
                              -0.40259, -0.34180, -0.01584, 0.17989, 0.00290, -0.09826, 0.29865])

# Saubere Laeufe nach dem Reset-Fix vom 15.12. (hard_reset in eval_cubestack_groot.py:289)
CLEAN_FIXED = ["X1_short2_wide_A", "X1_s20_wide_B"]

# Kette-Log (Scratchpad) und Kopie als Beleg im Ordner
CHAIN_LOG = WORK_LOGS + "/chain_x1c_h40.log"
CHAIN_LOG_COPY = f"{OUT}/belege_kette_x1c_h40_log.txt"


def rel(p):
    return os.path.relpath(p, ROOT)


def x1c_runs():
    """Alle X1c-Checkpoints 10k..60k; vorhanden oder nicht."""
    return [(k, f"X1c_{k}_wide_B") for k in range(10000, 60001, 10000)]


def load_results(run):
    p = f"{EXP}/{run}/results.json"
    return (json.load(open(p)), p) if os.path.exists(p) else (None, None)


def episode_npz(run):
    return sorted(glob.glob(f"{EXP}/{run}/**/episode_*.npz", recursive=True))


def phases_from_npz(run):
    """Rekonstruktion aus den Episoden-Logs (phase_first je Episode, -1 = nicht erreicht).
    Erfolg ist im npz nicht gespeichert; Erfolg wird ueber den Eval-Log bestimmt."""
    eps = []
    for f in episode_npz(run):
        z = np.load(f)
        pf = dict(zip([str(s) for s in z["phase_names"]], z["phase_first"].tolist()))
        eps.append({f"phase_{p}": pf.get(p, -1) >= 0 for p in PHASES} | {"_npz": f, "num_steps": len(z["q"])})
    return eps


def success_from_log(logfile):
    """Zeilen 'Episode k: ERFOLG|nicht erfolgreich' aus einem Eval-Log."""
    out = {}
    for line in open(logfile, errors="ignore"):
        m = re.search(r"Episode (\d+): (ERFOLG|nicht erfolgreich)", line)
        if m:
            out[int(m.group(1))] = m.group(2) == "ERFOLG"
    return out


def chain_log_lines():
    """'X1c_<k>_wide_B <succ> / 10 [(steps, reset_dev, jerk), ...]' aus dem Kette-Log (oder der Kopie)."""
    src = CHAIN_LOG if os.path.exists(CHAIN_LOG) else CHAIN_LOG_COPY
    res = {}
    if not os.path.exists(src):
        return res, None
    for line in open(src, errors="ignore"):
        m = re.match(r"(X1c_\d+_wide_B) (\d+) / (\d+) (\[.*\])", line.strip())
        if m:
            tup = re.findall(r"\((\d+), ([\d.]+), ([\d.]+)\)", m.group(4))
            res[m.group(1)] = dict(succ=int(m.group(2)), n=int(m.group(3)),
                                   jerk=[float(t[2]) for t in tup], steps=[int(t[0]) for t in tup])
    return res, src


def write_csv(path, rows, header):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("CSV", path)


def klar(fam, k=None):
    """Klarname je Lauf/Checkpoint (projektweit, siehe Root-README). fam = interne ID, k = Checkpoint-Schritt im Lauf."""
    off = {"X1": 0, "X1c": 30000, "X1c2": 90000, "X1h40": 0, "X1h40c": 30000}
    if fam in off:
        tot = (k if k is not None else 30000) + off[fam]
        val = f"{tot / 1000:g}".replace(".", ",") + "k"
        return ("Expert-Mix Chunk-40 " if fam.startswith("X1h40") else "Expert-Mix ") + val
    return {"run0": "Co-Training Hand-Kommandos", "run0b": "Co-Training Hand-Hold", "run0c": "Co-Training Hand-Hold Synth×3",
            "megamix": "Multitask-Megamix 324k"}.get(fam, fam)


def klar_eval(folder):
    """Klarname aus einem Eval-Ordnernamen (z. B. X1c2_60000_wide_B -> Expert-Mix 150k)."""
    m = re.match(r"(X1h40c|X1h40|X1c2|X1c)_(\d+)_", folder)
    if m:
        return klar(m.group(1), int(m.group(2)))
    if folder.startswith(("X1_s20", "X1_short")):
        return klar("X1", 30000)
    return folder
