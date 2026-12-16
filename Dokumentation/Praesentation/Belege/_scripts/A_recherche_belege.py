"""Belege Abschnitt A (Recherche): Datensatz-Übersicht (Abb. + CSV) der 13 Unitree-G1-Dex3-Datensätze.

Quelle: <DATA_ROOT>/lerobot_groot_megamix/meta/episodes.jsonl (Längen, Task-Texte)
Trennung CameraPackaging/GraspSquare (gleicher Task-Text "camera packaging"): Konvertierungsreihenfolge
in Training/GR00T_Data/convert_megamix.py (REAL_DATASETS, Z. 36-49; sequenziell Z. 178-183) und
Episodenzahlen laut HF meta/info.json (CameraPackaging 201, GraspSquare 301).
HF-Metadaten (info.json) zum Abgleich: Kopien in A_Recherche/_quellen_hf_info/.
"""
import json, os, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from belege_style import *  # noqa: F401,F403

OUT = REPO + "/Dokumentation/Praesentation/Belege/A_Recherche"
MM = DATA_ROOT + "/lerobot_groot_megamix/meta/episodes.jsonl"
HF = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BELEGE, "A_Recherche", "_quellen_hf_info")  # Kopien von HF meta/info.json, abgerufen 15.12.2026

# Reihenfolge wie convert_megamix.py REAL_DATASETS; Synth (16) vorweg (Episoden 0-15)
ORDER = ["BlockStacking", "CameraPackaging", "GraspSquare", "ObjectPlacement", "Pouring", "ToastedBread",
         "PickApple", "PickBottle", "PickCharger", "PickGum", "PickSnack", "PickTissue", "PickDoll"]
eps = [json.loads(l) for l in open(MM)]
# zusammenhängende Blöcke gleicher Task-Texte
blocks = []
for e in eps:
    t = e["tasks"][0]
    if blocks and blocks[-1]["task"] == t:
        blocks[-1]["ende"] = e["episode_index"]; blocks[-1]["n"] += 1; blocks[-1]["frames"] += e["length"]
    else:
        blocks.append(dict(task=t, start=e["episode_index"], ende=e["episode_index"], n=1, frames=e["length"]))
assert blocks[0]["task"] == "Pick up the cubes and stack them." and blocks[0]["n"] == 16
real = blocks[1:]
assert len(real) == 12 and real[1]["task"] == "camera packaging" and real[1]["n"] == 502
# Block "camera packaging" (502 Ep.) = CameraPackaging (erste 201) + GraspSquare (folgende 301)
cp = real[1]
L = {e["episode_index"]: e["length"] for e in eps}
split = cp["start"] + 201
cam = dict(task=cp["task"], start=cp["start"], ende=split - 1, n=201, frames=sum(L[i] for i in range(cp["start"], split)))
gsq = dict(task=cp["task"], start=split, ende=cp["ende"], n=cp["ende"] - split + 1, frames=sum(L[i] for i in range(split, cp["ende"] + 1)))
real = [real[0], cam, gsq] + real[2:]
rows = []
for name, b in zip(ORDER, real):
    r = dict(datensatz=f"unitreerobotics/G1_Dex3_{name}_Dataset", kurzname=name, task_text=b["task"],
             megamix_episoden_von=b["start"], megamix_episoden_bis=b["ende"], episoden=b["n"], frames=b["frames"],
             dauer_h_bei_30fps=round(b["frames"] / 30 / 3600, 2), mittlere_episodenlaenge_s=round(b["frames"] / b["n"] / 30, 1))
    if HF and os.path.exists(f"{HF}/{name}.info.json"):
        i = json.load(open(f"{HF}/{name}.info.json"))
        r.update(hf_total_episodes=i.get("total_episodes"), hf_total_frames=i.get("total_frames"), hf_fps=i.get("fps"),
                 hf_codebase=i.get("codebase_version"))
    rows.append(r)
df = pd.DataFrame(rows)
df["anmerkung"] = ""
df.loc[df.kurzname == "GraspSquare", "anmerkung"] = ("Task-Text im Original 'camera packaging'; Daten und Videos byte-identisch zu "
                                                     "BlockStacking (gleiche LFS-Hashes auf HF, gleiche MD5 in Megamix)")
df.to_csv(f"{OUT}/A2_datensaetze_g1_dex3.csv", index=False)
print(df[["kurzname", "episoden", "frames", "megamix_episoden_von", "megamix_episoden_bis"]].to_string())
print("Summe real:", df.episoden.sum(), df.frames.sum(), "+ Synth 16 /", blocks[0]["frames"])

def de(x):
    return f"{int(x):,}".replace(",", ".")


d = df.sort_values("episoden")
fig, ax = new_fig()
cols = [ORANGE if k == "GraspSquare" else (GREEN if k == "BlockStacking" else BLUE) for k in d.kurzname]
bars = ax.barh(d.kurzname, d.episoden, color=cols)
for b_, (n, f) in zip(bars, zip(d.episoden, d.frames)):
    ax.text(b_.get_width() + 4, b_.get_y() + b_.get_height() / 2, f"{n} Ep.  ({de(f)} Frames)",
            va="center", fontsize=8.5, color=TXT2)
ax.set_xlabel("Episoden")
ax.set_xlim(0, d.episoden.max() * 1.75)
ax.grid(axis="y", visible=False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=GREEN, label="Zielaufgabe Würfelstapeln (Quelle der 50 Real-Episoden)"),
                   Patch(color=ORANGE, label="Duplikat von BlockStacking (identische Dateien)"),
                   Patch(color=BLUE, label="andere Aufgaben")], frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.25), fontsize=8.5)
fig.subplots_adjust(left=0.17)
finish(fig, "Öffentliche Unitree-G1-Dex3-Datensätze (13) im Megamix",
       f"Summe {de(df.episoden.sum())} Episoden, {de(df.frames.sum())} Frames (30 fps), plus 16 eigene Teleop-Episoden; "
       "lerobot_groot_megamix/meta/episodes.jsonl",
       f"{OUT}/A2_datensaetze_g1_dex3.png")
