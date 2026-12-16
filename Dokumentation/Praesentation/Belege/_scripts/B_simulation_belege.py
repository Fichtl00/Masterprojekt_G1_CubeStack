"""Belege Abschnitt B (Simulation und Datengenerierung): Abbildungen 5, 6, 8 + CSV.

Nur Auswertung bestehender Daten (keine Sim, keine GPU). Aufruf:
    python B_simulation_belege.py
"""
import glob, json, os, subprocess, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from belege_style import *  # noqa: F401,F403
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle

ROOT = REPO
OUT = f"{ROOT}/Dokumentation/Praesentation/Belege/B_Simulation"
RAW = f"{OUT}/rohdaten/E4_rec_expert_json"  # Kopie von <scratchpad>/res/e4gate/runs/E4_rec_*/expert.json
DS = DATA_ROOT
os.makedirs(f"{OUT}/einzelbilder", exist_ok=True)
CUBE_COL = {"cube_red": RED, "cube_yellow": "#e6b800", "cube_green": GREEN}
CUBE_DE = {"cube_red": "Rot", "cube_yellow": "Gelb", "cube_green": "Grün"}

# ---------------------------------------------------------------- 6a Würfel-Startpositionen
rows = []
src = json.load(open(f"{DS}/synth_expert_v1/meta/expert_source.json"))
ds_idx = {(e["source_file"].split("/")[-2], e["source_demo"]): e["episode_index"] for e in src}
for f in sorted(glob.glob(f"{RAW}/E4_rec_*_expert.json")):
    run = os.path.basename(f).replace("_expert.json", "")
    d = json.load(open(f))
    k_ok = 0
    for e in d["episodes"]:
        ok = bool(e["success"])
        ds_ep = ds_idx.get((run, f"demo_{k_ok}")) if ok else None
        if ok:
            k_ok += 1
        r = dict(lauf=run, physik=run[7], episode=e["episode"], erfolg=ok, synth_expert_v1_episode=ds_ep,
                 schritte=e["steps"], dauer_s=e["duration_s"], tempo_faktor=e["speed"])
        for nm in ("cube_red", "cube_yellow", "cube_green"):
            r[f"{CUBE_DE[nm].lower()}_x_m"], r[f"{CUBE_DE[nm].lower()}_y_m"] = e["init"][nm][0], e["init"][nm][1]
        for p in e["picks"]:
            r[f"{CUBE_DE[p['cube']].lower()}_arm"] = p["side"]
            r[f"{CUBE_DE[p['cube']].lower()}_griff"] = p["strategy"]
            r[f"{CUBE_DE[p['cube']].lower()}_gier_grad"] = p["yaw_deg"]
        rows.append(r)
pos = pd.DataFrame(rows)
pos.to_csv(f"{OUT}/B6_wuerfel_startpositionen.csv", index=False)
ok = pos[pos.erfolg]
# Plausibilität: Länge im Datensatz == Schritte im expert.json
L = {json.loads(l)["episode_index"]: json.loads(l)["length"] for l in open(f"{DS}/synth_expert_v1/meta/episodes.jsonl")}
mismatch = int(sum(L[int(r.synth_expert_v1_episode)] != r.schritte for r in ok.itertuples()))
print("Episoden gesamt", len(pos), "erfolgreich", len(ok), "Längen-Abweichungen zum Datensatz", mismatch)

fig, ax = new_fig()
# Achsen: horizontal = y (Welt), vertikal = x (Welt); Patches daher in (y, x)
ax.add_patch(Rectangle((-0.03, 0.34), 0.06, 0.02, color="#222222", zorder=3))  # Band 6x2 cm, 90 Grad gedreht (Env-Cfg Z. 189-191)
ax.add_patch(Circle((0.0, 0.35), 0.09, fill=False, ls="--", color=GREY, lw=1, zorder=2))
ax.add_patch(Rectangle((-0.22, 0.30), 0.14, 0.06, fill=False, ls=":", color=GREY, lw=1))
ax.add_patch(Rectangle((0.08, 0.30), 0.14, 0.06, fill=False, ls=":", color=GREY, lw=1))
for nm in ("cube_red", "cube_yellow", "cube_green"):
    c = CUBE_DE[nm].lower()
    ax.scatter(ok[f"{c}_y_m"], ok[f"{c}_x_m"], s=9, color=CUBE_COL[nm], alpha=0.65, lw=0,
               label=f"{CUBE_DE[nm]} (n = {len(ok)})", zorder=4)
fail = pos[~pos.erfolg]
for nm in ("cube_red", "cube_yellow", "cube_green"):
    c = CUBE_DE[nm].lower()
    ax.scatter(fail[f"{c}_y_m"], fail[f"{c}_x_m"], s=22, marker="x", color=CUBE_COL[nm], lw=1, zorder=5)
ax.scatter([], [], marker="x", color=TXT2, label=f"nicht im Datensatz (Fehlschlag, n = {len(fail)})")
ax.plot([], [], color="#222222", lw=6, label="Stapel-Band (0,35 | 0)")
ax.plot([], [], color=GREY, ls="--", label="Sperrzone 9 cm um das Band")
ax.plot([], [], color=GREY, ls=":", label="DR-Bereich x 0,30–0,36, |y| 0,08–0,22")
ax.set_xlim(0.26, -0.26)  # Blick aus der Kopfkamera: Roboter-links (y>0) erscheint links
ax.set_ylim(0.245, 0.455)
ax.set_aspect("equal")
ax.set_xlabel("y [m]  (links positiv = linker Arm, rechts negativ = rechter Arm)")
ax.set_ylabel("x [m] (vom Roboter weg)")
ax.legend(loc="center left", fontsize=8.5, frameon=False, bbox_to_anchor=(1.01, 0.5))
fig.subplots_adjust(left=0.07, right=0.66, bottom=0.12)
finish(fig, "Würfel-Startpositionen der Experten-Episoden (synth_expert_v1)",
       f"Gemessene Startlagen (expert.json, Läufe E4_rec_A1–B4), {len(ok)} von {len(pos)} Episoden erfolgreich, "
       "Draufsicht", f"{OUT}/B6_wuerfel_startpositionen.png")

# ---------------------------------------------------------------- 6b Episodenlänge Experte vs. Real
x1 = [json.loads(l) for l in open(f"{DS}/lerobot_cubestack_x1/meta/episodes.jsonl")]
merge = json.load(open(f"{DS}/lerobot_cubestack_x1/meta/merge_info.json"))["episodes"]
fps = json.load(open(f"{DS}/lerobot_cubestack_x1/meta/info.json"))["fps"]
lr = []
for e, m in zip(x1, merge):
    real = "stack three block" in e["tasks"]
    lr.append(dict(x1_episode=e["episode_index"], quelle="Real (G1_Dex3_BlockStacking)" if real else "Experte (synth_expert_v1)",
                   quell_datensatz=os.path.basename(m["source"]), quell_episode=m["source_episode"],
                   frames=e["length"], dauer_s=round(e["length"] / fps, 3)))
lens = pd.DataFrame(lr)
lens.to_csv(f"{OUT}/B6_episodenlaenge_experte_vs_real.csv", index=False)
ex = lens[lens.quelle.str.startswith("Experte")].dauer_s
re_ = lens[lens.quelle.str.startswith("Real")].dauer_s
stats = {"Experte": dict(n=len(ex), mittel=ex.mean(), median=ex.median(), min=ex.min(), max=ex.max()),
         "Real": dict(n=len(re_), mittel=re_.mean(), median=re_.median(), min=re_.min(), max=re_.max())}
print(json.dumps(stats, indent=1, default=float))
fig, ax = new_fig()
bins = np.arange(12, max(re_.max(), ex.max()) + 1.5, 1.0)
ax.hist(ex, bins=bins, color=BLUE, alpha=0.75, label=f"Experte, n = {len(ex)}", density=True)
ax.hist(re_, bins=bins, color=ORANGE, alpha=0.65, label=f"Real, n = {len(re_)}", density=True)
for v, c, nm in ((ex.mean(), BLUE, "Experte"), (re_.mean(), ORANGE, "Real")):
    ax.axvline(v, color=c, ls="--", lw=1.5)
    ax.text(v + 0.3, 0.97, f"Mittelwert {nm}: {v:.1f} s".replace(".", ","), color=c, fontsize=9.5, va="top",
            transform=ax.get_xaxis_transform())
ax.set_xlabel("Episodenlänge [s] (Frames / 30 fps)")
ax.set_ylabel("Anteil der Episoden (Dichte)")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.85))
finish(fig, "Episodenlänge: Skript-Experte gegen reale Teleoperation",
       f"lerobot_cubestack_x1: Episoden 0–540 Experte, 541–590 Real (30 fps); Median Experte {ex.median():.2f} s, Real {re_.median():.2f} s".replace(".", ","),
       f"{OUT}/B6_episodenlaenge_experte_vs_real.png")

# ---------------------------------------------------------------- 5a Ablaufschema Expert-Pipeline
phases = [  # (Phase, Default-Dauer s, Beschreibung, Zeilen cubestack_scripted_expert.py)
    ("Reset + Würfel-DR", None, "Env-Reset, Würfel 'wide', Tempofaktor, 25 Halteschritte", "181–187; Env-Cfg v2 Z. 287–331"),
    ("Würfel wählen", None, "feste Reihenfolge Rot, Gelb, Grün; Ziel Band bzw. oberster Würfel", "249, 258–262"),
    ("Arm wählen", None, "Tischseite des Würfels (y<0 rechts), Wechsel wenn IK-Fehler > 5 mm und anderer Arm besser", "291–299"),
    ("Griff wählen", None, "pad_middle oder pad_index zufällig", "256; cubestack_expert_lib.py Z. 26–31"),
    ("IK-Plan", None, "Zielposen pre/grasp/lift/carry/place, Pinocchio-IK", "264–290; lib Z. 64–118"),
    ("pre (Anfahren)", 1.2, "8 cm über Würfel, Hand vorformen", "49, 53, 327"),
    ("descend (Absenken)", 0.6, "auf Greifpose", "54, 328"),
    ("close (Greifen)", 0.5, "Hand schließen (Pad-Pinch)", "55, 329"),
    ("lift (Heben)", 0.6, "8 cm anheben, Griffversatz messen", "56, 330–339"),
    ("carry (Tragen)", 1.2, "7 cm über Ablageziel (Versatz ausgeglichen)", "50, 57, 340–344"),
    ("place (Ablegen)", 0.7, "auf Ablagehöhe + 4 mm", "51, 58, 345"),
    ("release (Loslassen)", 0.4, "Hand öffnen auf Vorform", "59, 346"),
    ("retreat (Zurückziehen)", 0.5, "8 cm hoch; freier Arm fährt in Startpose", "52, 60, 347; 208–215"),
    ("DART-Rauschen", None, "glattes Rauschen sigma 0,01 rad auf ausgeführte Armziele, Stützwerte alle 0,5 s, Label = sauberes Ziel", "74–78, 216–222"),
]
pd.DataFrame(phases, columns=["schritt", "default_dauer_s", "beschreibung", "zeilen_cubestack_scripted_expert_py"]).to_csv(
    f"{OUT}/B5_expert_pipeline_schema.csv", index=False)
fig, ax = new_fig()
fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02)
ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis("off"); ax.grid(False)


def box(x, y, w, h, t, sub="", fc="#eaf2fc", ec=BLUE, fs=9.5, fs2=7.3):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.0", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h * (0.68 if sub else 0.5), t, ha="center", va="center", fontsize=fs, fontweight="bold", color=TXT)
    if sub:
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=fs2, color=TXT2, linespacing=1.15)


def arrow(x0, y0, x1, y1, **kw):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=TXT2, lw=1.2, **kw))


# Zeile 1: Episode-Setup und Planung je Würfel
top = [("Reset", "Würfel-Streuung 'wide'\nTempo ×0,8–1,2 (E4)", "#f2f2f2", GREY),
       ("Würfel wählen", "fest: Rot → Gelb → Grün\nZiel: Band bzw. Turm", "#eaf2fc", BLUE),
       ("Arm wählen", "Tischseite des Würfels;\nIK-Fehler > 5 mm: anderer Arm", "#eaf2fc", BLUE),
       ("Griff wählen", "Pad-Pinch zufällig: Daumen–\nMittel- oder –Zeigefinger", "#eaf2fc", BLUE),
       ("IK-Plan", "Zielposen pre, grasp, lift,\ncarry, place (Pinocchio)", "#eaf2fc", BLUE)]
w1, g1 = 17.6, 2.5
for i, (t, s_, fc, ec) in enumerate(top):
    x = 0.5 + i * (w1 + g1)
    box(x, 39, w1, 10, t, s_, fc, ec)
    if i:
        arrow(x - g1 + 0.3, 44, x - 0.3, 44)
# Zeile 2: Phasen
ph = [("Anfahren", "pre 1,2 s"), ("Absenken", "descend 0,6 s"), ("Greifen", "close 0,5 s"), ("Heben", "lift 0,6 s"),
      ("Tragen", "carry 1,2 s"), ("Ablegen", "place 0,7 s"), ("Loslassen", "release 0,4 s"), ("Zurück", "retreat 0,5 s")]
w, gap = 10.9, 1.6
for i, (t, s_) in enumerate(ph):
    x = 0.5 + i * (w + gap)
    hl = i in (2, 3)
    box(x, 21, w, 9, t, s_, "#fdeee4" if hl else "#eaf2fc", ORANGE if hl else BLUE, fs=9.2)
    if i:
        arrow(x - gap + 0.25, 25.5, x - 0.25, 25.5)
arrow(90.3, 38.6, 6.0, 30.4)  # IK-Plan -> Anfahren
arrow(96.0, 30.4, 30.0, 38.6, connectionstyle="arc3,rad=0.12", ls="--")  # Zurück -> nächster Würfel
ax.text(57, 35.6, "nächster Würfel (3×)", ha="center", fontsize=8.3, color=TXT2, style="italic")
# Zeile 3: Querschnitt
box(0.5, 2, 31, 12, "IK je Schritt", "Pinocchio-Arm-IK, Min-Jerk-Profil + Slerp\nzwischen den Zielposen (lib Z. 55, 64–118)", "#f2f2f2", GREY)
box(34.5, 2, 31, 12, "Griffversatz-Ausgleich", "Versatz Würfel ↔ IK-Punkt nach dem Heben\ngemessen, beim Ablegen abgezogen (Z. 334–343)", "#f2f2f2", GREY)
box(68.5, 2, 31, 12, "DART-Rauschen σ 0,01 rad", "nur auf ausgeführte Armziele, glatt (Stützwerte\nalle 0,5 s); Label = sauberes Expertenziel", "#f2f2f2", GREY)
for x in (16, 50, 84):
    ax.annotate("", (x, 20.4), (x, 14.6), arrowprops=dict(arrowstyle="-", color=GREY, lw=1, ls=":"))
finish(fig, "Skript-Experte: Ablauf einer Episode",
       "cubestack_scripted_expert.py: Phasen Z. 327–347, Arm-Wahl Z. 291–299, DART Z. 216–222; Dauern = Defaults Z. 53–60",
       f"{OUT}/B5_expert_pipeline_schema.png", top=0.86)

# ---------------------------------------------------------------- 5b Standbilder E3v_A_video_s0
V = f"{ROOT}/eval_results/experiments/E3v_A_video_s0/videos/episode_000_ok.mp4"
# 50 Hz, Tempo 1,0: Griff 1 (Rot) beginnt bei t=0 (25 Halteschritte werden nicht aufgezeichnet), je Griff 5,7 s
# Raster im Video (cubestack_expert_lib.grid_frame Z. 120-134): oben cam_left_high | cam_right_high, unten
# cam_left_wrist | cam_right_wrist, je 640x480. Collage: Kopfkamera links + Handgelenkkamera des aktiven Arms.
stills = [(1.1, "1  Anfahren (Rot, rechter Arm)", "pre, Griff 1: 0,0–1,2 s", "right"),
          (2.25, "2  Greifen (Pad-Pinch Daumen–Mittelfinger)", "close, Griff 1: 1,8–2,3 s", "right"),
          (3.6, "3  Heben und Tragen zum Stapel-Band", "lift/carry, Griff 1: 2,3–4,1 s", "right"),
          (10.6, "4  Ablegen: Gelb auf Rot (linker Arm)", "release, Griff 2: 10,5–10,9 s", "left")]
tmp = f"{OUT}/einzelbilder"
recs = []
for i, (t, lab, ph_, arm) in enumerate(stills, 1):
    p = f"{tmp}/B5_standbild_{i}_t{str(t).replace('.', '_')}s_raster.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", V, "-frames:v", "1", p], check=True)
    pc = f"{tmp}/B5_standbild_{i}_t{str(t).replace('.', '_')}s_kopf_hand.png"
    wx = 640 if arm == "right" else 0
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", p, "-filter_complex",
                    f"[0]crop=640:480:0:0[h];[0]crop=640:480:{wx}:480[w];[h][w]hstack=2", pc], check=True)
    recs.append(dict(nr=i, zeit_s=t, frame_50hz=int(round(t * 50)), beschriftung=lab, phase_laut_defaults=ph_,
                     handgelenkkamera=f"cam_{arm}_wrist", datei_raster=os.path.relpath(p, OUT), datei=os.path.relpath(pc, OUT),
                     quelle=os.path.relpath(V, ROOT)))
pd.DataFrame(recs).to_csv(f"{OUT}/B5_phasen_standbilder.csv", index=False)
fig, axs = plt.subplots(2, 2, figsize=(10, 5.2), dpi=150)
for a, r in zip(axs.ravel(), recs):
    a.imshow(plt.imread(f"{OUT}/{r['datei']}")); a.axis("off")
    a.set_title(f"{r['beschriftung']}  (t = {str(r['zeit_s']).replace('.', ',')} s)", fontsize=9.5, color=TXT, loc="left")
fig.subplots_adjust(left=0.02, right=0.98, bottom=0.01, hspace=0.18, wspace=0.03)
finish(fig, "Skript-Experte in Aktion: vier Phasen einer Episode",
       "E3v_A_video_s0/videos/episode_000_ok.mp4 (Physik A, 50 Hz); je Bild links Kopfkamera, rechts Handgelenk des aktiven Arms",
       f"{OUT}/B5_phasen_standbilder.png", top=0.86)

# ---------------------------------------------------------------- 8 Szene mit vier Kameras
cams = ["cam_left_high", "cam_right_high", "cam_left_wrist", "cam_right_wrist"]
cam_de = {"cam_left_high": "Kopfkamera links", "cam_right_high": "Kopfkamera rechts",
          "cam_left_wrist": "Handgelenk links", "cam_right_wrist": "Handgelenk rechts"}
T8 = 2.0  # s, Episode 0 von synth_expert_v1 (30 fps): rechte Hand nähert sich dem roten Würfel
recs = []
for c in cams:
    v = f"{DS}/synth_expert_v1/videos/chunk-000/observation.images.{c}/episode_000000.mp4"
    p = f"{tmp}/B8_{c}_ep000_t{str(T8).replace('.', '_')}s.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(T8), "-i", v, "-frames:v", "1", p], check=True)
    recs.append(dict(kamera=c, bezeichnung=cam_de[c], zeit_s=T8, frame_30fps=int(round(T8 * 30)), aufloesung="640x480",
                     datei=os.path.relpath(p, OUT), quelle=ext(v)))
pd.DataFrame(recs).to_csv(f"{OUT}/B8_szene_vier_kameras.csv", index=False)
fig, axs = plt.subplots(2, 2, figsize=(10, 5.2), dpi=150)
for a, r in zip(axs.ravel(), recs):
    a.imshow(plt.imread(f"{OUT}/{r['datei']}")); a.axis("off")
    a.set_title(f"{r['bezeichnung']} ({r['kamera']})", fontsize=9.5, color=TXT, loc="left")
fig.subplots_adjust(left=0.2, right=0.8, bottom=0.01, hspace=0.16, wspace=0.04)
finish(fig, "Simulationsszene aus vier Kameraperspektiven",
       f"synth_expert_v1, Episode 0, t = {str(T8).replace('.', ',')} s (Frame {int(T8 * 30)}), Isaac Lab, Env CubeStack-JointSpaceV2",
       f"{OUT}/B8_szene_vier_kameras.png", top=0.86)
json.dump(stats, open(f"{OUT}/B6_episodenlaenge_kennzahlen.json", "w"), indent=1, default=float)
