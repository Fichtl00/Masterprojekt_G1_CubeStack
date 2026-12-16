"""Belege Abschnitt C (Training), Punkte 9-13. Nur Auswertung vorhandener Dateien, keine GPU.
Aufruf: python C_training_belege.py
Schreibt nach Belege/C_Training/ (PNG 1500x780 + CSV je Abbildung, Markdown-Tabellen)."""
import sys, os, json, glob, struct, math, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from belege_style import *
import pandas as pd
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch, Patch

OUT = REPO + "/Dokumentation/Praesentation/Belege/C_Training"
G = GROOT_OUTPUTS
U = UNIFOLM_OUTPUTS
HF = f"{OUT}/_quellen_hf"          # Kopien der HF-Metadaten (Fichtl00/...), heruntergeladen 15.12.2026
DS = DATA_ROOT
EMA_A = 0.98                          # einheitliches EMA-Alpha auf geloggte Punkte
TEAL = "#17becf"


def gr(path):
    lh = json.load(open(path))["log_history"]; t = [x for x in lh if "loss" in x]
    return (np.array([x["step"] for x in t]), np.array([x["loss"] for x in t]),
            np.array([x.get("learning_rate", np.nan) for x in t]))


def tb(path, tag="action_dit_loss"):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(path, size_guidance={"scalars": 0}); ea.Reload()
    d = ea.Scalars(tag)
    return np.array([e.step for e in d]), np.array([e.value for e in d])


def train_loss_from_log(log):
    if not os.path.exists(log): return np.nan
    val = np.nan
    for line in open(log, errors="ignore"):
        if "'train_loss':" in line:
            val = float(line.split("'train_loss':")[1].split("}")[0].split(",")[0])
    return val

# ---------------------------------------------------------------------------------------------
# 12. Einheitliche Loss-Werte
# ---------------------------------------------------------------------------------------------
RUNS = [  # (Lauf, Modell, Quelle-Typ, Pfad, Log)
    ("synth-abs", "GR00T N1.7", "trainer", f"{HF}/synth-abs/trainer_state.json", f"{G}/finetune_cubestack_abs.log"),
    ("synth-rel", "GR00T N1.7", "trainer", f"{HF}/synth-rel/trainer_state.json", f"{G}/finetune_cubestack_rel.log"),
    ("cotrain-abs", "GR00T N1.7", "trainer", f"{HF}/cotrain-abs/trainer_state.json", f"{G}/finetune_cubestack_cotrain_abs.log"),
    ("cotrain-rel", "GR00T N1.7", "trainer", f"{HF}/cotrain-rel/trainer_state.json", f"{G}/finetune_cubestack_cotrain_rel.log"),
    ("Multitask-Megamix Probelauf (val1h)", "GR00T N1.7", "trainer", f"{G}/megamix_val1h/checkpoint-8000/trainer_state.json", f"{G}/finetune_megamix_val1h.log"),
    ("Multitask-Megamix 324k", "GR00T N1.7", "trainer", f"{G}/megamix_full/checkpoint-324000/trainer_state.json", f"{G}/finetune_megamix_full.log"),
    ("Synth-abs Hand-Kommandos (30 Hz)", "GR00T N1.7", "trainer", f"{G}/cubestack_abs_handcmd_30hz/cubestack_abs_handcmd_30hz/checkpoint-3000/trainer_state.json", f"{G}/finetune_cubestack_abs_handcmd_30hz.log"),
    ("Co-Training Hand-Kommandos", "GR00T N1.7", "trainer", f"{G}/cubestack_cotrain_handcmd_30hz/cubestack_cotrain_handcmd_30hz/checkpoint-6000/trainer_state.json", f"{G}/finetune_cubestack_cotrain_handcmd_30hz.log"),
    ("Co-Training Hand-Hold", "GR00T N1.7", "trainer", f"{G}/cubestack_cotrain_v2hold_run0b/cubestack_cotrain_v2hold_run0b/checkpoint-6000/trainer_state.json", f"{G}/finetune_cubestack_cotrain_v2hold_run0b.log"),
    ("Co-Training Hand-Hold Synth×3", "GR00T N1.7", "trainer", f"{G}/cubestack_cotrain_v2hold_synthx3_run0c/cubestack_cotrain_v2hold_synthx3_run0c/checkpoint-6000/trainer_state.json", f"{G}/finetune_cubestack_cotrain_v2hold_synthx3_run0c.log"),
    ("Expert-Mix 30k", "GR00T N1.7", "trainer", f"{G}/cubestack_x1/cubestack_x1/checkpoint-30000/trainer_state.json", f"{G}/finetune_cubestack_x1.log"),
    ("Expert-Mix 90k (+60k ab 30k)", "GR00T N1.7", "trainer", f"{G}/cubestack_x1c/cubestack_x1c/checkpoint-60000/trainer_state.json", f"{G}/finetune_cubestack_x1c.log"),
    ("Expert-Mix 150k (+60k ab 90k)", "GR00T N1.7", "trainer", f"{G}/cubestack_x1c2/cubestack_x1c2/checkpoint-60000/trainer_state.json", f"{G}/finetune_cubestack_x1c2.log"),
    ("Expert-Mix Chunk-40 30k", "GR00T N1.7", "trainer", f"{G}/cubestack_x1h40/cubestack_x1h40/checkpoint-30000/trainer_state.json", f"{G}/finetune_cubestack_x1h40.log"),
    ("UnifoLM nur Action-Head", "UnifoLM-VLA", "tb", glob.glob(f"{U}/g1_dex3_blockstacking_scratch/tensorboard/events.out.tfevents.1786811585*")[0], None),
    ("UnifoLM real", "UnifoLM-VLA", "tb", glob.glob(f"{HF}/unifolm_real/tensorboard/events*")[0], None),
    ("UnifoLM mix", "UnifoLM-VLA", "tb", glob.glob(f"{HF}/unifolm_mix/tensorboard/events*")[0], None),
]
rows = []
for name, model, typ, path, log in RUNS:
    if typ == "trainer":
        x, y, _ = gr(path); tag = "loss (trainer_state.json log_history)"
    else:
        x, y = tb(path); tag = "action_dit_loss (TensorBoard)"
    e = ema(y, EMA_A)
    rows.append(dict(Lauf=name, Modell=model, Groesse=tag, Schritte_letzter_Log=int(x[-1]),
                     Log_Intervall_Schritte=int(np.median(np.diff(x))), n_Logpunkte=len(y),
                     EMA_Endwert=round(float(e[-1]), 4), letzter_Rohwert=round(float(y[-1]), 4),
                     Mittel_letzte_10_Logs=round(float(y[-10:].mean()), 4),
                     train_loss_Mittel_Log=(round(train_loss_from_log(log), 4) if log else np.nan),
                     Quelle=path.replace(HOME + "/", "~/"),
                     Log=(log.replace(HOME + "/", "~/") if log else "nicht vorhanden (UnifoLM loggt kein train_loss-Mittel)")))
df12 = pd.DataFrame(rows)
df12 = df12.replace(r"tfevents\.(\d+)\.[^.]+\.", r"tfevents.\1.<host>.", regex=True)
df12.to_csv(f"{OUT}/C12_loss_endwerte.csv", index=False)
with open(f"{OUT}/C12_loss_endwerte.md", "w") as f:
    f.write("# C12 Einheitliche Loss-Werte je Lauf\n\n")
    f.write(f"EMA mit alpha = {EMA_A} auf die geloggten Punkte (Startwert = erster Logpunkt), Skript "
            "`Belege/_scripts/C_training_belege.py` (Funktion `ema` aus `belege_style.py`).\n"
            "GR00T loggt alle 10 Schritte (alpha 0,98 ≈ Fenster ~50 Logs ≈ 500 Schritte), UnifoLM alle 50 Schritte "
            "(≈ 2.500 Schritte). GR00T-Loss (Flow-Matching, GR00T-Normierung) und UnifoLM-`action_dit_loss` sind "
            "**nicht direkt vergleichbar**; auch innerhalb GR00T unterscheiden sich Daten und Aktionsformat.\n\n")
    cols = ["Lauf", "Modell", "Schritte_letzter_Log", "Log_Intervall_Schritte", "EMA_Endwert", "letzter_Rohwert",
            "Mittel_letzte_10_Logs", "train_loss_Mittel_Log"]
    f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
    for _, r in df12.iterrows():
        f.write("| " + " | ".join("–" if (isinstance(r[c], float) and np.isnan(r[c])) else str(r[c]).replace(".", ",") if isinstance(r[c], float) else str(r[c]) for c in cols) + " |\n")
    f.write("\nQuellen je Zeile: Spalten `Quelle` und `Log` in `C12_loss_endwerte.csv`.\n")
print(df12[["Lauf", "EMA_Endwert", "letzter_Rohwert", "Mittel_letzte_10_Logs", "train_loss_Mittel_Log"]].to_string())

# ---------------------------------------------------------------------------------------------
# 11. X1 + X1c durchgehend
# ---------------------------------------------------------------------------------------------
x1, y1, l1 = gr(f"{G}/cubestack_x1/cubestack_x1/checkpoint-30000/trainer_state.json")
x2, y2, l2 = gr(f"{G}/cubestack_x1c/cubestack_x1c/checkpoint-60000/trainer_state.json")
X = np.concatenate([x1, x2 + 30000]); Y = np.concatenate([y1, y2]); L = np.concatenate([l1, l2])
E = ema(Y, EMA_A)
pd.DataFrame(dict(Lauf=["Expert-Mix bis 30k"] * len(x1) + ["Expert-Mix 30k–90k"] * len(x2), Schritt_lauf=np.concatenate([x1, x2]),
                  Schritt_gesamt=X, Loss_roh=Y, Loss_EMA_098=np.round(E, 6), Lernrate=L)).to_csv(f"{OUT}/C11_loss_x1_x1c.csv", index=False)
fig, ax = new_fig()
ax.plot(X / 1000, Y, color=BLUE, alpha=0.18, lw=0.8, label="Loss roh (alle 10 Schritte)")
ax.plot(X / 1000, E, color=BLUE, lw=2, label=f"Loss geglättet (EMA {EMA_A:.2f})".replace(".", ","))
ax.set_yscale("log"); ax.set_xlabel("Trainingsschritt gesamt (Tausend)"); ax.set_ylabel("Trainings-Loss (log. Skala)")
ax.axvline(30, color=GREY, ls="--", lw=1)
ax.axvspan(30, 33, color=ORANGE, alpha=0.12)
ax2 = ax.twinx(); ax2.plot(X / 1000, L * 1e4, color=ORANGE, lw=1.6, label="Lernrate")
ax2.set_ylabel("Lernrate (×10⁻⁴)", color=ORANGE); ax2.tick_params(axis="y", colors=ORANGE); ax2.set_ylim(0, 1.15)
ax2.spines["right"].set_visible(True); ax2.spines["top"].set_visible(False); ax2.grid(False)
ymax = ax.get_ylim()[1]
ax.text(15, ymax * 0.8, "Expert-Mix: ab Basis GR00T N1.7\n30.000 Schritte", ha="center", va="top", color=TXT, fontsize=9.5)
ax.text(60, ymax * 0.8, "Weitertraining ab Expert-Mix 30k\n+60.000 Schritte, neuer Warmup (5 % = 3.000)", ha="center", va="top", color=TXT, fontsize=9.5)
for xs, val in ((30, E[len(x1) - 1]), (90, E[-1])):
    ax.annotate(f"{val:.4f}".replace(".", ","), xy=(xs, val), xytext=(-6, -14), textcoords="offset points", ha="right", fontsize=9, color=TXT)
h1, lb1 = ax.get_legend_handles_labels(); h2, lb2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, lb1 + lb2, frameon=False, loc="lower left", fontsize=9.5)
finish(fig, "GR00T N1.7 Expert-Mix: Loss bis 90.000 Schritte auf durchgehender Achse",
       "541 Expert- + 50 Real-Ep. (334.633 Frames), Batch 8, LR 1e-4 Cosine, Warmup orange. Quelle: trainer_state.json", f"{OUT}/C11_loss_x1_x1c.png")

# ---------------------------------------------------------------------------------------------
# 10. Datenmix
# ---------------------------------------------------------------------------------------------
def count(ds):
    real = synth = re = se = 0
    for line in open(f"{DS}/{ds}/meta/episodes.jsonl"):
        e = json.loads(line)
        if e["tasks"] == ["Pick up the cubes and stack them."]: synth += e["length"]; se += 1
        else: real += e["length"]; re += 1
    return real, synth, re, se

MIX = [  # Lauf, Datensatz/Quelle, Synth-Art, Notiz
    ("UnifoLM nur Action-Head", "uf:g1_dex3_blockstacking_scratch", "–", ""),
    ("UnifoLM real", "uf:g1_dex3_blockstacking_full", "–", ""),
    ("UnifoLM mix", "uf:unifolm_vla_mix", "Teleop", "Sampling-Gewicht real:synth 3:1"),
    ("GR00T synth-abs/-rel", "lerobot_cubestack_groot_abs", "Teleop", "50 Hz"),
    ("GR00T cotrain-abs/-rel", "lerobot_cubestack_groot_cotrain", "Teleop", "Synth 50 Hz"),
    ("Multitask-Megamix", "lerobot_groot_megamix", "Teleop", "Real = 12 Task-Prompts / 13 Unitree-Datensätze"),
    ("Synth-abs Hand-Kommandos", "lerobot_cubestack_groot_abs_handcmd_30hz", "Teleop", "Hand-Labels neu, 30 Hz"),
    ("Co-Training Hand-Kommandos", "lerobot_cubestack_groot_cotrain_handcmd_30hz", "Teleop", ""),
    ("Co-Training Hand-Hold", "lerobot_cubestack_groot_cotrain_handcmd_30hz_v2hold", "Teleop", "Hand-Labels hold"),
    ("Co-Training Hand-Hold Synth×3", "lerobot_cubestack_groot_cotrain_handcmd_30hz_v2hold_synthx3", "Teleop", "Synth ×3"),
    ("Expert-Mix (alle Stufen)", "lerobot_cubestack_x1", "Experte", ""),
]
mrows = []
for run, src, art, note in MIX:
    if src.startswith("uf:"):
        st = json.load(open(f"{U}/{src[3:]}/dataset_statistics.json"))
        r = st["g1_dex3_blockstacking"]; s = st.get("g1_dex3_blockstacking_synth", {"num_transitions": 0, "num_trajectories": 0})
        real, synth, re, se = r["num_transitions"], s["num_transitions"], r["num_trajectories"], s["num_trajectories"]
        q = f"~/Groot/outputs_unifolm_vla/{src[3:]}/dataset_statistics.json"
    else:
        real, synth, re, se = count(src); q = f"~/IsaacLab/Datasets/{src}/meta/episodes.jsonl"
    mrows.append(dict(Lauf=run, Real_Episoden=re, Real_Frames=real, Synth_Art=art, Synth_Episoden=se, Synth_Frames=synth,
                      Frames_gesamt=real + synth, Synth_Anteil_Frames_Prozent=round(100 * synth / (real + synth), 1),
                      Notiz=note, Quelle=q))
dfm = pd.DataFrame(mrows); dfm.to_csv(f"{OUT}/C10_datenmix.csv", index=False)
print(dfm[["Lauf", "Real_Episoden", "Real_Frames", "Synth_Episoden", "Synth_Frames", "Synth_Anteil_Frames_Prozent"]].to_string())
fig, ax = new_fig()
CAP = 420000
yy = np.arange(len(dfm))[::-1]
rf = np.minimum(dfm.Real_Frames.values, CAP)
tele = np.where(dfm.Synth_Art == "Teleop", dfm.Synth_Frames, 0); expt = np.where(dfm.Synth_Art == "Experte", dfm.Synth_Frames, 0)
ax.barh(yy, rf, color=BLUE, label="Real (Unitree G1 Dex3)")
ax.barh(yy, tele, left=rf, color=ORANGE, label="Synth Teleop (16 Demos)")
ax.barh(yy, expt, left=rf, color=GREEN, label="Synth Experte (541 Episoden)")
ax.set_yticks(yy); ax.set_yticklabels(dfm.Lauf, fontsize=9.5); ax.set_xlim(0, CAP * 1.12)
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, p: f"{v/1000:.0f}k"))
ax.set_xlabel("Trainings-Frames (Tausend)"); ax.grid(axis="y", visible=False)
for y, (_, r) in zip(yy, dfm.iterrows()):
    tot = min(r.Real_Frames, CAP) + r.Synth_Frames
    lab = f"{r.Frames_gesamt:,.0f}".replace(",", ".") + f"  ({r.Synth_Anteil_Frames_Prozent:.1f} % synth)".replace(".", ",", 1)
    if r.Lauf == "UnifoLM mix": lab += ", Sampling 3:1 ≈ 25 %"
    if r.Real_Frames > CAP:
        lab = "2.592.840  (" + f"{r.Synth_Anteil_Frames_Prozent:.1f}".replace(".", ",") + " % synth), Balken gekürzt"
        ax.text(CAP * 0.995, y, "//", color="white", ha="right", va="center", fontsize=11, fontweight="bold")
    ax.text(min(tot, CAP) + 4000 if r.Real_Frames <= CAP else CAP * 0.45, y, lab, va="center", fontsize=8.5,
            color=TXT if r.Real_Frames <= CAP else "white")
ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.62), fontsize=9)
fig.subplots_adjust(left=0.235)
finish(fig, "Datenmix je Trainingslauf: Real- und Synth-Frames",
       "Frames aus meta/episodes.jsonl (GR00T) bzw. dataset_statistics.json (UnifoLM); Synth = eigener Sim-Prompt",
       f"{OUT}/C10_datenmix.png")

# ---------------------------------------------------------------------------------------------
# 9. Run-Zeitstrahl
# ---------------------------------------------------------------------------------------------
TL = pd.read_csv(f"{OUT}/C09_run_zeitstrahl.csv", parse_dates=["Start", "Ende"]).sort_values("Start", na_position="last").reset_index(drop=True)
fig, ax = new_fig()
n = len(TL); ys = np.arange(n)[::-1]
for y, (_, r) in zip(ys, TL.iterrows()):
    c = ORANGE if r.Modell.startswith("UnifoLM") else BLUE
    if pd.isna(r.Start):
        ax.plot(pd.Timestamp("2026-12-17"), y, "o", mfc="white", mec=BLUE, ms=6); ax.text(pd.Timestamp("2026-12-15"), y, "geplant", va="center", ha="right", fontsize=8, color=TXT2)
        continue
    ax.plot([r.Start, r.Ende if not pd.isna(r.Ende) else r.Start], [y, y], color=c, lw=6, solid_capstyle="round")
    ax.plot(r.Start, y, "o", color=c, ms=5)
    erg = str(r.Ergebnis_kurz)
    ax.text(r.Start + pd.Timedelta(days=2), y, erg, va="center", fontsize=8, color=TXT2) if r.Start < pd.Timestamp("2026-11-15") else \
        ax.text(r.Start - pd.Timedelta(days=2), y, erg, va="center", ha="right", fontsize=8, color=TXT2)
ax.set_yticks(ys); ax.set_yticklabels([f"{r.Run}  ({r.Start:%d.%m.})" if not pd.isna(r.Start) else f"{r.Run}  (geplant)" for _, r in TL.iterrows()], fontsize=8.5)
ax.set_xlim(pd.Timestamp("2026-08-01"), pd.Timestamp("2026-12-31"))
ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
    lambda v, p: ["Jan", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez"][mdates.num2date(v).month - 1]))
ax.grid(axis="y", visible=False)
ax.legend(handles=[Patch(color=ORANGE, label="UnifoLM-VLA"), Patch(color=BLUE, label="GR00T N1.7")], frameon=False, loc="lower left", fontsize=9)
fig.subplots_adjust(left=0.31)
finish(fig, "Trainingsläufe August bis Dezember 2026",
       "Start aus Log/TensorBoard; Zahl = Closed-Loop-Erfolge. Befund → Änderung → Ergebnis je Lauf: C09_run_zeitstrahl.csv",
       f"{OUT}/C09_run_zeitstrahl.png")

# ---------------------------------------------------------------------------------------------
# 13. Eingefroren / trainiert – Parameter aus Checkpoint-Headern
# ---------------------------------------------------------------------------------------------
def st_counts(files, keyfn):
    c = {}
    for fn in files:
        fh = open(fn, "rb"); n = struct.unpack("<Q", fh.read(8))[0]; h = json.loads(fh.read(n))
        for k, v in h.items():
            if k == "__metadata__": continue
            kk = keyfn(k); c[kk] = c.get(kk, 0) + math.prod(v["shape"])
    return c

def gkey(k):
    p = k.split(".")
    if p[0] == "backbone":
        if p[3] == "visual": return "visual.merger" if "merger" in k else "visual.encoder"
        return "language_model"
    return ".".join(p[:2])
ck = f"{G}/cubestack_x1c/cubestack_x1c/checkpoint-60000"
g = st_counts(sorted(glob.glob(f"{ck}/model-*.safetensors")), gkey)
u = st_counts(sorted(glob.glob(HOME + "/UnifoLM-VLM-Base/model-*.safetensors")),
              lambda k: "visual" if k.startswith("visual") else ("lm_head" if k.startswith("lm_head") else "language_model"))
UF_HEAD = 599_600_000  # laut unifolm_vla_scratch_finetuning_g1_dex3_blockstacking.md §5.2 (599,6 Mio.)
GBLK = [  # Name, Schlüssel, tune-Flag, trainiert?
    ("Bild-Encoder (Qwen3-VL Vision)", ["visual.encoder"], "tune_visual=false", False),
    ("Vision-Sprach-Merger (VLM-Projektor)", ["visual.merger"], "tune_visual=false", False),
    ("Sprachmodell (16 Schichten im Ckpt.)", ["language_model"], "tune_llm=false", False),
    ("VL-Self-Attention + VLLN", ["action_head.vl_self_attention", "action_head.vlln"], "tune_vlln=true", True),
    ("Projektoren: State-/Action-Encoder,\nAction-Decoder, Pos.-Embedding", ["action_head.state_encoder", "action_head.action_encoder", "action_head.action_decoder", "action_head.position_embedding"], "tune_projector=true", True),
    ("Diffusion Transformer (DiT, 32 Schichten)", ["action_head.model"], "tune_diffusion_model=true", True),
]
crow = []
for nm, keys, flag, tr in GBLK:
    crow.append(dict(Modell="GR00T N1.7 (alle GR00T-Läufe)", Block=nm.replace("\n", " "), Parameter=sum(g[k] for k in keys), Flag=flag, trainiert=tr,
                     Quelle="Safetensors-Header ~/Groot/outputs/cubestack_x1c/cubestack_x1c/checkpoint-60000; Flags experiment_cfg/conf.yaml"))
UBLK = [("Bild-Encoder (Qwen2.5-VL Vision inkl. Merger)", u["visual"]), ("Sprachmodell (Qwen2.5-VL, 28 Schichten)", u["language_model"]),
        ("LM-Head", u["lm_head"]), ("Action-Head (DiT, Flow Matching)", UF_HEAD)]
for var, frz in (("UnifoLM nur Action-Head (Aug., 1× L40S)", "freeze_modules: qwen_vl_interface"), ("UnifoLM real / mix (Sept., 4× A100)", "freeze_modules: ''")):
    for nm, p in UBLK:
        tr = (nm.startswith("Action")) or frz.endswith("''")
        crow.append(dict(Modell=var, Block=nm, Parameter=p, Flag=frz, trainiert=tr,
                         Quelle="VLM: Safetensors-Header ~/UnifoLM-VLM-Base; Action-Head 599,6 Mio. laut Doku §5.2; Flags config.yaml"))
dfc = pd.DataFrame(crow); dfc.to_csv(f"{OUT}/C13_eingefroren_trainiert.csv", index=False)
gt = dfc[(dfc.Modell.str.startswith("GR00T")) & dfc.trainiert].Parameter.sum(); gall = dfc[dfc.Modell.str.startswith("GR00T")].Parameter.sum()
print("GR00T trainierbar", gt, gall, gt / gall)

fig, axs = new_fig(1, 2, gridspec_kw=dict(width_ratios=[1.15, 1]))
FRZ, TRN = "#d9d9d9", BLUE
def box(ax, x, y, w, h, txt, col, sub):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.02", fc=col, ec="white", lw=1.5))
    ax.text(x + w / 2, y + h / 2 + 0.018, txt, ha="center", va="center", fontsize=8.6, color=TXT if col == FRZ else "white", fontweight="bold")
    ax.text(x + w / 2, y + h / 2 - 0.045, sub, ha="center", va="center", fontsize=7.8, color=TXT2 if col == FRZ else "white")
def mio(p): return f"{p/1e6:,.0f} Mio.".replace(",", ".") if p < 1e9 else f"{p/1e9:.2f}".replace(".", ",") + " Mrd."
ax = axs[0]; ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.text(0, 0.98, "GR00T N1.7 (alle 12 GR00T-Läufe gleich)", fontsize=10.5, fontweight="bold", color=TXT, va="top")
G_ = {r.Block: r.Parameter for r in dfc[dfc.Modell.str.startswith("GR00T")].itertuples()}
box(ax, 0.00, 0.62, 0.48, 0.24, "Bild-Encoder", FRZ, f"{mio(G_['Bild-Encoder (Qwen3-VL Vision)'] + G_['Vision-Sprach-Merger (VLM-Projektor)'])}\ninkl. VLM-Merger · fest")
box(ax, 0.52, 0.62, 0.48, 0.24, "Sprachmodell", FRZ, f"{mio(G_['Sprachmodell (16 Schichten im Ckpt.)'])}\n16 Schichten · fest")
box(ax, 0.00, 0.34, 1.00, 0.20, "VL-Self-Attention + Layer-Norm", TRN, f"{mio(G_['VL-Self-Attention + VLLN'])} · trainiert (tune_vlln)")
box(ax, 0.00, 0.06, 0.40, 0.20, "Projektoren", TRN, f"State/Action-Enc./Dec.\n{mio(G_['Projektoren: State-/Action-Encoder, Action-Decoder, Pos.-Embedding'])} · trainiert")
box(ax, 0.44, 0.06, 0.56, 0.20, "Diffusion-Transformer (DiT)", TRN, f"{mio(G_['Diffusion Transformer (DiT, 32 Schichten)'])} · trainiert")
ax.text(0, 0.0, f"Trainierbar: {gt:,} von {gall:,} Parametern".replace(",", ".") + f" ({100*gt/gall:.2f} %) = genau der Action-Head".replace(".", ","), fontsize=8.8, color=TXT, va="top")
ax.text(0.5, 0.585, "Backbone Cosmos-Reason2-2B (Qwen3-VL)", ha="center", fontsize=8, color=TXT2)
ax.text(0.5, 0.305, "Action-Head", ha="center", fontsize=8, color=TXT2)
ax = axs[1]; ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.text(0, 0.98, "UnifoLM-VLA", fontsize=10.5, fontweight="bold", color=TXT, va="top")
vl = u["visual"]; lm = u["language_model"] + u["lm_head"]
ax.text(0.0, 0.88, "a) nur Action-Head (Aug., 1× L40S)", fontsize=9, color=TXT)
box(ax, 0.00, 0.62, 0.30, 0.22, "Bild-Encoder", FRZ, f"{mio(vl)}\nfest")
box(ax, 0.32, 0.62, 0.36, 0.22, "Sprachmodell", FRZ, f"{mio(lm)}\nfest")
box(ax, 0.70, 0.62, 0.30, 0.22, "Action-Head", ORANGE, f"{mio(UF_HEAD)}\ntrainiert")
ax.text(0.0, 0.53, "b) real / mix (Sept., 4× A100, volles Finetuning)", fontsize=9, color=TXT)
box(ax, 0.00, 0.27, 0.30, 0.22, "Bild-Encoder", ORANGE, "LR 1e-5\ntrainiert")
box(ax, 0.32, 0.27, 0.36, 0.22, "Sprachmodell", ORANGE, "LR 1e-5\ntrainiert")
box(ax, 0.70, 0.27, 0.30, 0.22, "Action-Head", ORANGE, "LR 1e-4\ntrainiert")
tot_u = vl + lm + UF_HEAD
ax.text(0, 0.17, f"a) {100*UF_HEAD/tot_u:.1f}".replace(".", ",") + f" % trainierbar ({mio(UF_HEAD)} von {mio(tot_u)})\nb) 100 % trainierbar", fontsize=8.8, color=TXT, va="top")
axs[0].legend(handles=[Patch(color=FRZ, label="eingefroren"), Patch(color=BLUE, label="trainiert (GR00T)"), Patch(color=ORANGE, label="trainiert (UnifoLM)")],
              frameon=False, loc="lower left", bbox_to_anchor=(0.0, -0.13), fontsize=8.5, ncol=3)
finish(fig, "Was wird trainiert? Eingefrorene und trainierte Modellteile",
       "GR00T: Safetensors-Header Expert-Mix 90k + conf.yaml. UnifoLM: Header UnifoLM-VLM-Base, Action-Head lt. Doku, config.yaml",
       f"{OUT}/C13_eingefroren_trainiert.png")
