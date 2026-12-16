import json, numpy as np, matplotlib
import sys as _sys, os as _os2; _sys.path.insert(0, _os2.path.dirname(_os2.path.abspath(__file__)))
from belege_style import REPO, BELEGE, HOME, GROOT_OUTPUTS, UNIFOLM_OUTPUTS, DATA_ROOT, WORK_LOGS, ext  # noqa: E402
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
OUT=REPO + "/Dokumentation/Praesentation/plots"
G=GROOT_OUTPUTS; S=WORK_LOGS + "/hf_mix/tensorboard"
BLUE,ORANGE,TXT,TXT2="#257de0","#f47230","#191919","#666666"
plt.rcParams.update({"font.size":11,"axes.edgecolor":"#bbbbbb","axes.labelcolor":TXT,"xtick.color":TXT2,"ytick.color":TXT2,"axes.spines.top":False,"axes.spines.right":False})
def ema(y,a):
    o=np.empty(len(y)); m=y[0]
    for i,v in enumerate(y): m=a*m+(1-a)*v; o[i]=m
    return o
def gr(path):
    lh=json.load(open(path))["log_history"]; t=[x for x in lh if "loss" in x]
    return np.array([x["step"] for x in t]),np.array([x["loss"] for x in t])
def plot(x,y,title,sub,fn,alpha,color=BLUE,label="Trainings-Loss",extra=None,xfmt=1000):
    fig,ax=plt.subplots(figsize=(10,5.2),dpi=150)
    ax.plot(x/xfmt,y,color=color,alpha=0.2,lw=1,label="roh")
    ys=ema(y,alpha); ax.plot(x/xfmt,ys,color=color,lw=2,label="geglättet (EMA)")
    ax.set_yscale("log"); ax.grid(True,which="major",color="#eeeeee",lw=0.8); ax.set_axisbelow(True)
    ax.set_xlabel("Trainingsschritt (Tausend)"); ax.set_ylabel(label+" (log. Skala)")
    fig.text(0.125,0.945,title,color=TXT,fontsize=13,fontweight="bold"); fig.text(0.125,0.9,sub,color=TXT2,fontsize=9.5)
    ax.annotate(f"Ende: {ys[-1]:.4f} (geglättet)",xy=(x[-1]/xfmt,ys[-1]),xytext=(-10,18),textcoords="offset points",ha="right",color=TXT,fontsize=9.5)
    if extra: extra(ax)
    ax.legend(frameon=False,loc="upper right"); fig.subplots_adjust(top=0.85); fig.savefig(f"{OUT}/{fn}"); plt.close(fig); print(fn,len(x),y[-1],ys[-1])
x,y=gr(f"{G}/megamix_full/checkpoint-324000/trainer_state.json")
plot(x,y,"GR00T N1.7 Megamix – Trainings-Loss","3168 Episoden (13 Unitree-G1-Dex3-Datensätze + 16 Synth), 324k Schritte, Batch 8, LR 1e-4, 1× L40S, ~38 h","loss_megamix_groot_n17.png",0.995)
x,y=gr(f"{G}/cubestack_x1/cubestack_x1/checkpoint-30000/trainer_state.json")
plot(x,y,"GR00T N1.7 Run X1 (Expert-Demos + Realdaten) – Trainings-Loss","lerobot_cubestack_x1: 541 Expert- + 50 Real-Episoden (334.633 Frames), 30k Schritte, Batch 8, LR 1e-4, 1× L40S, 3,5 h","loss_x1_groot_n17.png",0.98)
ea=EventAccumulator(S,size_guidance={"scalars":0}); ea.Reload()
d=ea.Scalars("action_dit_loss"); x=np.array([e.step for e in d]); y=np.array([e.value for e in d])
m=ea.Scalars("mse_score"); mx=np.array([e.step for e in m]); my=np.array([e.value for e in m])
plot(x,y,"UnifoLM-VLA Mix (Real + Synth) – Trainings-Loss","action_dit_loss; 301 Real- + 16 Synth-Episoden, Gewichtung 3:1, 30k Schritte, globale Batch 24, LR 4e-5, 4× A100-80GB (KISSKI)","loss_unifolm_vla_mix.png",0.9,label="Action-DiT-Loss")
plot(mx,my,"UnifoLM-VLA Mix – MSE-Score (Trainingsmetrik)","mse_score alle 500 Schritte; Ende 0,0010 bei Schritt 30.000","mse_score_unifolm_vla_mix.png",0.6,color=BLUE,label="MSE-Score")
# Vergleich GR00T CubeStack-Läufe
fig,ax=plt.subplots(figsize=(10,5.2),dpi=150)
runs=[("Run 0 (Cotrain 16 Synth + 50 Real)",f"{G}/cubestack_cotrain_handcmd_30hz/cubestack_cotrain_handcmd_30hz/checkpoint-6000/trainer_state.json",ORANGE),
      ("Run X1 (541 Expert + 50 Real)",f"{G}/cubestack_x1/cubestack_x1/checkpoint-30000/trainer_state.json",BLUE)]
for lab,p,c in runs:
    x,y=gr(p); ys=ema(y,0.97); ax.plot(x/1000,y,color=c,alpha=0.15,lw=1); ax.plot(x/1000,ys,color=c,lw=2,label=lab)
    ax.annotate(f"{ys[-1]:.3f}",xy=(x[-1]/1000,ys[-1]),xytext=(4,0),textcoords="offset points",va="center",color=TXT,fontsize=9.5)
ax.set_yscale("log"); ax.grid(True,color="#eeeeee"); ax.set_axisbelow(True)
ax.set_xlabel("Trainingsschritt (Tausend)"); ax.set_ylabel("Trainings-Loss (log. Skala)")
fig.text(0.125,0.945,"GR00T N1.7 CubeStack: Run 0 vs. Run X1",fontsize=13,fontweight="bold",color=TXT)
fig.text(0.125,0.9,"Batch 8, LR 1e-4; dünn = roh, kräftig = EMA-geglättet. Loss-Werte über verschiedene Datensätze nur eingeschränkt vergleichbar.",color=TXT2,fontsize=9.5)
ax.legend(frameon=False); fig.subplots_adjust(top=0.85); fig.savefig(f"{OUT}/loss_run0_vs_x1_groot_n17.png"); print("cmp ok")
