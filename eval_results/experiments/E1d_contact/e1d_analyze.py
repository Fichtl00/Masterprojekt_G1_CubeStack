import os, numpy as np, sys, json
from scipy.spatial.transform import Rotation as Rot
H=0.02  # halbe Kantenlaenge
def analyze(path, label):
    d=np.load(path,allow_pickle=True)
    ph=d['phase']; names=[n.replace('right_hand_','').replace('_link','') for n in d['link_names']]
    F=np.linalg.norm(d['force'],axis=-1)  # (T,L,2)
    Fr=np.linalg.norm(d['fric'],axis=-1)
    cube=d['cube']; q=d['cube_quat']  # wxyz
    out={}
    i_close=np.where(ph=='close')[0][-1]; i_lift=np.where(ph=='lift')[0][0]
    for tag,t in [('Ende Schliessen',i_close),('Hub +0.5s',i_lift+25),('Haltephase Mitte',np.where(ph=='hold')[0][50])]:
        r=Rot.from_quat([q[t,1],q[t,2],q[t,3],q[t,0]])
        rows=[]
        for l,n in enumerate(names):
            fc,ft=F[t,l,0],F[t,l,1]
            if fc<0.01 and ft<0.01: continue
            cp=d['cpos'][t,l,0]
            loc=r.inv().apply(cp-cube[t]) if fc>0.01 and np.all(np.isfinite(cp)) else None
            face=None
            if loc is not None:
                k=np.argmax(np.abs(loc)/H); face=('+' if loc[k]>0 else '-')+'xyz'[k]
            rows.append(dict(link=n,F_cube=round(float(fc),2),Fric_cube=round(float(Fr[t,l,0]),2),F_table=round(float(ft),2),
                             face=face,z_rel_cm=None if loc is None else round(float(loc[2]*100),2),
                             pos_cube_cm=None if loc is None else np.round(loc*100,2).tolist(),
                             normal_dir=None if fc<0.01 else np.round(d['force'][t,l,0]/fc,2).tolist()))
        out[tag]=dict(t_s=round(t/50,2),cube_dz_cm=round(float((cube[t,2]-cube[0,2])*100),2),contacts=rows)
    # Tischkontakt waehrend Absenken/Schliessen
    m=(ph=='descend')|(ph=='close')
    tab=F[m][:,:,1].max(0); out['max_Tischkraft_Absenken_Schliessen_N']={names[l]:round(float(tab[l]),2) for l in np.argsort(-tab)[:4] if tab[l]>0.01}
    cub=F[m][:,:,0].max(0); out['max_Wuerfelkraft_Absenken_Schliessen_N']={names[l]:round(float(cub[l]),2) for l in np.argsort(-cub)[:5] if cub[l]>0.01}
    # erster Kontakt beim Absenken
    md=np.where(ph=='descend')[0]
    first=[(names[l],round((t-md[0])/50,2)) for t in md for l in range(len(names)) if F[t,l,0]>0.01 or F[t,l,1]>0.01][:3]
    out['erste_Kontakte_Absenken(link,s)']=first
    print('=====',label); print(json.dumps(out,indent=1,ensure_ascii=False))
for lab in sys.argv[1:]:
    analyze(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', lab, 'logs', 'trial_000.npz'),lab)
