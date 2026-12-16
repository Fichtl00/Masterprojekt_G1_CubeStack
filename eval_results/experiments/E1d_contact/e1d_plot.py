import os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as Rot
from itertools import product
R=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..') + '/'
fig=plt.figure(figsize=(14,12))
k=1
for lab,phys in [('E1d_contact_A','Physik A (μ 3,0, 0,05 kg)'),('E1d_contact_B','Physik B (μ 1,0, 0,1 kg)')]:
    d=np.load(R+lab+'/logs/trial_000.npz',allow_pickle=True); ph=d['phase']
    names=[n.replace('right_hand_','').replace('_link','') for n in d['link_names']]
    i_close=np.where(ph=='close')[0][-1]; i_lift=np.where(ph=='lift')[0][0]+25
    for t,tag in [(i_close,'Ende Schließen'),(i_lift,'0,5 s nach Hubbeginn')]:
        ax=fig.add_subplot(2,2,k,projection='3d'); k+=1
        c=d['cube'][t]; q=d['cube_quat'][t]; r=Rot.from_quat([q[1],q[2],q[3],q[0]])
        V=np.array(list(product([-.02,.02],repeat=3)))
        W=r.apply(V)+c
        for a,b in [(a,b) for a in range(8) for b in range(a+1,8) if np.sum(V[a]!=V[b])==1]:
            ax.plot(*zip(W[a],W[b]),color='red',lw=1.5)
        P=d['link_pos'][t]
        for i,n in enumerate(names):
            ax.scatter(*P[i],color='k',s=15); ax.text(*P[i],n,fontsize=7)
        # Ketten
        for chain in [['palm','thumb_0','thumb_1','thumb_2'],['palm','index_0','index_1'],['palm','middle_0','middle_1']]:
            ids=[names.index(n) for n in chain if n in names]; ax.plot(*P[ids].T,color='gray')
        F=d['force'][t]
        for i,n in enumerate(names):
            for j,col in [(0,'blue'),(1,'green')]:
                f=F[i,j]; fn=np.linalg.norm(f)
                if fn>0.5:
                    cp=d['cpos'][t,i,j] if np.all(np.isfinite(d['cpos'][t,i,j])) else P[i]
                    ax.quiver(*cp,*(f/fn*0.02),color=col); ax.text(*(cp+f/fn*0.022),f'{fn:.0f} N',color=col,fontsize=7)
        ax.plot([c[0]-.06,c[0]+.06],[c[1],c[1]],[c[2]-.02]*2,color='green',lw=0.8,ls='--')
        ax.set_title(f'{phys}\n{tag} (t={t/50:.2f} s, Würfel Δz {100*(c[2]-d["cube"][0,2]):.1f} cm)',fontsize=9)
        m=c; ax.set_xlim(m[0]-.07,m[0]+.07); ax.set_ylim(m[1]-.07,m[1]+.07); ax.set_zlim(m[2]-.03,m[2]+.11)
        ax.set_xlabel('x'); ax.set_ylabel('y'); ax.set_zlabel('z'); ax.view_init(18,-60)
fig.suptitle('E1.1 Kontaktdiagnose rechte Hand / roter Würfel. Blau: Kraft auf das Glied vom Würfel, grün: vom Tisch',fontsize=10)
plt.tight_layout(); plt.savefig(R+'E1d_contact/E1d_contact_plot.png',dpi=110)
