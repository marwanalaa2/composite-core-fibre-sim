import json, numpy as np, matplotlib
import os

matplotlib.use("Agg"); import matplotlib.pyplot as plt
P_peak=0.32; duty=0.25
P_avg_pump=P_peak*duty
P_avg_sig=0.001*duty
PS=[0.0001,0.001,0.01]
g0_db=6.0
rows=[]
for ps in PS:
    dep=10*np.log10(1+(P_avg_pump+P_avg_sig)/ps)
    cgm=10*np.log10((1+(P_avg_pump+P_avg_sig)/ps)/(1+P_avg_sig/ps))
    rows.append(dict(Psat_mW=ps*1e3, depletion_dB=dep, gain_left_dB=g0_db-dep, cgm_dB=cgm))
print(json.dumps(rows, indent=1))
fig,ax=plt.subplots(figsize=(3.4,2.4))
P=np.logspace(-5,-0.5,200)
for ps,c in zip(PS,["#8a6a1e","#1f4e79","#3d6b35"]):
    ax.semilogx(P*1e3, g0_db-10*np.log10(1+P/ps), color=c, lw=1.2, label="Psat = %g mW"%(ps*1e3))
ax.axhline(0, color="#9c2b1f", lw=0.9, ls=":")
ax.axvline(P_avg_pump*1e3, color="#666", lw=0.8, ls="--")
ax.set_xlabel("average power in the core (mW)"); ax.set_ylabel("net gain over 15.5 m (dB)")
ax.set_ylim(-25,7); ax.legend(frameon=False, fontsize=6.5)
fig.tight_layout(); fig.savefig("fig9_gainsat.png"); plt.close(fig)
json.dump(dict(operating=dict(P_peak_W=P_peak,duty=duty,P_avg_mW=P_avg_pump*1e3,g0_dB=g0_db),rows=rows), open("gain_sat.json","w"), indent=1)
print("figure written")
