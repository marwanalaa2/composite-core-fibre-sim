import numpy as np, json, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.special import jv, kv
from scipy.optimize import brentq
C0=2.99792458e8
def n_silica(l):
    l2=l**2
    return np.sqrt(1+0.6961663*l2/(l2-0.0684043**2)+0.4079426*l2/(l2-0.1162414**2)+0.8974794*l2/(l2-9.896161**2))
def neff(l,a,dn):
    nc=n_silica(l)+dn; ncl=n_silica(l); k0=2*np.pi/l
    V=a*k0*np.sqrt(nc**2-ncl**2)
    if V<=2.4048: return None
    def f(u):
        w=np.sqrt(V**2-u**2); return u*jv(1,u)/jv(0,u)-w*kv(1,w)/kv(0,w)
    us=np.linspace(1e-4,V-1e-4,3000); vals=np.array([f(u) for u in us]); root=None
    for i in range(len(us)-1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i+1]) and vals[i]*vals[i+1]<0:
            root=brentq(f,us[i],us[i+1]); break
    if root is None: return None
    wm=a*(0.65+1.619*V**-1.5+2.879*V**-6)
    return np.sqrt(nc**2-(root/(a*k0))**2), np.pi*wm**2
def b2(l,a,dn):
    ls=np.linspace(l*0.90,l*1.10,41); ns=[]
    for x in ls:
        r=neff(x,a,dn)
        if r is None: return None
        ns.append(r[0])
    ns=np.array(ns); d2=np.gradient(np.gradient(ns,ls),ls); i=len(ls)//2
    return -( (ls[i]*1e-6)**3/(2*np.pi*C0**2) )*d2[i]*1e27
fig,ax=plt.subplots(1,2,figsize=(6.9,2.4))
cfgs=[(0.05,1.70),(0.15,1.00),(0.29,0.70),(0.02,2.70)]
cols=["#1f4e79","#8a6a1e","#3d6b35","#9c2b1f"]
for (dn,a),c in zip(cfgs,cols):
    ls=np.linspace(1.45,1.68,45); ys=[b2(x,a,dn) for x in ls]
    ax[0].plot(ls*1e3,ys,color=c,lw=1.3,label=f"\u0394n={dn}, a={a} \u00b5m")
ax[0].axhline(0,color="#666",lw=0.8,ls=":")
ax[0].axvline(1550,color="#666",lw=0.8,ls="--")
ax[0].set_xlabel("wavelength (nm)"); ax[0].set_ylabel("\u03b2\u2082 (ps\u00b2/km)")
ax[0].set_ylim(-200,120); ax[0].legend(frameon=False,fontsize=6.2)
rs=np.linspace(0.4,4.0,25)
for dn,c in zip((0.02,0.05,0.15,0.29),cols):
    ys=[ (neff(1.55,r,dn)[1] if neff(1.55,r,dn) else np.nan) for r in rs]
    ax[1].semilogy(rs,ys,color=c,lw=1.3,label=f"\u0394n={dn}")
ax[1].axhline(10,color="#666",lw=0.8,ls=":")
ax[1].set_xlabel("core radius (\u00b5m)"); ax[1].set_ylabel("A$_{eff}$ at 1550 nm (\u00b5m\u00b2)")
ax[1].legend(frameon=False,fontsize=6.2)
fig.tight_layout(); fig.savefig("fig10_dispersion.png"); plt.close(fig)
print("fig10 written")
