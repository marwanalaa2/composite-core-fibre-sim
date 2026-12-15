"""LP01 mode solver for a step-index composite-core fibre, and its dispersion."""
import numpy as np, json, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.special import jv, kv
from scipy.optimize import brentq
import os


C0=2.99792458e8
def n_silica(lam_um):
    l2=lam_um**2
    return np.sqrt(1+0.6961663*l2/(l2-0.0684043**2)+0.4079426*l2/(l2-0.1162414**2)+0.8974794*l2/(l2-9.896161**2))

def neff_lp01(lam_um, a_um, dn):
    nc=n_silica(lam_um)+dn; ncl=n_silica(lam_um)
    k0=2*np.pi/lam_um
    V=a_um*k0*np.sqrt(nc**2-ncl**2)
    if V<=2.4048: return None
    def f(u):
        w=np.sqrt(V**2-u**2)
        return u*jv(1,u)/jv(0,u)-w*kv(1,w)/kv(0,w)
    lo,hi=1e-6,min(V-1e-6,2.4048-1e-6) if V<2.4049 else 1e-6
    us=np.linspace(1e-4,V-1e-4,4000)
    vals=[f(u) for u in us]
    root=None
    for i in range(len(us)-1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i+1]) and vals[i]*vals[i+1]<0:
            root=brentq(f,us[i],us[i+1]); break
    if root is None: return None
    u=root; w=np.sqrt(V**2-u**2)
    neff=np.sqrt(nc**2-(u/(a_um*k0))**2)
    # Marcuse mode field radius
    wm=a_um*(0.65+1.619*V**-1.5+2.879*V**-6)
    return neff, np.pi*wm**2, V

def beta2(lam_um,a_um,dn):
    ls=np.linspace(lam_um*0.93,lam_um*1.07,61)
    ns=[]
    for l in ls:
        r=neff_lp01(l,a_um,dn)
        if r is None: return None
        ns.append(r[0])
    ns=np.array(ns)
    d2=np.gradient(np.gradient(ns,ls),ls)
    i=len(ls)//2
    lam_m=ls[i]*1e-6
    return -(lam_m**3/(2*np.pi*C0**2))*d2[i]   # s^2/m

rows=[]
for dn in (0.02,0.05,0.15,0.29):
    for a in np.linspace(0.4,4.0,37):
        r=neff_lp01(1.55,a,dn)
        if r is None: continue
        b2=beta2(1.55,a,dn)
        if b2 is None: continue
        rows.append(dict(dn=dn,a_um=float(a),aeff_um2=float(r[1]),b2_ps2_per_km=float(b2*1e27)))
json.dump(rows,open("mode_results.json","w"),indent=1)

# which (dn,a) give Aeff closest to 10 um^2, and what is beta2 there?
print(f"{'dn':>6} {'a(um)':>6} {'Aeff':>8} {'beta2(ps^2/km)':>16}")
for dn in (0.02,0.05,0.15,0.29):
    sub=[r for r in rows if r["dn"]==dn]
    if not sub: continue
    best=min(sub,key=lambda r:abs(r["aeff_um2"]-10))
    print(f"{dn:6.2f} {best['a_um']:6.2f} {best['aeff_um2']:8.2f} {best['b2_ps2_per_km']:16.1f}")
# zero-dispersion reachability
print("\nzero-dispersion radius and Aeff at 1550 nm:")
for dn in (0.02,0.05,0.15,0.29):
    sub=[r for r in rows if r["dn"]==dn]
    z=[r for r in sub if abs(r["b2_ps2_per_km"])<12]
    if z:
        b=min(z,key=lambda r:abs(r["b2_ps2_per_km"]))
        print(f"  dn={dn:4.2f}: a={b['a_um']:.2f} um, Aeff={b['aeff_um2']:.2f} um^2, beta2={b['b2_ps2_per_km']:.1f}")
    else:
        print(f"  dn={dn:4.2f}: no zero crossing in the radius range")
