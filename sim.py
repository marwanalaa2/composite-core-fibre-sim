#!/usr/bin/env python3
"""
Split-step Fourier simulation of a cross-phase-modulation Mach-Zehnder logic gate
in a composite-core nonlinear optical fibre.  Every number in the paper's
simulation part comes from this script.

Two coupled generalised nonlinear Schrodinger equations, one per field
(pump at 1552 nm, probe at 1550 nm), common retarded time frame:

  dA/dz = -alpha/2 A + g/2 A - i (beta2/2) d2A/dT2 - delta dA/dT
          + i gamma ( |A|^2 + 2 |B|^2 ) A

Symmetric split-step Fourier.  Gate output includes the two imperfections that
actually set the extinction ratio in a real interferometer: a 55/45 output
coupler and finite pump rejection.
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from math import erfc, sqrt

C0 = 2.99792458e8
LAM_S, LAM_P = 1550e-9, 1552e-9
N_G = 1.47
V_G = C0 / N_G
N2_SILICA = 2.6e-20
AEFF = 10e-12
MULT = 30.0

def gamma_of(mult, aeff=AEFF, lam=LAM_S):
    return 2 * np.pi * (mult * N2_SILICA) / (lam * aeff)

GAMMA = gamma_of(MULT)
ALPHA = 0.5e-3 / 4.343
BETA2 = 0.0
FWHM = 10e-12
T0 = FWHM / (2 * np.log(1 + np.sqrt(2)))
L_REF = 15.5
SPLIT = 0.55          # output coupler power split (imbalance 55/45)
LEAK_DB = -50.0       # pump rejection at the detector

def sech_pulse(t, P0, T0=T0):
    return np.sqrt(P0) / np.cosh(t / T0)

# ---------------------------------------------------------------- solver
DT = None

def propagate(a_p, a_s, L, dz, gamma=GAMMA, alpha=ALPHA, beta2=BETA2,
              gain_db=0.0, dt=None, record=False):
    n = len(a_p)
    dt = dt or DT
    nz = max(1, int(round(L / dz)))
    dz = L / nz
    g = np.log(10 ** (gain_db / 10.0)) / L if gain_db else 0.0
    w = 2 * np.pi * np.fft.fftfreq(n, dt)
    lin = np.exp(dz * (-alpha / 2 + g / 2 + 1j * (beta2 / 2) * w ** 2))
    rec = {"z": [], "Pp": [], "Ps": [], "phip": [], "phis": []}
    step = max(1, nz // 80)
    for k in range(nz):
        if record and k % step == 0:
            rec["z"].append(k * dz)
            rec["Pp"].append(float(np.max(np.abs(a_p) ** 2)))
            rec["Ps"].append(float(np.max(np.abs(a_s) ** 2)))
            rec["phip"].append(float(np.angle(a_p[n // 2])))
            rec["phis"].append(float(np.angle(a_s[n // 2])))
        a_p = a_p * np.exp(0.5j * dz * gamma * (np.abs(a_p) ** 2 + 2 * np.abs(a_s) ** 2))
        a_s = a_s * np.exp(0.5j * dz * gamma * (np.abs(a_s) ** 2 + 2 * np.abs(a_p) ** 2))
        a_p = np.fft.ifft(np.fft.fft(a_p) * lin)
        a_s = np.fft.ifft(np.fft.fft(a_s) * lin)
        a_p = a_p * np.exp(0.5j * dz * gamma * (np.abs(a_p) ** 2 + 2 * np.abs(a_s) ** 2))
        a_s = a_s * np.exp(0.5j * dz * gamma * (np.abs(a_s) ** 2 + 2 * np.abs(a_p) ** 2))
    if record:
        rec["z"].append(L)
        rec["Pp"].append(float(np.max(np.abs(a_p) ** 2)))
        rec["Ps"].append(float(np.max(np.abs(a_s) ** 2)))
        rec["phip"].append(float(np.angle(a_p[n // 2])))
        rec["phis"].append(float(np.angle(a_s[n // 2])))
    return a_p, a_s, rec

_ARM2 = {}
def arm2(a_s0, L, gamma, key, dt):
    k = (key, round(L, 6), round(gamma, 9), len(a_s0),
         round(float(np.max(np.abs(a_s0) ** 2)), 12))
    if k not in _ARM2:
        _, s2, _ = propagate(np.zeros_like(a_s0), a_s0, L, 0.10, gamma=gamma, dt=dt)
        _ARM2[k] = s2
    return _ARM2[k]

def gate_fields(a_p0, a_s0, L, dt, gamma=GAMMA, key="g"):
    """Return output fields of the two arms (arm 1 carries the pump)."""
    _, s1, _ = propagate(a_p0, a_s0, L, 0.10, gamma=gamma, dt=dt)
    s2 = arm2(a_s0, L, gamma, key, dt)
    e1 = np.sqrt(2 * SPLIT) * s1
    e2 = np.sqrt(2 * (1 - SPLIT)) * s2          # bias 0: dark at zero phase
    return e1, e2

DIRECTIVITY_DB = 35.0
def ports(e1, e2, P_pump=0.0):
    cross = np.abs(e1 - e2) ** 2 / 2
    bar = np.abs(e1 + e2) ** 2 / 2
    x = cross + bar * 10 ** (-DIRECTIVITY_DB / 10)
    b = bar + cross * 10 ** (-DIRECTIVITY_DB / 10)
    leak = P_pump * 10 ** (LEAK_DB / 10)
    return x + leak, b + leak

def analytic_xpm(P, L, gamma=GAMMA, alpha=ALPHA):
    Leff = (1 - np.exp(-alpha * L)) / alpha
    return 2 * gamma * P * Leff

out = {}
out["constants"] = dict(gamma_per_W_km=GAMMA * 1e3, n2_eff=N2_SILICA * MULT,
                        aeff_um2=AEFF * 1e12, mult=MULT, fwhm_ps=FWHM * 1e12,
                        L_ref=L_REF, split=SPLIT, leak_dB=LEAK_DB,
                        alpha_dB_per_km=0.5)

# ---------------------------------------------------------------- 1 evolution
N_T, WINDOW = 4096, 300e-12
DT = WINDOW / N_T
T = (np.arange(N_T) - N_T // 2) * DT
P_PI = np.pi / (2 * GAMMA * L_REF)
a_p = sech_pulse(T, P_PI); a_s = sech_pulse(T, 1e-3)
p_end, s_end, rec = propagate(a_p, a_s, L_REF, 0.02, dt=DT, record=True)
out["evolution"] = dict(P_pi_analytic=float(P_PI), z=rec["z"], Pp=rec["Pp"], Ps=rec["Ps"],
                        phip=rec["phip"], phis=rec["phis"])

# ---------------------------------------------------------------- 2 phase vs power
N_T, WINDOW = 2048, 200e-12
DT = WINDOW / N_T
T = (np.arange(N_T) - N_T // 2) * DT
Pp_list = np.linspace(0.02, 0.60, 25)
raw, ana_phi = [], []
for p in Pp_list:
    a_s0 = sech_pulse(T, 1e-3)
    _, s1, _ = propagate(sech_pulse(T, p), a_s0, L_REF, 0.10, dt=DT)
    s2 = arm2(a_s0, L_REF, GAMMA, "ph", DT)
    i0 = N_T // 2
    raw.append(float(np.angle(s1[i0] * np.conj(s2[i0]))))
    ana_phi.append(float(analytic_xpm(p, L_REF)))
sim_phi = list(np.abs(np.unwrap(np.array(raw))))
P_pi_sim = float(np.interp(np.pi, sim_phi, Pp_list))
out["phase_vs_power"] = dict(P=list(map(float, Pp_list)), sim=sim_phi, analytic=ana_phi)
out["P_pi_sim"] = P_pi_sim

# ---------------------------------------------------------------- 3 switching curves
def sweep(L, Ps, P_probe=1e-3):
    xs, cs, bs = [], [], []
    for p in Ps:
        a_s0 = sech_pulse(T, P_probe)
        e1, e2 = gate_fields(sech_pulse(T, p), a_s0, L, DT, key="sw")
        c, b = ports(e1, e2, p)
        xs.append(float(p)); cs.append(float(c[len(c)//2])); bs.append(float(b[len(b)//2]))
    return xs, cs, bs

curves = {}
for L in (5.0, L_REF, 31.0):
    x, c, b = sweep(L, np.linspace(0.0, 1.10, 23))
    curves[f"{L:g}"] = dict(P=x, cross=c, bar=b)
out["switching_curves"] = curves

# ---------------------------------------------------------------- 4 extinction ratio
def er_at(P, L):
    a_s0 = sech_pulse(T, 1e-3)
    e1, e2 = gate_fields(sech_pulse(T, P), a_s0, L, DT, key="er")
    c, b = ports(e1, e2, P)
    return float(10 * np.log10(c[len(c)//2] / b[len(b)//2]))

er_p = [[float(p), er_at(p, L_REF)] for p in np.linspace(0.10, 0.55, 13)]
out["er_vs_power"] = er_p
out["er_at_pi"] = er_at(P_PI, L_REF)
ps = np.linspace(0.05, 0.75, 71)
ers = np.array([er_at(p, L_REF) for p in ps])
mask = ers > 15
if mask.any():
    out["tolerance_15dB"] = dict(Pmin=float(ps[mask].min()), Pmax=float(ps[mask].max()),
                                 ratio=float(ps[mask].max() / ps[mask].min()))
else:
    out["tolerance_15dB"] = None
out["er_curve"] = [[float(a), float(b)] for a, b in zip(ps, ers)]
er_L = [[float(L), er_at(P_PI, L)] for L in sorted(set(list(np.linspace(8, 24, 33)) + [L_REF]))]
out["er_vs_length"] = er_L

# ---------------------------------------------------------------- 5 truth tables
N_TT, W_TT = 1024, 60e-12
DT = W_TT / N_TT
T = (np.arange(N_TT) - N_TT // 2) * DT
PA, PB = 1e-3, P_PI

def tt_gate(P_A, P_B):
    a_s0 = sech_pulse(T, P_A) if P_A > 0 else np.zeros(N_TT, dtype=complex)
    e1, e2 = gate_fields(sech_pulse(T, P_B) if P_B > 0 else np.zeros(N_TT, dtype=complex),
                         a_s0, L_REF, DT, key="tt")
    c, b = ports(e1, e2, P_B)
    return float(c[len(c)//2]), float(b[len(b)//2])

truth = []
for a in (0, 1):
    for b in (0, 1):
        c, r = tt_gate(PA if a else 0.0, PB if b else 0.0)
        truth.append(dict(A=a, B=b, cross_uW=c * 1e6, bar_uW=r * 1e6))
xor = []
for a in (0, 1):
    for b in (0, 1):
        r1 = tt_gate(PA if a else 0.0, PB if b else 0.0)[1]
        r2 = tt_gate(PA if b else 0.0, PB if a else 0.0)[1]
        xor.append(dict(A=a, B=b, out_uW=(r1 + r2) * 1e6))
out["truth_table"], out["xor_table"] = truth, xor
hi = max(t["cross_uW"] for t in truth if t["A"] and t["B"])
lo = max(t["cross_uW"] for t in truth if not (t["A"] and t["B"]))
out["tt_er_dB"] = float(10 * np.log10(hi / max(lo, 1e-12)))

# ---------------------------------------------------------------- 6 cascade, eye, BER
BAUD, NBITS, SPB = 25e9, 127, 32
DT = 1 / BAUD / SPB
N_B = NBITS * SPB
rng = np.random.default_rng(7)
prbs = rng.integers(0, 2, NBITS)
t_slot = np.arange(SPB) * DT - (SPB - 1) * DT / 2
shape = (1 / np.cosh(t_slot / T0)) ** 2
pump_train = np.zeros(N_B); probe_train = np.zeros(N_B)
for k, bit in enumerate(prbs):
    if bit:
        pump_train[k * SPB:(k + 1) * SPB] = P_PI
    probe_train[k * SPB:(k + 1) * SPB] = PA
pump_train *= np.tile(shape, NBITS)
probe_train *= np.tile(shape, NBITS)
LEAK_P = P_PI * 10 ** (LEAK_DB / 10)

def gate_stage(E_probe, dP=0.0, dphi=0.0, L=L_REF, gamma=GAMMA, pump_override=None):
    pt = pump_train if pump_override is None else pump_override
    a_p = np.sqrt(pt * (1 + dP)).astype(complex)
    _, s1, _ = propagate(a_p, E_probe, L, 0.10, gamma=gamma, dt=DT)
    _, s2, _ = propagate(np.zeros_like(a_p), E_probe, L, 0.10, gamma=gamma, dt=DT)
    e1 = np.sqrt(2 * SPLIT) * s1
    e2 = np.sqrt(2 * (1 - SPLIT)) * s2 * np.exp(1j * dphi)
    c = 10 ** (-DIRECTIVITY_DB / 20)
    return (e1 - e2) / np.sqrt(2) + c * (e1 + e2) / np.sqrt(2)

def receiver(p, rng):
    B = 0.7 * BAUD
    q = 1.602176634e-19
    s_shot = np.sqrt(2 * q * np.abs(p) * B)
    n = rng.normal(0, 1, len(p)) * np.sqrt(s_shot ** 2 + (2e-6) ** 2)
    i_n = p + n
    return i_n[SPB // 2::SPB][:NBITS]

def qber(samp, bits):
    m1, m0 = samp[bits == 1].mean(), samp[bits == 0].mean()
    s1, s0 = samp[bits == 1].std(), samp[bits == 0].std()
    if m1 <= m0 or s1 <= 0 or s0 <= 0:
        return float("nan"), 0.5
    Q = (m1 - m0) / (s1 + s0)
    return float(Q), float(0.5 * erfc(Q / sqrt(2)))

E0 = np.sqrt(probe_train).astype(complex)
pump_ctrl = pump_train + P_PI * 10 ** (-12 / 10)   # control with 12 dB extinction
E_one = gate_stage(E0, 0.0, 0.0)
p_one = np.abs(E_one) ** 2 + LEAK_P
s_b2b = receiver(p_one, np.random.default_rng(5))
Q0, ber0 = qber(s_b2b, prbs)
out["back_to_back"] = dict(Q=Q0, BER=ber0)

stage_n = [1, 2, 4, 8, 12, 20, 40]
cascade, eyes = [], {}
NF_DB, LOSS_DB = 5.0, 3.0
G = 10 ** (LOSS_DB / 10)
P_ase = 10 ** (NF_DB / 10) * 6.626e-34 * C0 / LAM_S * (G - 1) * 12.5e9
rng_c = np.random.default_rng(23)
E = E_one.copy()
for nstage in range(1, max(stage_n) + 1):
    dP = rng_c.normal(0, 0.03)
    dphi = rng_c.normal(0, 0.02)
    E = gate_stage(E, dP, dphi)
    E = E + (rng_c.normal(0, 1, N_B) + 1j * rng_c.normal(0, 1, N_B)) * np.sqrt(P_ase / 4)
    if nstage in stage_n:
        p = np.abs(E) ** 2 + LEAK_P
        samp = receiver(p, np.random.default_rng(300 + nstage))
        Q, ber = qber(samp, prbs)
        s_all = p[SPB // 2::SPB][:NBITS]
        cascade.append(dict(stages=nstage, Q=Q, BER=ber,
                            ER_dB=float(10 * np.log10(s_all[prbs == 1].mean() /
                                                      s_all[prbs == 0].mean()))))
        eyes[nstage] = p.copy()
out["cascade"] = cascade

# output extinction ratio against the control's extinction ratio
ctrl = []
for er_ctrl in (10, 15, 20, 25, 30, 35, 40):
    Poff = P_PI * 10 ** (-er_ctrl / 10)
    a_s0 = sech_pulse(T, 1e-3)
    e1on, e2 = gate_fields(sech_pulse(T, P_PI), a_s0, L_REF, DT, key="er")
    e1off, _ = gate_fields(sech_pulse(T, Poff), a_s0, L_REF, DT, key="er")
    con, bon = ports(e1on, e2, P_PI)
    coff, boff = ports(e1off, e2, Poff)
    ctrl.append(dict(er_ctrl=er_ctrl,
                     er_out=float(10 * np.log10(con[len(con)//2] / coff[len(coff)//2]))))
out["control_er"] = ctrl

# BER against optical signal-to-noise ratio at the receiver
osnr_curve = []
base = np.abs(E_one) ** 2 + LEAK_P
for osnr_db in (10, 13, 16, 19, 22, 25, 28, 31):
    Psig = base[SPB // 2::SPB][:NBITS][prbs == 1].mean()
    Pn = Psig / 10 ** (osnr_db / 10)
    rng_n = np.random.default_rng(41)
    p = base + np.abs(rng_n.normal(0, np.sqrt(Pn / 2), N_B) +
                      1j * rng_n.normal(0, np.sqrt(Pn / 2), N_B)) ** 2
    samp = receiver(p, np.random.default_rng(43))
    Q, ber = qber(samp, prbs)
    osnr_curve.append(dict(osnr_dB=osnr_db, Q=Q, BER=ber))
out["osnr_curve"] = osnr_curve
out["cascade_params"] = dict(NF_dB=NF_DB, loss_dB=LOSS_DB, dP_sigma=0.03,
                             dphi_sigma=0.02, P_ase_nW=float(P_ase * 1e9))
out["prbs"] = prbs.tolist()

# bias-error tolerance: one gate, error applied to the arm phase
bias_curve = []
for dphi in np.linspace(0.0, 0.8, 17):
    a_s0 = sech_pulse(T, 1e-3)
    _, s1, _ = propagate(sech_pulse(T, P_PI), a_s0, L_REF, 0.10, dt=DT)
    s2 = arm2(a_s0, L_REF, GAMMA, "er", DT)
    e1 = np.sqrt(2 * SPLIT) * s1
    e2 = np.sqrt(2 * (1 - SPLIT)) * s2 * np.exp(1j * dphi)
    cr = np.abs(e1 - e2) ** 2 / 2; br = np.abs(e1 + e2) ** 2 / 2
    c = cr + br * 10 ** (-DIRECTIVITY_DB / 10) + LEAK_P
    b = br + cr * 10 ** (-DIRECTIVITY_DB / 10) + LEAK_P
    bias_curve.append([float(dphi), float(10 * np.log10(c[len(c)//2] / b[len(b)//2]))])
out["bias_curve"] = bias_curve

# ---------------------------------------------------------------- 7 design sensitivity
sens = []
for m in (1, 3, 10, 30, 100, 300):
    g = gamma_of(m)
    Lpi = np.pi / (2 * g * 0.32)
    sens.append(dict(mult=m, gamma_per_W_km=float(g * 1e3),
                     PL_pi=float(np.pi / (2 * g)), L_at_032W=float(Lpi),
                     transit_ns=float(Lpi / V_G * 1e9),
                     loop_rate_MHz=float(V_G / (2 * Lpi) / 1e6)))
out["sensitivity"] = sens
out["switching_energy_pJ"] = float(P_pi_sim * FWHM * 1e12)

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                     "axes.linewidth": 0.7, "axes.edgecolor": "#444",
                     "axes.grid": True, "grid.color": "#e8e2d2", "grid.linewidth": 0.5,
                     "figure.dpi": 230, "savefig.bbox": "tight"})
GOLD, BLUE, RED, GREEN = "#8a6a1e", "#1f4e79", "#9c2b1f", "#3d6b35"

z = np.array(rec["z"]) * 1e3
fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.35))
ax[0].plot(z, np.array(rec["Pp"]) / rec["Pp"][0], color=BLUE, lw=1.2, label="pump")
ax[0].plot(z, np.array(rec["Ps"]) / rec["Ps"][0], color=GOLD, lw=1.2, label="probe")
ax[0].set_xlabel("distance along the arm (mm)"); ax[0].set_ylabel("peak power (normalised)")
ax[0].set_ylim(0.9, 1.02); ax[0].legend(frameon=False, fontsize=7)
ph1 = np.unwrap(np.array(rec["phis"])); ph1 -= ph1[0]
ph2 = np.unwrap(np.array(rec["phip"])); ph2 -= ph2[0]
ax[1].plot(z, ph2, color=BLUE, lw=1.2, label="pump (SPM)")
ax[1].plot(z, ph1, color=GOLD, lw=1.2, label="probe, with pump")
ax[1].plot(z, ph1 * 0, color=GREEN, lw=0.9, ls="--", label="probe, no pump")
ax[1].axhline(np.pi, ls=":", color=RED, lw=0.9)
ax[1].text(0.4, np.pi + 0.12, "π", color=RED)
ax[1].set_xlabel("distance along the arm (mm)"); ax[1].set_ylabel("phase (rad)")
ax[1].legend(frameon=False, fontsize=7, loc="upper left")
fig.tight_layout(); fig.savefig("fig1_evolution.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.3, 2.4))
ax.plot(Pp_list, ana_phi, color=GOLD, lw=1.2, label="2γPL$_{eff}$")
ax.plot(Pp_list, sim_phi, "o", ms=3.0, color=BLUE, label="split-step")
ax.axhline(np.pi, ls=":", color=RED, lw=0.9); ax.axvline(P_pi_sim, ls=":", color=RED, lw=0.9)
ax.set_xlabel("pump peak power (W)"); ax.set_ylabel("cross-phase shift (rad)")
ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig("fig2_phase.png"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.35))
for i, (L, d) in enumerate(curves.items()):
    ax[0].plot(d["P"], np.array(d["cross"]) * 1e3, color=[GOLD, BLUE, GREEN][i], lw=1.2,
               label=f"L = {L} m")
ax[0].set_xlabel("pump peak power (W)"); ax[0].set_ylabel("cross port (mW)")
ax[0].legend(frameon=False, fontsize=7)
d = curves[f"{L_REF:g}"]
ax[1].plot(d["P"], np.array(d["cross"]) * 1e3, color=BLUE, lw=1.2, label="cross: A·B")
ax[1].plot(d["P"], np.array(d["bar"]) * 1e3, color=GOLD, lw=1.2, label="bar: A·B̄")
ax[1].axvline(P_pi_sim, ls=":", color=RED, lw=0.9)
ax[1].set_xlabel("pump peak power (W)"); ax[1].set_ylabel("output (mW)")
ax[1].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig("fig3_switching.png"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.35))
e = np.array(er_p)
ax[0].plot(e[:, 0], e[:, 1], "o-", color=BLUE, lw=1.1, ms=3)
ax[0].axhline(15, ls=":", color=RED, lw=0.9)
ax[0].axvline(P_pi_sim, ls=":", color=GOLD, lw=0.9)
ax[0].set_xlabel("pump peak power (W)"); ax[0].set_ylabel("extinction ratio (dB)")
el = np.array(er_L)
ax[1].plot(el[:, 0], el[:, 1], color=GOLD, lw=1.2)
ax[1].axhline(15, ls=":", color=RED, lw=0.9)
ax[1].set_xlabel("arm length at fixed pump power 0.32 W (m)")
ax[1].set_ylabel("extinction ratio (dB)")
fig.tight_layout(); fig.savefig("fig4_er.png"); plt.close(fig)

# second chain: control extinction ratio limited to 12 dB
E = E_one.copy()
eyes_c = {}
for nstage in range(1, 41):
    E = gate_stage(E, 0.0, 0.0, pump_override=pump_ctrl)
    E = E + (rng_c.normal(0, 1, N_B) + 1j * rng_c.normal(0, 1, N_B)) * np.sqrt(P_ase / 4)
    if nstage in (1, 12, 40):
        p = np.abs(E) ** 2 + LEAK_P
        samp = receiver(p, np.random.default_rng(500 + nstage))
        Q, ber = qber(samp, prbs)
        eyes_c[nstage] = (p.copy(), Q)
out["control12_eyes"] = {k: dict(Q=v[1]) for k, v in eyes_c.items()}

fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.95), sharey=True)
cases = [("back to back", p_one), ("1 gate, control 12 dB", eyes_c[1][0]),
         ("12 gates, control 12 dB", eyes_c[12][0]), ("40 gates, control 12 dB", eyes_c[40][0])]
for axx, (name, arr) in zip(axs, cases):
    if arr is None:
        continue
    norm = arr / np.max(arr)
    for k in range(2, NBITS - 2):
        seg = norm[(k - 1) * SPB:(k + 1) * SPB]
        axx.plot(np.arange(len(seg)) / SPB, seg, color=BLUE, lw=0.3, alpha=0.3)
    axx.set_title(name, fontsize=7.2, color="#333")
    axx.set_xlabel("bit periods"); axx.set_xticks([0, 1, 2]); axx.set_xticklabels(["−1", "0", "+1"])
axs[0].set_ylabel("norm. photocurrent")
fig.tight_layout(); fig.savefig("fig5_eye.png"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.35))
ax[0].semilogx([c["stages"] for c in cascade], [c["Q"] for c in cascade], "o-",
               color=BLUE, ms=3, lw=1.1)
ax[0].set_xlabel("gates in cascade"); ax[0].set_ylabel("Q factor at the decision point")
ax[1].plot([c["er_ctrl"] for c in ctrl], [c["er_out"] for c in ctrl], "o-",
           color=GOLD, ms=3, lw=1.1, label="simulation")
ax[1].plot([10, 40], [16, 46], "--", color=RED, lw=0.9, label="ER$_{out}$ = ER$_{ctrl}$ + 6 dB")
ax[1].set_xlabel("control extinction ratio (dB)"); ax[1].set_ylabel("gate extinction ratio (dB)")
ax[1].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig("fig6_cascade.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.3, 2.4))
ax.semilogy([o["osnr_dB"] for o in osnr_curve], [max(o["BER"], 1e-14) for o in osnr_curve],
            "o-", color=RED, ms=3, lw=1.1)
ax.axhline(1e-9, ls=":", color="#666", lw=0.9)
ax.set_xlabel("OSNR in the signal band (dB)"); ax.set_ylabel("BER from Q")
fig.tight_layout(); fig.savefig("fig8_osnr.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.3, 2.4))
ms = np.logspace(0, 2.6, 80)
ax.loglog(ms, np.pi / (2 * gamma_of(ms) * 0.32), color=GOLD, lw=1.4)
for s in sens:
    ax.plot(s["mult"], s["L_at_032W"], "o", ms=3.2, color=BLUE)
ax.set_xlabel("nonlinear index enhancement over silica")
ax.set_ylabel("arm length for π at 0.32 W (m)")
fig.tight_layout(); fig.savefig("fig7_design.png"); plt.close(fig)

with open("sim_results.json", "w") as f:
    json.dump(out, f, indent=1, default=float)

print(json.dumps({k: out[k] for k in ["constants", "P_pi_sim", "er_at_pi", "tolerance_15dB",
                                      "switching_energy_pJ", "back_to_back", "cascade",
                                      "sensitivity", "tt_er_dB"]}, indent=1, default=float))
print("truth:", json.dumps(out["truth_table"], default=float))
print("xor:", json.dumps(out["xor_table"], default=float))
print("phase check:", [(round(a, 3), round(b, 3)) for a, b in zip(Pp_list, sim_phi)][:6])
print("analytic:", [round(a, 3) for a in ana_phi][:6])
