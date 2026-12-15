"""Figures for Paper 1 from reservoir_results.json."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

d = json.load(open("reservoir_results.json"))
BLUE, GOLD, GREEN, RED = "#1f4e79", "#8a6a1e", "#3d6b35", "#9c2b1f"

# --- Figure 1: the operating point
bs = d["beta_sweep"]
beta = [r["beta"] for r in bs]
fig, ax = plt.subplots(1, 2, figsize=(6.9, 2.6))
ax[0].plot(beta, [r["narma"] for r in bs], "o-", color=BLUE, ms=4, label="no converter")
ax[0].plot(beta, [r["narma_6bit"] for r in bs], "s--", color=GOLD, ms=3.5, label="6-bit converter, per-node AGC")
ax[0].axvline(1.25, color="#666", lw=0.8, ls=":")
ax[0].set_xlabel("feedback gain beta"); ax[0].set_ylabel("NARMA-10 NMSE")
ax[0].set_ylim(0, 1.1); ax[0].legend(frameon=False, fontsize=6.4); ax[0].grid(alpha=.3)
ax[0].annotate("adopted\nbeta = 1.25", xy=(1.25, 0.05), xytext=(1.45, 0.35), fontsize=6,
               arrowprops=dict(arrowstyle="-", lw=0.6, color="#666"))
ax2 = ax[1]
ax2.semilogy(beta, [max(r["state_sd"], 1e-3) for r in bs], "o-", color=GREEN, ms=4)
ax2.axvline(1.25, color="#666", lw=0.8, ls=":")
ax2.set_xlabel("feedback gain beta"); ax2.set_ylabel("state spread (s.d. of x)")
ax2.grid(alpha=.3)
ax2.text(0.98, 0.02, "states occupy this fraction\nof the readout range", fontsize=6)
fig.tight_layout(); fig.savefig("fig/fig13_reservoir_beta.png", dpi=230); plt.close(fig)

# --- Figure 2: converter depth
fig, ax = plt.subplots(figsize=(4.6, 2.9))
for mode, st, lab, c in (("agc", "o-", "per-node AGC", BLUE), ("fixed", "s--", "fixed range", GOLD)):
    rows = [r for r in d["adc"] if r["mode"] == mode]
    ax.semilogx([r["bits"] for r in rows], [r["narma"] for r in rows], st, color=c, ms=4, label=lab)
none = [r for r in d["adc"] if r["mode"] == "none"][0]
ax.axhline(none["narma"], color="#666", lw=0.9, ls=":", label="no converter")
ax.set_xlabel("converter bits"); ax.set_ylabel("NARMA-10 NMSE")
ax.set_xticks([4, 5, 6, 7, 8, 10, 12]); ax.set_xticklabels(["4", "5", "6", "7", "8", "10", "12"])
ax.legend(frameon=False, fontsize=6.6); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("fig/fig14_reservoir_adc.png", dpi=230); plt.close(fig)

# --- Figure 3: colour of the noise
fig, ax = plt.subplots(figsize=(4.6, 2.9))
for colour, c, lab in (("white", BLUE, "white"), ("pink", RED, "1/f (pink)"), ("drift", GREEN, "drift")):
    rows = [r for r in d["noise"] if r["colour"] == colour]
    ax.plot([r["sigma"] for r in rows], [r["narma"] for r in rows], "o-", color=c, ms=4, label=lab)
ax.set_xlabel("r.m.s. noise on the readout (fraction of full scale)")
ax.set_ylabel("NARMA-10 NMSE")
ax.legend(frameon=False, fontsize=6.6); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("fig/fig15_reservoir_noise.png", dpi=230); plt.close(fig)
print("figures written")
