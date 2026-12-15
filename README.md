# All-optical logic in a composite-core fibre — simulation package

Code and data behind *All-optical logic in a composite-core optical fibre* (Marwan Alaa Mohamed Mohamed Raslan,
Higher Institute for Optics Technology, Cairo, 2026).

Archived at Zenodo: DOI [10.5281/zenodo.25225650](https://doi.org/10.5281/zenodo.25225650).

Every number in the paper's results section comes from this code. No experimental data is included, because no
experiment was performed: the study is a design and simulation study.

## What is here

| Path | Contents |
| --- | --- |
| `sim.py` | Two coupled nonlinear Schrödinger equations solved by split-step Fourier: the XPM gate, switching curves, extinction-ratio sweeps, truth tables, the cascade and its eye diagrams, receiver sensitivity. Writes `sim_results.json` and figures 1–8. |
| `mode.py` | LP01 mode solver for a step-index composite core (silica cladding, doped core): effective index, mode area, β₂ by numerical second derivative. Writes `mode_results.json`. |
| `mode_fig.py` | Dispersion and mode-area figure from the same solver (figure 10). |
| `gain_sat.py` | Erbium gain saturation g = g₀/(1 + P_avg/P_sat) for the control and signal average powers (figure 9, table 10.2). |
| `*.json` | Every number the scripts produced, as committed output. |
| `*.png` | The ten figures as they appear in the paper, 230 dpi. |

## Reproduce everything

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
./run_all.sh
```

`run_all.sh` runs the four scripts in order and regenerates every figure and every JSON file. Total run time is about
four minutes on a laptop; `sim.py` is the slow part and `mode.py` the second slowest.

Individual figures:

```bash
python3 gain_sat.py     # figure 9   (~1 s)
python3 sim.py          # figures 1-8 (~30 s)
python3 mode_fig.py     # figure 10  (~90 s)
python3 mode.py         # table 7.3 data (~110 s)
```

## The reference design

γ = 316 W⁻¹km⁻¹ (nonlinear index 30× silica in a 10 µm² mode), 15.5 m arms, 10 ps sech pulses, probe 1550 nm,
pump 1552 nm co-polarised, 55/45 output coupler, −50 dB pump rejection, 35 dB coupler directivity. The nonlinear
index enhancement is an assumption, stated as such in the paper; the code takes it as a parameter (`MULT` in `sim.py`), so a reader can substitute a measured value and rerun.

## Checks the code performs on itself

* The cross-phase shift from the solver is compared against the closed form 2γPL_eff at twenty-five powers and agrees
  to better than 0.5 per cent; the π point from the solver is 0.321 W against 0.3208 W.
* The mode solver is checked against the known result that a silica core with a 10 µm² mode has γ ≈ 10.5 W⁻¹km⁻¹.

## Licence

MIT. See `LICENSE`.
