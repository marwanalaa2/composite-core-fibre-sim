#!/bin/sh
# Regenerate every figure and data file in this repository.
# Requires: numpy, scipy, matplotlib (see requirements.txt)
set -e
cd "$(dirname "$0")"
python3 sim.py        # figs 1-8 + sim_results.json
python3 mode.py       # mode_results.json
python3 mode_fig.py   # fig10_dispersion.png
python3 gain_sat.py   # fig9_gainsat.png + gain_sat.json
echo "done"
