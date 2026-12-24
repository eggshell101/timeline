# Code for "When do quantum branches become indistinguishable?"

These two Python scripts reproduce the numerical results, Table II and all figures of the paper by Kantipudi Charan Sai Sree (Vellore Institute of Technology). The paper itself is in the `paper` folder of https://github.com/eggshell101/timeline.

| Script | Makes | Time |
|---|---|---|
| `timeline_numerics.py` | `merging.png` (Fig. 3), `memory.png` (Fig. 4), and a printout of the numbers quoted in the text and in Table II | about 20 s |
| `timeline_pictures.py` | `branch-pictures.png` (Fig. 1), `patch-diagram.png` (Fig. 2), `coin-timeline.png` (Fig. 5), and `tree-and-timeline.png` (not in the paper) | a few seconds |

## Run

    pip install -r requirements.txt
    python timeline_numerics.py
    python timeline_pictures.py

Keep both scripts in one folder: the second imports the first. Figures are written next to the scripts.

Last run with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2. The calculation uses no random numbers.

## What the numerics do

1. **Free field (Sec. V).** Solves the wave equation in the static patch for five masses, reads off the horizon profile, and computes the relative entropy, its decay rate with the range over 12 fit windows, and the two-sided bounds on the distinguishability. Also checks Lemma 3 on one pulse, and that conformal and Maxwell multipoles vanish at finite time.
2. **Oscillator memory (Sec. VI A).** Integrates the coupled wave and oscillator equations with and without a horizon, for three coupling radii, and compares with Eqs. (37) and (38).
3. **Two-level and dipole memories (Secs. VI B and VI C).** Decay rates of the longest-lived record, and the dipole response with a horizon and in a warm bath.
4. **Real time scales (Sec. VIII B).**

Units: H = hbar = c = k_B = 1 unless H is given as an argument.

No licence has been chosen yet, so all rights are reserved for now.
