# Timelines that merge

Toss a quantum coin and don't look. For the moment it is heads and tails at once: two branches of one world, or two timelines. Do they ever join again? This repository holds the code of two papers by Kantipudi Charan Sai Sree (Vellore Institute of Technology), who asks the question from two sides.

**A law that merges the timelines of the whole world: Delay, energy, and a deciding test.** Quantum mechanics alone never merges the branches of the whole world. This paper writes down a law that would, proves what follows from it, and describes an experiment that could decide the case at a range of 100 nm. Nothing measured so far supports such a law. The code is in [`merging_law/`](merging_law); the manuscript itself is not here yet.

**When do quantum branches become indistinguishable?** No new law here. The paper stays within known physics and asks how long an observer in an expanding universe can still tell two branches apart. You find it in [`paper/`](paper), and its two scripts are in the top folder.

![Map of merging laws by rate and settling time, with the regions that experiments exclude](merging_law/figures/law-window.png)

*Every point of this map is a merging law with its own rate and settling time, at a range of 100 nm. Experiments rule out the orange region. In the grey one the law would be too weak to merge even a visible speck of matter within 10 ms. White is what remains.*

## The files

```
timeline/
|-- README.md
|-- requirements.txt             NumPy, SciPy, Matplotlib
|-- timeline_numerics.py         numbers and two figures of the paper in paper/
|-- timeline_pictures.py         the other three figures of that paper
|-- paper/                       "When do quantum branches become indistinguishable?"
`-- merging_law/
    |-- check_law.py             puts the six theorems of the merging law to the test
    |-- merging_time.py          how long a body can rest in two places before the law merges them
    |-- law_figures.py           draws the four figures
    |-- figures/                 the figures as the script draws them
    |-- expected_output/         what the three scripts print
    `-- supplement/              the Supplemental Material, a guide to this folder in 7 pages
```

## What each script does

| Script | What it does | Time |
|---|---|---|
| `merging_law/check_law.py` | Draws random functions, solves the law for systems with two to eight levels, and compares the average with Theorems 1 to 6. If one of them fails, the script stops with an error. | 33 s |
| `merging_law/merging_time.py` | Prints Table II: how soon the law merges two places of a cesium atom, a sodium cluster, a silica sphere, a graphene disk, and a gram of water. Give it a mass, and it does the same for a sphere of your own. | below 1 s |
| `merging_law/law_figures.py` | Draws Figs. 1 to 4 into `figures/` and prints the numbers that the captions and the text quote. | 3 s |
| `timeline_numerics.py` | Computes the numbers in the text and in Table II, prints them, and draws Fig. 3 (`merging.png`) and Fig. 4 (`memory.png`). | about 30 s |
| `timeline_pictures.py` | Draws Fig. 1 (`branch-pictures.png`), Fig. 2 (`patch-diagram.png`), Fig. 5 (`coin-timeline.png`), and `tree-and-timeline.png`, a picture that did not make it into the paper. | a few seconds |

The [Supplemental Material](merging_law/supplement/supplemental-material.pdf) goes further. It explains the central functions of `merging_law/`, says which script prints which number of the paper, and lists what the checks cannot tell.

## Run it

```
git clone https://github.com/eggshell101/timeline.git
cd timeline
pip install -r requirements.txt
```

For the merging law:

```
cd merging_law
python check_law.py
python merging_time.py
python law_figures.py
```

The first and the third draw random numbers from a fixed seed, so you can compare your output with `expected_output/`.

Now try a body of your own. How long could a silica sphere of a billion atomic mass units rest in two places 100 nm apart?

```
$ python merging_time.py --mass 1e9
lambda = 1e-12 /s, tau = 0.001 s, r = 100 nm
sphere of 1e+09 u, radius 56.5 nm, places 100 nm apart
Gamma = 1.88e+05 /s, merges after 1.16e-04 s
allowed at this tau: 1.33e-17 < lambda < 3.80e-09 /s (limit from LISA Pathfinder)
```

About a tenth of a millisecond, if the law holds with these constants. `python merging_time.py --help` lists the options for distance, density, rate, and settling time.

For the other paper, go back to the top folder:

```
cd ..
python timeline_numerics.py
python timeline_pictures.py
```

Both write their figures next to themselves and use no random numbers.

Two scripts import a neighbor, so leave them where they are: `law_figures.py` needs `merging_time.py`, and `timeline_pictures.py` needs `timeline_numerics.py`. We last ran everything with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1, and Matplotlib 3.11.2.

## What `timeline_numerics.py` computes

1. **Free field (Sec. V).** It solves the wave equation in the static patch for five masses and reads off the horizon profile. From this it gets the relative entropy, the decay rate with its range over 12 fit windows, and the two-sided bounds on the distinguishability. It also checks Lemma 3 on one pulse and confirms that conformal and Maxwell multipoles vanish at finite time.
2. **Oscillator memory (Sec. VI A).** It integrates the coupled equations of wave and oscillator, with and without a horizon, for three coupling radii. The result is compared with Eqs. (37) and (38).
3. **Two-level and dipole memories (Secs. VI B and VI C).** Here it finds the decay rate of the longest-lived record, and the response of the dipole with a horizon and in a warm bath.
4. **Real time scales (Sec. VIII B).** The last block turns the results into years. It uses the expansion rate that our own universe is heading for.

The units are H = hbar = c = k_B = 1, unless a function takes H as an argument.

## License

No license has been chosen yet, so all rights are reserved for now.
