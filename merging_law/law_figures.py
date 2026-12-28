"""Draws the four figures of "A law that merges the timelines of the whole world".

It also prints the numbers that the captions and Secs. VII to IX quote.
Needs NumPy, Matplotlib, and merging_time.py in the same folder.

    python law_figures.py [output folder]          (default: figures)
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from merging_time import AMU, F, F_exchanged, G0, HBAR, M0, R, lower_limit, sphere, upper_limits

BLUE, ORANGE, GREEN, PURPLE, GREY = "#0072B2", "#D55E00", "#007A5A", "#8A4FA3", "#6B6B6B"
plt.rcParams.update({
    "font.size": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "savefig.dpi": 400, "lines.linewidth": 1.4, "axes.linewidth": 0.7})


def panel(ax, letter):
    ax.text(-0.17, 1.05, letter, transform=ax.transAxes, fontweight="bold", fontsize=9.5)


# ---------------------------------------------------------------- the coin
def coin(gamma=1.5, J=3.0, stop=None, end=7.0, runs=6000, steps=1400, seed=3):
    """Timeline number of a coin that spins until `stop` and is then left alone (tau = 1)."""
    rng = np.random.default_rng(seed)
    stop = stop or (np.pi / 4 + 2 * np.pi) / J
    dt = end / steps
    t = (np.arange(steps) + 0.5) * dt
    dw = 7 / 80
    w = (np.arange(80) + 0.5) * dw
    amp = np.sqrt(gamma * np.exp(-w ** 2 / 2) * dw / np.pi)
    out = {}
    for law in ("no merger", "merger without delay", "merger with delay"):
        if law == "no merger":
            f = np.zeros((1, steps))
        elif law == "merger with delay":
            a, b = rng.normal(size=(2, runs, 2, 80)) * amp
            f = np.zeros((runs, steps))
            for i, sign in ((0, 1), (1, -1)):
                f += sign * (a[:, i] @ np.cos(np.outer(w, t)) + b[:, i] @ np.sin(np.outer(w, t)))
        else:
            f = None
        n = np.empty(steps + 1); n[0] = 1
        if f is None:                               # white noise: exact damping of the off-diagonal element
            r = np.array([[1, 0], [0, 0]], complex)
        else:
            s = np.zeros((len(f), 2), complex); s[:, 0] = 1
        for k in range(steps):
            j = J if t[k] < stop else 0.0
            if f is None:
                c, d = np.cos(j * dt), -1j * np.sin(j * dt)
                U = np.array([[c, d], [d, c]])
                r = U @ r @ U.conj().T
                r[0, 1] *= np.exp(-gamma * dt); r[1, 0] *= np.exp(-gamma * dt)
            else:
                z = f[:, k] / 2                     # traceless part of w1 P1 + w2 P2
                e = np.sqrt(j ** 2 + z ** 2) + 1e-15
                c, q = np.cos(e * dt), np.sin(e * dt) / e
                a0, a1 = s[:, 0].copy(), s[:, 1].copy()
                s[:, 0] = (c - 1j * z * q) * a0 - 1j * j * q * a1
                s[:, 1] = -1j * j * q * a0 + (c + 1j * z * q) * a1
                r = s.T @ s.conj() / len(s)
            p = np.clip(np.diag(r).real, 1e-15, 1); e = np.clip(np.linalg.eigvalsh(r), 1e-15, 1)
            n[k + 1] = np.exp(-(p * np.log(p)).sum() + (e * np.log(e)).sum())
        out[law] = n
    return np.arange(steps + 1) * dt, stop, out


def main(folder="figures"):
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)

    # figure 1
    t, stop, curves = coin()
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.7), width_ratios=(1.25, 1), layout="constrained")
    styles = {"no merger": (GREY, ":"), "merger without delay": (ORANGE, "--"), "merger with delay": (BLUE, "-")}
    print("Fig. 1(a), timeline number of the coin: largest while it spins, when it stops, at 7 tau")
    for name, n in curves.items():
        ax[0].plot(t, n, color=styles[name][0], ls=styles[name][1], label=name)
        print(f"   {name:<22s} {n[t < stop].max():.3f}  {np.interp(stop, t, n):.3f}  {n[-1]:.3f}")
    ax[0].axvline(stop, color=GREY, lw=0.6)
    ax[0].text(stop / 2, 2.13, "coin spins", ha="center", color=GREY, fontsize=7.5)
    ax[0].text((stop + 7) / 2, 2.13, "result stands", ha="center", color=GREY, fontsize=7.5)
    ax[0].set(xlabel=r"time $t/\tau$", ylabel=r"timeline number $\mathcal{N}$", ylim=(0.95, 2.25), xlim=(0, 7))
    ax[0].legend(loc="lower left", bbox_to_anchor=(0.5, 0.42))
    panel(ax[0], "a")
    x = np.linspace(0, 6, 200)
    f = np.array([F(s, 1.0) if s else 0 for s in x])
    ax[1].plot(x, f, color=BLUE, label=r"$F(t)$")
    ax[1].plot(x, x, color=ORANGE, ls="--", label="no delay")
    ax[1].plot(x, G0 * x ** 2, color=GREY, ls=":", label=r"$g(0)\,t^2$")
    ax[1].set(xlabel=r"time $t/\tau$", ylabel=r"merging function $F/\tau$", ylim=(0, 6), xlim=(0, 6))
    ax[1].legend(loc="upper left")
    panel(ax[1], "b")
    # Shows: law-coin.png: Timeline number of a coin against time, and merging function against time, without merger, without delay and with delay.
    # Methods: law-coin.png
    # 1. The coin turns at a steady rate until the vertical line and is then left alone.
    # 2. With delay, sampled Gaussian fields act on it and the state is averaged over the runs.
    # 3. Without delay, the interference terms decay at a constant rate, which is computed exactly.
    # 4. The timeline number is the exponential of the entropy that is gained when interference is removed.
    fig.savefig(out / "law-coin.png"); plt.close(fig)

    # figure 2: price against frequency and the two bounds
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.7), layout="constrained")
    w = np.logspace(-2, 1.5, 400)
    shapes = {"Gaussian": (np.exp(-w ** 2 / 2), G0, np.sqrt(2 / np.pi), BLUE, "-"),
              "exponential": (1 / (1 + w ** 2), 0.5, 1.0, ORANGE, "--"),
              "triangle": (np.sinc(w / 2 / np.pi) ** 2, 1.0, 1 / 3, GREEN, "-.")}
    for name, (gh, g0, d, col, ls) in shapes.items():
        ax[0].plot(w * d, w * gh / 2 * d, color=col, ls=ls, label=name)
    ax[0].plot(w, w / 2, color=GREY, ls=":", label="no delay")
    ax[0].axhline(0.1725, color="black", lw=0.8)
    ax[0].text(0.012, 0.183, "every memory must\nexceed this line", fontsize=7)
    ax[0].set(xscale="log", xlabel=r"splitting frequency $\omega\delta$", ylabel=r"price $\times$ delay $(\hbar\Gamma)$",
              ylim=(0, 0.42), xlim=(0.01, 30))
    ax[0].legend(loc="upper right", bbox_to_anchor=(1.0, 1.02))
    panel(ax[0], "a")
    delay = np.logspace(-2, 2, 50)
    ax[1].loglog(delay, np.sqrt(2 / np.pi) * G0 / delay, color=BLUE, label="Theorem 4, Gaussian memory: at most")
    ax[1].loglog(delay, 0.1725 / delay, color="black", label="Theorem 5, any memory: at least")
    ax[1].fill_between(delay, 1e-4, 0.1725 / delay, color=GREY, alpha=0.2, lw=0)
    ax[1].text(0.02, 1.2e-3, "out of reach\nfor every memory", fontsize=7.5)
    ax[1].set(xlabel=r"delay $\delta$ $(1/\Omega)$", ylabel=r"worst-case price $(\hbar\Gamma\Omega)$", ylim=(1e-3, 60), xlim=(0.01, 100))
    ax[1].legend(loc="upper right", fontsize=7)
    panel(ax[1], "b")
    # Shows: law-price.png: Energy price times delay against splitting frequency, for three memories and without delay, and worst-case price against delay with both bounds.
    # Methods: law-price.png
    # 1. The price is the power that a weakly coupled two-level system absorbs from its ground state.
    # 2. Each memory has unit area, and the delay is twice its first moment.
    # 3. The horizontal line and the grey region are the bound of Theorem 5; the other line is the bound of Theorem 4.
    fig.savefig(out / "law-price.png"); plt.close(fig)

    # figure 3: window
    tau = np.logspace(-20, 3, 700)
    lines = {}
    for s in tau:
        for k, v in upper_limits(s).items():
            lines.setdefault(k, []).append(v)
    top = np.min([lines[k] for k in lines], axis=0)
    low = np.array([lower_limit(s) for s in tau])
    fig, ax = plt.subplots(figsize=(5.2, 3.5), layout="constrained")
    ax.fill_between(tau, top, 1, color=ORANGE, alpha=0.18, lw=0)
    ax.fill_between(tau, 1e-19, low, color=GREY, alpha=0.22, lw=0)
    names = {"x rays": (3e-20, 2.5e-15), "heat in solids": (1e-16, 5e-12), "cantilever": (6e-9, 3e-11),
             "LISA Pathfinder": (2e-4, 1.6e-8), "cesium atoms": (2e-15, 6e-6)}
    for (k, v), ls in zip(lines.items(), ("-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1)), (0, (1, 1)))):
        v = np.array(v)
        ax.plot(tau, np.where(v < 1, v, np.nan), ls=ls, lw=1.1, color=ORANGE if k != "sodium clusters" else PURPLE)
        if k in names:
            ax.text(*names[k], k, fontsize=7)
    ax.text(2e-17, 7e-9, "sodium clusters", fontsize=7, color=PURPLE)
    ax.plot(tau, low, color=GREY)
    ax.text(3e-15, 1.5e-18, "too weak to merge a visible speck in 10 ms", fontsize=7, color="#444444")
    ax.text(3e-13, 3e-14, "allowed", fontsize=10)
    ax.text(3e-19, 0.02, "excluded", fontsize=10, color=ORANGE)
    ax.set(xscale="log", yscale="log", xlabel=r"settling time $\tau$ (s)", ylabel=r"merging rate per nucleon $\lambda$ (s$^{-1}$)",
           xlim=(1e-20, 1e3), ylim=(1e-19, 1))
    ax.set_xticks([1e-20, 1e-16, 1e-12, 1e-8, 1e-4, 1])
    # Shows: law-window.png: Map of merging rate against settling time, both logarithmic, with the regions that experiments exclude and the region that is too weak.
    # Methods: law-window.png
    # 1. Published limits for the law without delay are taken at a range of 100 nm.
    # 2. Each is divided by the share of the noise that a Gaussian memory leaves at the frequency of that experiment.
    # 3. For interferometers the merging function is computed for the time of flight and the speed.
    # 4. The lower limit asks that a graphene disk of 10 um radius merges within 10 ms.
    fig.savefig(out / "law-window.png"); plt.close(fig)
    print("Table I, upper limits on lambda without delay, in 1/s")
    for name, limit in upper_limits(1e-20).items():
        print(f"   {name:<16s} {limit:.1e}")
    print("Fig. 3, allowed range of lambda in 1/s, and the experiment that sets the upper limit")
    for s in (1e-20, 1e-17, 1e-9, 1e-6, 1e-3, 1.0):
        limits = upper_limits(s)
        k = min(limits, key=limits.get)
        print(f"   tau = {s:.0e} s   {lower_limit(s):.2e} to {limits[k]:.2e}   {k}")

    # figure 4: the test
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8), layout="constrained")
    n = np.arange(0, 41)
    T, tau0, gam = 1.0, 0.1, 1.5
    v = np.exp(-gam * np.array([F_exchanged(T, tau0, int(k)) for k in n]))
    ax[0].plot(n, v, "o-", ms=2.5, color=BLUE, label="law with delay")
    ax[0].plot(n, np.full(len(n), v[0]), "s--", ms=2, color=ORANGE, label="gas, light, law without delay")
    ax[0].set(xlabel="exchanges of the two places in 1 s", ylabel="remaining contrast", ylim=(0, 1.05), xlim=(-0.5, 40.5))
    ax[0].legend(loc="center right", bbox_to_anchor=(1, 0.52))
    panel(ax[0], "a")
    print("Fig. 4(a), contrast after 0, 5, 10, 20, and 40 exchanges")
    print("   " + "  ".join(f"{v[k]:.3f}" for k in (0, 5, 10, 20, 40)))
    tau = np.logspace(-6, 3, 200)
    print("Fig. 4(b), silica spheres held for 1 s, tau = 1 ms")
    for logm, col, ls in ((7, GREEN, "-."), (8, ORANGE, "--"), (9, BLUE, "-")):
        _, a, factor = sphere(10.0 ** logm * AMU, 100e-9)
        need = [0.1 / factor / F(1.0, s) for s in tau]
        ax[1].loglog(tau, need, color=col, ls=ls, label=rf"$10^{{{logm}}}$ u")
        print(f"   1e{logm} u   radius {a * 1e9:.0f} nm   reveals lambda above {0.1 / factor / F(1.0, 1e-3):.2e} /s")
    low = np.array([lower_limit(s) for s in tau])
    up = np.array([min(upper_limits(s).values()) for s in tau])
    ax[1].fill_between(tau, low, up, color=GREY, alpha=0.2, lw=0)
    ax[1].text(3e-6, 1e-11, "allowed now", fontsize=7.5, color="#444444")
    ax[1].set(xlabel=r"settling time $\tau$ (s)", ylabel=r"rate $\lambda$ (s$^{-1}$)", ylim=(1e-20, 1e-6), xlim=(1e-6, 1e2))
    ax[1].legend(title="particle at rest, 1 s", title_fontsize=7.5, loc="upper right", ncols=3, columnspacing=1, handlelength=1.8)
    panel(ax[1], "b")
    # Shows: law-test.png: Contrast against number of exchanges for the law with delay and for ordinary disturbances, and the reach of particles of three masses.
    # Methods: law-test.png
    # 1. A particle rests in two places for one second, and the places are exchanged at equal intervals.
    # 2. The contrast follows from the merging function with a sign that changes at each exchange.
    # 3. The reach is the rate at which a silica sphere loses about ten percent of its contrast, for places 100 nm apart.
    # 4. The grey region is the one that present experiments allow.
    fig.savefig(out / "law-test.png"); plt.close(fig)

    # numbers that only the text quotes
    tau0, lam, v = 1e-3, 1e-12, 3.7e5
    print("Sec. VII, the Earth moves at 370 km/s through a field of range 100 nm")
    print(f"   crossing time {R / v:.1e} s, merging rate at tau = 1 ms multiplied by "
          f"{2 * np.sqrt(np.pi) * R * G0 / (v * tau0):.1e}")
    heat = 3 * HBAR ** 2 * lam / (4 * M0 ** 2 * R ** 2)
    print("Sec. VIII, heating of a solid at lambda = 1e-12 /s")
    print(f"   {heat:.1e} W/kg without delay, multiplied by "
          f"{(1 + (3000 * tau0 / R) ** 2 / 2) ** -2.5:.1e} at tau = 1 ms")


if __name__ == "__main__":
    main(*sys.argv[1:2])
