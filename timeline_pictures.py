"""Tree and timeline pictures for "When do quantum branches become indistinguishable?"

Run:  python timeline_pictures.py      (timeline_numerics.py must lie beside it)
Needs numpy, scipy and matplotlib. Saves four PNG files next to this script:
  branch-pictures.png    schematic: tree, record loss, permanent split
  coin-timeline.png      computed: both bounds on D for an oscillator memory
  tree-and-timeline.png  schematic: three coin tosses as a tree and as a timeline
  patch-diagram.png      conformal diagram of the static patch with the regions of A_tau
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

from timeline_numerics import lower, memory_wave, signal_to_noise, upper

OUT = Path(__file__).resolve().parent
HEADS, TAILS, TRUNK, GREY = "#C8501E", "#1F5FA8", "#3A3A3A", "#6B6B6B"
DASH = (0, (3.2, 1.6))


def style(title, label, tick):
    plt.rcParams.update({
        "font.size": title, "axes.titlesize": title, "axes.labelsize": title,
        "legend.fontsize": label, "xtick.labelsize": tick, "ytick.labelsize": tick,
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 400, "savefig.bbox": "tight"})


def ease(t):
    return t * t * (3 - 2 * t)


def segment(ax, x0, y0, x1, y1, color, ls="-"):
    t = np.linspace(0, 1, 80)
    ax.plot(x0 + (x1 - x0) * t, y0 + (y1 - y0) * ease(t), color=color, ls=ls, lw=2, zorder=2)


def node(ax, x, y):
    ax.plot([x], [y], "o", ms=4.5, color=TRUNK, zorder=4)


def tree(ax, x0, y0, dy, xs, level=0):
    """Every node splits into heads (up) and tails (down)."""
    if level == len(xs) - 1:
        return
    for sign, color, ls in ((1, HEADS, "-"), (-1, TAILS, DASH)):
        segment(ax, x0, y0, xs[level + 1], y0 + sign * dy, color, ls)
        tree(ax, xs[level + 1], y0 + sign * dy, dy / 2, xs, level + 1)
    node(ax, x0, y0)


def fading_branch(ax, xs, ys, color, dashed, lw=2):
    """One branch: starts at ys[0], opens to ys[1] over xs[0..1], stays there to xs[2], and
    moves to ys[2] at xs[3] while its color fades, then runs on to xs[4]."""
    x = np.linspace(xs[0], xs[4], 1201)
    rise = ease(np.clip((x - xs[0]) / (xs[1] - xs[0]), 0, 1))
    w = np.clip((x - xs[2]) / (xs[3] - xs[2]), 0, 1)
    y = np.where(x < xs[2], ys[0] + (ys[1] - ys[0]) * rise, ys[1] + (ys[2] - ys[1]) * ease(w))
    w = .6 * w
    length = np.r_[0, np.cumsum(np.hypot(np.diff(x) * 160, np.diff(y) * 118))]
    start, end = np.array(to_rgb(color)), np.array(to_rgb(TRUNK))
    if dashed:
        pieces = [(k * 9.6, k * 9.6 + 6.4) for k in range(int(length[-1] / 9.6) + 1)]
    else:
        pieces = [(k * length[-1] / 60, (k + 1) * length[-1] / 60 + .3) for k in range(60)]
    for lo, hi in pieces:
        m = (length >= lo) & (length <= hi)
        if m.sum() > 1:
            ax.plot(x[m], y[m], color=(1 - w[m].mean()) * start + w[m].mean() * end,
                    lw=lw, zorder=2, solid_capstyle="butt")


def names(ax, x, y, size):
    ax.text(x, y, "heads", color=HEADS, ha="center", va="center", fontsize=size)
    ax.text(x, -y, "tails", color=TAILS, ha="center", va="center", fontsize=size)


def time_arrow(ax, x0, x1, y):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>", color=GREY, lw=.8, shrinkA=0, shrinkB=0))


def branch_pictures():
    style(9, 8, 7)
    fig, axs = plt.subplots(1, 3, figsize=(6.95, 2.45))
    fig.subplots_adjust(left=.02, right=.98, top=.82, bottom=.12, wspace=.10)
    for ax, letter in zip(axs, "abc"):
        ax.set(xlim=(-.03, 1.03), ylim=(-.62, .62))
        ax.axis("off")
        time_arrow(ax, 0, 1, -.56)
        ax.text(.5, -.60, "observer's time", ha="center", va="top", color=GREY, fontsize=8)
        ax.plot([0, .15], [0, 0], color=TRUNK, lw=2)
        ax.text(-.02, 1.17, letter, transform=ax.transAxes, fontsize=10, fontweight="bold")
    a, b, c = axs
    tree(a, .15, 0, .25, [.15, .41, .67, .94])
    names(a, .22, .29, 8)
    a.set_title("Usual picture: a tree")
    fading_branch(b, (.15, .33, .45, .80, 1), (0, .27, .035), HEADS, False)
    fading_branch(b, (.15, .33, .45, .80, 1), (0, -.27, -.035), TAILS, True)
    node(b, .15, 0)
    names(b, .40, .37, 8)
    b.text(.46, 0, r"$D$ falls toward 0", ha="center", va="center", fontsize=8, color=TRUNK)
    b.set_title("Records fade: branches look alike")
    x = np.linspace(.15, 1, 400)
    y = .27 * ease(np.clip((x - .15) / .18, 0, 1))
    c.plot(x, y, color=HEADS, lw=2)
    c.plot(x, -y, color=TAILS, lw=2, ls=DASH)
    node(c, .15, 0)
    names(c, .62, .37, 8)
    c.text(.64, 0, r"$D$ stays above 0", ha="center", va="center", fontsize=8, color=TRUNK)
    c.set_title("A record stays: permanent split")
    fig.savefig(OUT / "branch-pictures.png")
    plt.close(fig)


def coin_timeline():
    """Oscillator memory in de Sitter space: omega_r = 2, gamma = 0.1, mu = q0 = 1 (H = 1)."""
    style(9, 8, 7)
    t = np.linspace(0, 40, 161)
    wave = memory_wave(2.0, 0.1, 1.0, -0.2)
    d2 = np.array([signal_to_noise(wave, x, u_max=x + 90)[0] for x in t])
    lo, up = lower(d2), upper(d2)
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    fig.subplots_adjust(left=.16, right=.97, top=.97, bottom=.18)
    ax.plot([-6, 0], [0, 0], color=TRUNK, lw=2.2)
    for sign, color, ls in ((1, HEADS, "-"), (-1, TAILS, DASH)):
        ax.plot([0, 0], [0, sign * lo[0] / 2], color=color, lw=1.2, ls=ls)
        ax.fill_between(t, sign * lo / 2, sign * up / 2, color=color, lw=0, alpha=.45)
        ax.plot(t, sign * up / 2, color=color, lw=1.4, ls=ls)
        ax.plot(t, sign * lo / 2, color=color, lw=1.4, ls=ls)
    node(ax, 0, 0)
    names(ax, 13.5, .33, 9)
    for x, y, s in ((-3.2, .10, "toss"), (7.2, 0, "distance\nbetween\nbranches: $D$"), (33, .17, "outcome nearly\nunreadable")):
        ax.text(x, y, s, color=TRUNK, fontsize=8, ha="center", va="center")
    ax.set(xlim=(-6.5, 41), ylim=(-.5, .5), xticks=[0, 10, 20, 30, 40], yticks=[-.4, -.2, 0, .2, .4],
           xlabel=r"Observer time $H\tau$", ylabel=r"Branch position, $\pm D_\tau/2$")
    fig.savefig(OUT / "coin-timeline.png")
    plt.close(fig)
    for x in (0, 10, 20, 30):
        i = np.argmin(abs(t - x))
        print(f"H tau = {x}: {lo[i]:.2f} <= D <= {up[i]:.2f}")


def tree_and_timeline():
    style(13, 12, 11)
    fig, (top, low) = plt.subplots(2, 1, figsize=(8, 5.6))
    fig.subplots_adjust(left=.02, right=.98, top=.93, bottom=.08, hspace=.28)
    X = [.10, .37, .64, .92]
    for ax in (top, low):
        ax.set(xlim=(0, 1), ylim=(-.5, .5))
        ax.axis("off")
        ax.plot([.01, X[0]], [0, 0], color=TRUNK, lw=2.4)
        time_arrow(ax, .01, .99, -.47)
    tree(top, X[0], 0, .25, X)
    names(top, .16, .27, 12)
    top.set_title("Tree: three tosses leave eight separate branches")
    lines, gap = [0.], .026                   # heights of the lines that arrive at a toss
    for i in range(3):
        d = X[i + 1] - X[i]
        xs = (X[i], X[i] + .25 * d, X[i] + .40 * d, X[i] + .80 * d, .99 if i == 2 else X[i + 1])
        n = len(lines)
        heads = [(k + .5) * gap for k in range(n)]                 # where the heads copies end up
        tails = [-y for y in reversed(heads)]
        for y0, up, down in zip(lines, heads, tails):
            fading_branch(low, xs, (y0, .26 + y0, up), HEADS, False, lw=1.5)
            fading_branch(low, xs, (y0, -.26 + y0, down), TAILS, True, lw=1.5)
        node(low, X[i], 0)
        low.text(X[i] - .004, -.17, f"toss {i + 1}", ha="right", va="center", color=TRUNK, fontsize=12)
        lines = tails + heads
    names(low, .19, .36, 12)
    low.text(.5, -.50, "observer's time", ha="center", va="top", color=GREY, fontsize=12)
    low.set_title("Observer's view: each toss splits every branch, then its record fades")
    fig.savefig(OUT / "tree-and-timeline.png")
    plt.close(fig)


def patch_diagram():
    """Conformal diagram of the static patch; light rays run at 45 degrees."""
    style(9, 8, 7)
    fig, ax = plt.subplots(figsize=(3.3, 3.5))
    fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.01)
    ax.set(xlim=(-.36, 1.22), ylim=(-1.06, 1.06), aspect="equal")
    ax.axis("off")
    ax.fill([0, 1, 0], [-1, 0, 1], color="#F1F1F1", lw=0, zorder=0)
    marks = ((-.30, "#D3E3F3", 1), (.12, "#A3C5E6", 2), (.50, "#6CA2D6", 3))
    for y, shade, k in marks:
        x_end, y_end = (1 - y) / 2, (1 + y) / 2
        ax.fill([0, x_end, 0], [y, y_end, 1], color=shade, lw=0, zorder=1)
        ax.plot([0, x_end], [y, y_end], color=TAILS, lw=1.1, zorder=3)
        node(ax, 0, y)
        ax.text(-.05, y, rf"$\tau_{k}$", ha="right", va="center", fontsize=9)
        ax.text(.03, y + .30, rf"$\mathcal{{A}}_{{\tau_{k}}}$", ha="left", va="center", fontsize=9, zorder=5)
    ax.plot([0, 0], [-1, 1], color=TRUNK, lw=2, zorder=3)
    ax.plot([1, 0], [0, 1], color="#000000", lw=1.6, zorder=3)
    ax.plot([0, 1], [-1, 0], color=GREY, lw=1.1, ls=DASH, zorder=3)
    ax.plot([0], [-.74], "o", ms=4.5, color=HEADS, zorder=4)
    ax.annotate("", xy=(1.02, .28), xytext=(.02, -.72), zorder=4,
                arrowprops=dict(arrowstyle="-|>", color=HEADS, lw=1.8, shrinkA=0, shrinkB=0))
    ax.text(-.05, -.74, "toss", ha="right", va="center", color=HEADS, fontsize=8)
    ax.text(.33, -.295, "difference between\nthe branches", ha="center", va="center", linespacing=1.0, rotation=45,
            rotation_mode="anchor", color="#A03E14", fontsize=8, zorder=5)
    ax.text(-.20, -.08, "observer", ha="center", va="center", rotation=90, color=TRUNK, fontsize=8)
    ax.text(.60, .53, "future horizon", ha="center", va="center", rotation=-45, rotation_mode="anchor", fontsize=8)
    ax.text(.62, -.51, "past horizon", ha="center", va="center", rotation=45, rotation_mode="anchor", color=GREY, fontsize=8)
    fig.savefig(OUT / "patch-diagram.png")
    plt.close(fig)


if __name__ == "__main__":
    patch_diagram()
    branch_pictures()
    coin_timeline()
    tree_and_timeline()
