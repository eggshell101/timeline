"""Numerical checks and data figures for
"When do quantum branches become indistinguishable?"

Run:  python timeline_numerics.py      (needs numpy >= 2, scipy, matplotlib)
Writes merging.png and memory.png next to this file and prints every number
quoted in the paper. Units: H = hbar = c = k_B = 1 unless H is an argument.

Conventions. A wave that reaches the horizon is described by psi(u) = r * phi,
the l = 0 profile at large r_*. Area times phi^2 on the horizon is 4 pi psi^2
for every H, so the same functions serve de Sitter space (H = 1) and the
flat-space limit (H = 0).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh_tridiagonal
from scipy.optimize import curve_fit
from scipy.special import erf, gamma as gamma_fn, loggamma

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400})
MASSES = (0.5, 1.0, 1.75, 2.0, 4.0)
MEMORIES = ((2.0, 0.1), (1.0, 0.3))          # (omega_r, gamma)


# ---------- entropy and distinguishability from a horizon profile ----------
def entropy(u, dpsi, tau, H=1.0):
    """S(tau) = 8 pi^2 int_tau [1 - e^{-H(u-tau)}]/H (dpsi/du)^2 du."""
    x = u - tau
    weight = x if H == 0 else -np.expm1(-H * x) / H
    return 8 * np.pi**2 * np.trapezoid(np.where(x > 0, weight * dpsi**2, 0.0), u)


def signal_to_noise(dpsi_of_u, tau, H=1.0, u_max=60.0, ds=0.002, s_min=-24.0):
    """delta^2 = 8 int dw tanh(pi w)/w |FT[d psi/ds]|^2, with u = tau + ln(1 + H e^s)/H.

    Also returns S = 8 pi^2 int (d psi/ds)^2 ds as a check on entropy().
    """
    span = u_max - tau
    s_max = np.log(span) if H == 0 else np.log(np.expm1(H * span) / H)
    s = np.arange(s_min, s_max, ds)
    x = np.exp(s) if H == 0 else np.log1p(H * np.exp(s)) / H
    dxds = x if H == 0 else -np.expm1(-H * x) / H
    f = dpsi_of_u(tau + x) * dxds
    n = 2 ** int(np.ceil(np.log2(8 * len(s))))
    w = 2 * np.pi * np.fft.rfftfreq(n, ds)
    ft2 = np.abs(np.fft.rfft(f, n) * ds) ** 2
    kernel = np.where(w > 0, np.tanh(np.pi * w) / np.where(w > 0, w, 1), np.pi)
    return 16 * np.trapezoid(kernel * ft2, w), 8 * np.pi**2 * np.sum(f * f) * ds


def lower(d2):
    """Smallest distinguishability D allowed by the two-sided bound."""
    return erf(np.sqrt(d2) / (2 * np.sqrt(2)))


def upper(d2):
    """Largest distinguishability D allowed by the two-sided bound."""
    return np.sqrt(-np.expm1(-d2 / 4))


# ---------- 1. free field (Sec. V) ----------
def pulse(x):
    y = (x - 1) / 0.8
    return np.where(abs(y) < 1, np.exp(-1 / np.clip(1 - y * y, 1e-12, None)), 0.0)


def free_field(m2, h=0.005, U=60.0, R=16.0):
    """Leapfrog solution of the l = 0 wave equation; returns u and psi on the horizon."""
    x = np.arange(int(round((R + 6) / h)) + 1) * h
    V = (m2 - 2) / np.cosh(x) ** 2
    lap = lambda p: np.concatenate(([0], p[2:] + p[:-2], [0]))
    a = pulse(x)
    b = 0.5 * (lap(a) - h * h * V * a)
    ib, nt = int(round(R / h)), int(round((U + R) / h))
    out = np.zeros(nt)
    for n in range(1, nt):
        c = lap(b) - a - h * h * V * b
        c[-1] = b[-2]
        out[n] = b[ib]
        a, b = b, c
    return np.arange(nt) * h - R, out


def conformal_multipole(l, h=0.005, U=8.0, R=10.0):
    """d psi/du on the horizon for angular momentum l >= 1, conformal scalar or Maxwell mode.

    Potential l(l+1)/sinh^2(r_*); the implicit average keeps the scheme stable near r_* = 0.
    """
    x = np.arange(int(round((R + 6) / h)) + 1) * h
    q = np.ones_like(x)
    q[1:] = 1 + 0.5 * h * h * l * (l + 1) / np.sinh(x[1:]) ** 2
    step = lambda p: np.concatenate(([0], p[2:] + p[:-2], [0])) / q
    a = pulse(x)
    b = 0.5 * step(a)
    ib, nt = int(round(R / h)), int(round((U + R) / h))
    out = np.zeros(nt)
    for n in range(1, nt):
        c = step(b) - a
        c[-1] = b[-2]
        out[n] = b[ib]
        a, b = b, c
    return np.arange(nt) * h - R, np.gradient(out, h)


def killing_energy(m2):
    def dg(x):
        y = (x - 1) / 0.8
        return pulse(x) * (-2 * y / (1 - y * y) ** 2) / 0.8 if abs(y) < 1 else 0.0
    f = lambda x: 0.5 * dg(x) ** 2 + 0.5 * (m2 - 2) / np.cosh(x) ** 2 * pulse(x) ** 2
    return 4 * np.pi * quad(f, 0.2, 1.8, limit=400, points=[1])[0]


def one_particle_norms(m2, L=36.0, n=3600):
    """Bunch-Davies norm of the l = 0 pulse, from its data in the patch and from its horizon wave."""
    dx = L / n
    x = np.arange(1, n) * dx
    k2, vec = eigh_tridiagonal(2 / dx**2 + (m2 - 2) / np.cosh(x) ** 2, -np.ones(n - 2) / dx**2)
    k, c = np.sqrt(k2), vec.T @ pulse(x) * np.sqrt(dx)
    patch = 0.5 * np.sum(k / np.tanh(np.pi * k) * c**2)
    u, psi = free_field(m2)
    w = np.linspace(1e-6, 60, 60001)
    du = u[1] - u[0]
    N = 2 ** int(np.ceil(np.log2(8 * len(u))))
    grid = 2 * np.pi * np.fft.rfftfreq(N, du)
    ft2 = np.interp(w, grid, np.abs(np.fft.rfft(np.gradient(psi, du), N) * du) ** 2)
    return patch, np.trapezoid(ft2 / (w * np.tanh(np.pi * w)), w) / np.pi


def exponent(m2):
    return (1.5 - np.sqrt(complex(2.25 - m2))).real


def fit_rate(t, S, m2):
    """Decay rate of S over 12 windows; an oscillating form is used above m = 3H/2."""
    nu, rates = np.sqrt(max(m2 - 2.25, 0)), []
    for start in (4, 5, 6, 7):
        for length in (5, 6, 7):
            k = (t >= start) & (t <= start + length)
            line = np.polyfit(t[k], np.log(S[k]), 1)
            if nu == 0:
                rates.append(-line[0])
            else:
                form = lambda x, c, rate, p, q: c - rate * x + np.log(
                    np.clip(1 + p * np.cos(2 * nu * x) + q * np.sin(2 * nu * x), 1e-9, None))
                rates.append(curve_fit(form, t[k], np.log(S[k]), p0=[line[1], -line[0], .1, .1])[0][1])
    return np.median(rates), min(rates), max(rates)


# ---------- 2. oscillator memory (Sec. VI A) ----------
def S_memory(tau, wr, gam, q0, v0, mu=1.0, H=1.0):
    """Closed form of the memory entropy; H = 0 gives the flat-space limit."""
    K = (lambda z: 1 / z**2) if H == 0 else (lambda z: 1 / (z * (z + H)))
    Om = np.sqrt(wr**2 - gam**2)
    A = (q0 - 1j * (v0 + gam * q0) / Om) * (-gam + 1j * Om)
    return 2 * np.pi * gam * mu * np.exp(-2 * gam * tau) * (
        abs(A) ** 2 * K(2 * gam) + np.real(A * A * np.exp(2j * Om * tau) * K(2 * gam - 2j * Om)))


def memory_wave(wr, gam, q0, v0, mu=1.0):
    """d psi/du radiated by the memory, psi = g Q_c / 4 pi with g^2 = 8 pi mu gamma."""
    Om = np.sqrt(wr**2 - gam**2)
    A = (q0 - 1j * (v0 + gam * q0) / Om) * (-gam + 1j * Om)
    g = np.sqrt(8 * np.pi * mu * gam)
    return lambda u: g / (4 * np.pi) * np.exp(-gam * u) * np.real(A * np.exp(1j * Om * u))


def simulate_memory(wr, gam, eps, h, T, X=1.0, mu=1.0):
    """Wave equation plus oscillator, coupled through a smooth profile of radius eps."""
    g = np.sqrt(8 * np.pi * mu * gam)
    x = np.arange(int(round(X / h)) + 1) * h
    rho = np.where(x < eps, (1 - (x / eps) ** 2) ** 2, 0.0)
    rho /= 4 * np.pi * np.sum(rho * x * x) * h
    s = x * rho
    c = np.cumsum(s * x) * h
    tail = (np.cumsum(s[::-1])[::-1] - s) * h
    w02 = wr**2 + g * g * 4 * np.pi * np.sum(s * (c + x * tail)) * h / mu
    nt = int(round(T / h))
    q0, p0 = 1.0, np.zeros_like(x)
    p1, q1 = 0.5 * h * h * g * q0 * s, q0 - 0.5 * h * h * w02 * q0
    out = np.zeros(nt)
    out[1] = p1[-1]
    for n in range(1, nt - 1):
        p2 = np.zeros_like(x)
        p2[1:-1] = p1[2:] + p1[:-2] - p0[1:-1] + h * h * g * q1 * s[1:-1]
        p2[-1] = p1[-2]
        q2 = 2 * q1 - q0 + h * h * (-w02 * q1 + 4 * np.pi * g / mu * np.sum(s * p1) * h)
        p0, p1, q0, q1 = p1, p2, q1, q2
        out[n + 1] = p2[-1]
    return np.arange(nt) * h - x[-1], np.gradient(out, h)


def S_memory_alone(tau, wr, gam, mu=1.0, cutoff=1e4):
    """Relative entropy seen by the memory only (v0 = 0, q0 = 1), equilibrium covariances."""
    f = lambda w: 2 * gam * w / ((wr**2 - w * w) ** 2 + 4 * gam**2 * w * w) / np.tanh(np.pi * w) / np.pi
    sq = (quad(f, 0, 10 * wr, points=[wr], limit=500)[0] + quad(f, 10 * wr, np.inf)[0]) / mu
    sp = mu * (quad(lambda w: w * w * f(w), 0, 10 * wr, points=[wr], limit=500)[0]
               + quad(lambda y: np.exp(3 * y) * f(np.exp(y)), np.log(10 * wr), np.log(cutoff))[0])
    nu = np.sqrt(sq * sp)
    a = 2 * np.arctanh(1 / (2 * nu)) / nu
    Om = np.sqrt(wr**2 - gam**2)
    Q = np.exp(-gam * tau) * (np.cos(Om * tau) + gam / Om * np.sin(Om * tau))
    P = -mu * wr**2 / Om * np.exp(-gam * tau) * np.sin(Om * tau)
    return 0.5 * a * (sp * Q**2 + sq * P**2)


# ---------- 3. two-level memories (Sec. VI B and C) ----------
def response(w, m2):
    """Field response at the memory, Bunch-Davies state."""
    nu = np.sqrt(complex(2.25 - m2))
    p = lambda sgn: np.exp(loggamma(.75 + nu / 2 + sgn * .5j * w) + loggamma(.75 - nu / 2 + sgn * .5j * w))
    return (np.exp(np.pi * w) / (4 * np.pi**3) * p(1) * p(-1)).real


def thermal(w):
    """Conformal field: response in de Sitter space and in a flat bath at T = H/2 pi."""
    return w / (2 * np.pi) / (-np.expm1(-2 * np.pi * w))


def dipole_response_numeric(w, horizon=True):
    """Fourier transform of the gradient correlator along the observer, by contour shift.

    W(s) = -1/[16 pi^2 sinh^2((s - i0)/2)], evaluated at s = t - i pi, where it is smooth.
    Horizon: <d_i phi d_j phi> = delta_ij/[32 pi^2 sinh^4(s/2)].
    Flat bath: <d_i phi d_j phi> = -(1/3) delta_ij d^2 W/ds^2, whose transform is w^2 G(w)/3.
    """
    t = np.linspace(-60, 60, 240001)
    c2 = np.cosh(t / 2) ** 2                                     # = -sinh^2((t - i pi)/2)
    if horizon:
        corr = 1 / (32 * np.pi**2 * c2**2)
    else:
        W = 1 / (16 * np.pi**2 * c2)
        corr = -np.gradient(np.gradient(W, t), t) / 3
    return np.trapezoid(corr * np.cos(w * t), t) * np.exp(np.pi * w)


def slowest_rate(w, G):
    """Longest-lived record of a two-level memory with gap w << H, from the Bloch equations."""
    M = np.array([[0, -w, 0], [w, -G, 0], [0, 0, -G]], float)
    return -np.linalg.eigvals(M).real.max()


def isotropic_dipole_rates(G0):
    """Decay rates for H_M = 0 and coupling sum_i sigma_i d_i phi with response G0 each."""
    s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]).astype(complex)]
    L = sum(G0 * (np.kron(a, a.conj()) - np.eye(4)) for a in s)
    return np.sort(-np.linalg.eigvals(L).real)


# ---------- figures ----------
STYLE = {0.5: ("#0072B2", "-"), 1.0: ("#B35900", "--"), 1.75: ("#00755A", "-."),
         2.0: ("#000000", "-"), 4.0: ("#A0437A", (0, (1, 1)))}


def letters(axes, dx=-.18):
    for ax, l in zip(axes, "abc"):
        ax.text(dx, 1.02, l, transform=ax.transAxes, fontweight="bold", fontsize=10)


def figure_fields(data):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.8), layout="constrained")
    for m2, (c, ls) in STYLE.items():
        t, S, d2 = data[m2]
        a.semilogy(t, np.where(S > 1e-12, S, np.nan), color=c, ls=ls, lw=1.6, label=rf"$m^2={m2:g}H^2$")
        if m2 != 2.0:
            x = np.array([3.5, 8.0])
            a.semilogy(x, np.interp(5, t, S) * np.exp(-2 * exponent(m2) * (x - 5)), color="#6B6B6B", lw=.7, zorder=0)
        ok = d2 > 1e-13
        b.fill_between(t[ok], lower(d2[ok]), upper(d2[ok]), color=c, lw=0, alpha=.45)
        b.semilogy(t[ok], upper(d2[ok]), color=c, ls=ls, lw=1.1)
    a.set(xlim=(0, 8.1), ylim=(1e-8, 30), xlabel=r"Observer time $H\tau$", ylabel=r"Relative entropy $S(\tau)$ (nats)")
    b.set(xlim=(0, 8.1), ylim=(1e-5, 1.5), xlabel=r"Observer time $H\tau$", ylabel=r"Distinguishability $D_\tau$, bounds")
    letters((a, b))
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=5)
    return fig


def figure_memory(sims):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.75, 2.75), layout="constrained")
    t = np.linspace(0, 30, 1201)
    curves = ((2., .1, 1., "#0072B2", "-", "o", np.arange(1, 30, 3.)),
              (1., .3, 1., "#B35900", "--", "s", np.arange(1, 17, 2.)),
              (2., .1, 0., "#000000", (0, (1, 1)), "^", np.arange(2.5, 30, 3.)))
    for wr, gam, H, col, ls, mk, tt in curves:
        a.semilogy(t, S_memory(t, wr, gam, 1., -2 * gam, H=H), color=col, ls=ls, lw=1.6)
        u, d = sims[wr, gam]
        a.semilogy(tt, [entropy(u, d, x, H) for x in tt], mk, ms=3.2, mfc="white", mec=col, mew=.9)
    a.text(12.5, 28, "flat space,\nvacuum", color="#000000", fontsize=8, va="center")
    a.text(.7, .0017, "horizon,\nstronger\ndamping", color="#8A4400", fontsize=8, va="center")
    a.text(21, .022, "horizon", color="#0072B2", fontsize=8, va="center", ha="center")
    a.set(xlim=(0, 30.5), ylim=(3e-4, 300), xlabel=r"Observer time $\tau$",
          ylabel="Relative entropy of branches,\nmemory included (nats)")

    x = np.geomspace(.02, 20, 400)
    k = np.array([slowest_rate(v, 1.0) for v in x])
    b.loglog(x, k, color="#0072B2", lw=1.6)
    b.loglog(x, np.ones_like(x), color="#B35900", ls="--", lw=1.6)
    b.text(.025, 1.25, "energy record", color="#8A4400", fontsize=8, va="bottom")
    b.text(.62, .012, "longest-lived\nrecord", color="#0072B2", fontsize=8, va="center")
    b.set(xlim=(.018, 22), ylim=(2e-4, 4), xlabel=r"Energy gap $\omega/\Gamma$", ylabel=r"Record decay rate / $\Gamma$")

    w = np.linspace(-1.2, 1.2, 1200)
    c.semilogy(w, (w**2 + 1) * thermal(w) / 3, color="#0072B2", lw=1.6)
    c.semilogy(w, w**2 * thermal(w) / 3, color="#B35900", ls="--", lw=1.6)
    c.text(-1.12, .021, "horizon", color="#0072B2", fontsize=8, va="center")
    c.text(.98, 6e-5, "warm bath,\nno horizon", color="#8A4400", fontsize=8, va="center", ha="center")
    c.set(xlim=(-1.25, 1.65), ylim=(1e-6, .4), xticks=[-1, 0, 1], xlabel=r"Energy given to field, $\omega/H$",
          ylabel=r"Dipole response $\mathcal{G}_{\rm d}/H^3$")
    letters((a, b, c), dx=-.30)
    return fig


def main():
    print("1. FREE FIELD")
    data, t = {}, np.linspace(0, 14, 141)
    for m2 in MASSES:
        u, psi = free_field(m2)
        d = np.gradient(psi, u[1] - u[0])
        f = lambda x: np.interp(x, u, d)
        S = np.array([entropy(u, d, x) for x in t])
        both = np.array([signal_to_noise(f, x) for x in t])
        data[m2] = (t, S, both[:, 0])
        D = exponent(m2)
        total = 8 * np.pi**2 * np.trapezoid(d * d, u)
        print(f" m^2={m2}: flux/energy {total / (2 * np.pi * killing_energy(m2)):.5f}")
        if m2 == 2.0:
            fine = np.arange(1.5, 2.0, .01)
            Sf = np.array([entropy(u, d, x) for x in fine])
            print(f"   S reaches zero at H tau = {fine[np.argmax(Sf < 1e-12 * S.max())]:.2f}")
            continue
        fine = np.arange(4, 14.001, .02)
        r = fit_rate(fine, np.array([entropy(u, d, x) for x in fine]), m2)
        print(f"   rate of S: median {r[0]:.4f}, range {r[1]:.4f} to {r[2]:.4f}; predicted 2 Delta = {2 * D:.4f}")
        for x in (0, 4, 8):
            i = np.argmin(abs(t - x))
            print(f"   H tau={x}: {lower(both[i, 0]):.3e} <= D <= {upper(both[i, 0]):.3e}   (Pinsker {np.sqrt(S[i] / 2):.3e})")
        if m2 < 2.25:
            b = np.interp(12, u, psi) * np.exp(D * 12)
            kap = np.sqrt(4 * np.pi * 2 / D) * gamma_fn(D + .5) / gamma_fn(D) * abs(b)
            print(f"   leading amplitude b={b:.4f}; delta(8)/prediction = {np.sqrt(both[80, 0]) * np.exp(8 * D) / kap:.4f}")
    for m2 in (0.5, 1.0, 4.0):
        print(f" m^2={m2}: one-particle norm from the patch {{:.5f}}, from the horizon {{:.5f}}".format(*one_particle_norms(m2)))
    for l in (1, 2):
        u, d = conformal_multipole(l)
        S0, S2 = (entropy(u, d, x) for x in (0., 2.))
        print(f" conformal scalar or Maxwell mode, l={l}: S(2)/S(0) = {S2 / S0:.1e}")
    figure_fields({m: tuple(v[:81] for v in data[m]) for m in MASSES}).savefig(HERE / "merging.png", bbox_inches="tight")

    print("2. OSCILLATOR MEMORY")
    sims, taus = {}, (.5, 1, 2, 5, 10)
    for (wr, gam), T in zip(MEMORIES, (90., 40.)):
        for eps in (.08, .04, .02):
            u, d = simulate_memory(wr, gam, eps, eps / 20, T)
            for H in (1., 0.):
                print(f"  wr={wr} gamma={gam} eps={eps} H={H:g}: simulation/formula at tau={taus}:",
                      [round(float(entropy(u, d, x, H) / S_memory(x, wr, gam, 1., -2 * gam, H=H)), 4) for x in taus])
        sims[wr, gam] = (u, d)
    for H in (1., .1, .01, 0.):
        print(f"  S for H={H:g} at tau=0,5,10,20:", np.round(S_memory(np.array([0, 5, 10, 20.]), 2., .1, 1., -.2, H=H), 3))
    for H in (1., 0.):
        f = memory_wave(2., .1, 1., -.2)
        for x in (0, 10, 20, 30):
            d2, S = signal_to_noise(f, x, H, u_max=x + 90, ds=.0005 if H == 0 else .002)
            print(f"  H={H:g} tau={x}: {lower(d2):.4f} <= D <= {upper(d2):.4f}; S {S:.4f} (closed form {S_memory(x, 2., .1, 1., -.2, H=H):.4f})")
    figure_memory(sims).savefig(HERE / "memory.png", bbox_inches="tight")
    tt = np.linspace(0, 20, 401)
    for wr, gam in ((2., .02), (2., .1), (1., .3), (.5, .05), (5., 1.)):
        r = S_memory_alone(tt, wr, gam) / S_memory(tt, wr, gam, 1., 0.)
        print(f"  memory alone / memory and field, wr={wr} gamma={gam}: {r.min():.2f} to {r.max():.2f}")
    print("  the same at tau=0, wr=0.3 gamma=1e-4:", round(float(S_memory_alone(0., .3, 1e-4) / S_memory(0., .3, 1e-4, 1., 0.)), 4))
    gam, wr = 2., 1.
    print("  overdamped slow rate, wr=1 gamma=2:", round(2 * (gam - np.sqrt(gam**2 - wr**2)), 5))

    print("3. TWO-LEVEL MEMORY")
    G = 2 * response(1e-9, 2.0)
    print("  Gamma/(g^2 H) at small gap:", round(G, 6), " 1/(2 pi^2) =", round(1 / (2 * np.pi**2), 6))
    for w in (1e-2, 1e-4, 1e-5, 1e-6, 0.):
        print(f"  g^2=1e-3, omega={w:g}: Gamma={1e-3 * G:.3e}, longest-lived record {slowest_rate(w, 1e-3 * G):.3e}")
    print("  massive field, zero-frequency response G(0)/H:", {m: float(f"{response(1e-9, m):.4g}") for m in (.5, 1., 2., 4., 9.)})
    for w in (-.7, 0., .5, 1.3):
        g = thermal(w) if w else 1 / (4 * np.pi**2)
        print(f"  dipole response at {w}: horizon {dipole_response_numeric(w):.6f} (formula {(w * w + 1) * g / 3:.6f}), "
              f"warm bath {dipole_response_numeric(w, False):.6f} (formula {w * w * g / 3:.6f})")
    print("  isotropic dipole, equal energies, decay rates/(g^2 H^3):", np.round(isotropic_dipole_rates(1 / (12 * np.pi**2)), 6),
          " 1/(3 pi^2) =", round(1 / (3 * np.pi**2), 6))

    print("4. REAL TIME SCALES")
    HL, hbar, kB, yr = 67.4e3 / 3.0856776e22 * np.sqrt(.685), 1.054571817e-34, 1.380649e-23, 3.15576e7
    x = np.log(2 * np.pi / (hbar * HL) / (2 * .01**2)) / 3
    TH = hbar * HL / (2 * np.pi * kB)
    print(f"  H_Lambda={HL:.3g}/s, temperature {TH:.2g} K; 1 J field record {x:.1f}/H = {x / HL / yr:.2g} yr; "
          f"2/Gamma={4 * np.pi**2 / HL / yr:.2g} g^-2 yr; 1 eV exponent {2 * np.pi * 1.602e-19 / (hbar * HL):.2g}; "
          f"2.7 K bath is faster by {2.725 / TH:.2g}")
    # Electron spin, coupling -mu_B sigma.B: rate 4 mu_B^2 G_B(0) = (2 alpha/3 pi) H^3/m_e^2.
    ratio = hbar * HL / (0.51099895e6 * 1.602176634e-19)
    print(f"  electron spin at equal energies: rate/H = {2 / 137.036 / (3 * np.pi) * ratio**2:.1e}")


if __name__ == "__main__":
    main()
