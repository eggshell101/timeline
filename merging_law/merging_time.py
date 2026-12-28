"""The law for matter: how long a body can rest in two places before the law merges it.

Code for "A law that merges the timelines of the whole world", Secs. VIII and IX.
Needs only NumPy.  law_figures.py imports its physics from here.

    python merging_time.py                                         the bodies of Table II
    python merging_time.py --mass 1e9                              a silica sphere of 1e9 u
    python merging_time.py --mass 1e7 --distance 50 --settling 1   other values, see --help

The range of the law is r = 100 nm, as in the paper.  SI units unless a name says otherwise.
"""
import argparse
from math import erf

import numpy as np

HBAR, AMU, M0, KEV = 1.054572e-34, 1.660539e-27, 1.672622e-27, 1.602177e-16
R = 1e-7                                            # range of the law in m
G0 = 1 / np.sqrt(2 * np.pi)                         # g(0) times tau for the Gaussian memory


# ---------------------------------------------------------------- the memory
def g(u, tau):
    """Gaussian memory with settling time tau."""
    return G0 / tau * np.exp(-(u / tau) ** 2 / 2)


def F(T, tau, v=0.0):
    """Merging function, Eq. (8): the memory integrated over all pairs of times in [0, T].

    v is the speed of the body through the resting field, across the line between the two places."""
    width = min(T, 12 * tau, 12 * R / v if v else np.inf)
    u = np.linspace(0, width, 4001)
    return 2 * np.trapezoid((T - u) * g(u, tau) * np.exp(-(v * u / (2 * R)) ** 2), u)


def F_exchanged(T, tau, exchanges):
    """Merging function when the two places are exchanged at equal intervals (Theorem 6).

    The sign changes at every exchange.  G'' = g for tau = 1 gives each pair of intervals exactly."""
    def G(x):
        return x / 2 * erf(x / np.sqrt(2)) + G0 * np.exp(-x ** 2 / 2)
    n = exchanges + 1
    h = T / tau / n
    return tau * sum((n - abs(k)) * (-1) ** k * (G((k + 1) * h) - 2 * G(k * h) + G((k - 1) * h))
                     for k in range(1 - n, n))


# ---------------------------------------------------------------- Gamma / lambda for several bodies
def compact(mass_u, d):
    """A body much smaller than r in two places at the distance d, Eq. (21)."""
    return (mass_u * AMU / M0) ** 2 * (1 - np.exp(-(d / (2 * R)) ** 2))


def sphere(mass, d, density=2200.0):
    """A homogeneous sphere: nucleons, radius in m, and Gamma / lambda for the distance d."""
    N = mass / M0
    a = (3 * mass / (4 * np.pi * density)) ** (1 / 3)
    q = np.linspace(1e-6, 12 / R, 20001)            # wave numbers in 1/m
    x = q * a
    form = np.where(x < 1e-3, 1.0, 3 * (np.sin(x) - x * np.cos(x)) / np.maximum(x, 1e-30) ** 3)
    weight = q ** 2 * np.exp(-(q * R) ** 2)
    part = np.trapezoid(weight * form ** 2 * (1 - np.sinc(q * d / np.pi)), q)
    return N, a, N ** 2 * part / np.trapezoid(weight, q)


def graphene_disk():
    """A graphene disk of 10 um radius.  Its two places do not overlap and lie many r apart."""
    sigma = 7.6e-7 / M0                             # nucleons per m^2
    return np.pi * 1e-5 ** 2 * sigma ** 2 * 4 * np.pi * R ** 2


def water(mass=1e-3):
    """A lump of water much larger than r, in two places that do not overlap."""
    return mass / M0 * (1000 / M0) * (4 * np.pi * R ** 2) ** 1.5


def table_ii(lam):
    """Merging rate Gamma in 1/s of the five bodies of Table II, for the rate lam per nucleon."""
    return {"cesium atom": lam * compact(132.9, np.inf),
            "sodium cluster, 172 kDa": lam * compact(172e3, 133e-9),
            "sphere, 1e9 u": lam * sphere(1e9 * AMU, 100e-9)[2],
            "graphene disk, 10 um": lam * graphene_disk(),
            "1 g of water": lam * water()}


def merging_time(rate, tau):
    """Time in s at which rate * F reaches 1 for a body at rest, by bisection on a log scale."""
    lo, hi = 1e-20, 1e30
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if rate * F(mid, tau) < 1 else (lo, mid)
    return lo


# ---------------------------------------------------------------- experiments
def upper_limits(tau):
    """Upper limits on lambda in 1/s for the settling time tau (Table I and Fig. 3)."""
    def gauss(omega):                               # 1 / g_hat(omega), cut off before it overflows
        return np.exp(np.minimum((omega * tau) ** 2 / 2, 600))

    # sodium clusters: 0.78 of the expected contrast after 0.983 m at 160 m/s
    T = 0.983 / 160
    sodium = np.log(1 / 0.78) / compact(172e3, 133e-9) / F(T, tau, v=160.0)
    # cesium: contrast 0.0286 +- 0.0100 after 70 s, from about 0.5; one-sided 95 % confidence
    cesium = np.log(0.5 / (0.0286 - 1.645 * 0.0100)) / compact(132.905, 1.9e-6) / F(70, tau)
    return {"x rays": 3.7e-17 * gauss(KEV / HBAR),
            "heat in solids": 3.3e-11 * (1 + (3000 * tau / R) ** 2 / 2) ** 2.5,
            "cantilever": 2.0e-10 * gauss(2 * np.pi * 3532.7),
            "LISA Pathfinder": 3.8e-9 * gauss(2 * np.pi * 1e-3),
            "sodium clusters": sodium,
            "cesium atoms": cesium}


def lower_limit(tau):
    """Smallest lambda in 1/s for which the graphene disk merges within 10 ms."""
    return 1 / graphene_disk() / F(1e-2, tau)


# ---------------------------------------------------------------- command line
def main():
    p = argparse.ArgumentParser(
        description="How long can a body rest in two places before the law merges it?")
    p.add_argument("--mass", type=float, help="mass of a sphere in u (default: print Table II)")
    p.add_argument("--distance", type=float, default=100, help="distance of the two places in nm")
    p.add_argument("--density", type=float, default=2200, help="density of the sphere in kg/m^3")
    p.add_argument("--rate", type=float, default=1e-12, help="rate lambda per nucleon in 1/s")
    p.add_argument("--settling", type=float, default=1e-3, help="settling time tau in s")
    a = p.parse_args()
    if min(1 if a.mass is None else a.mass, a.distance, a.density, a.rate, a.settling) <= 0:
        p.error("all values must be positive")

    lines = [f"lambda = {a.rate:g} /s, tau = {a.settling:g} s, r = 100 nm"]
    if a.mass is None:
        lines.append(f"{'body':<26s} {'Gamma (1/s)':>12s} {'merges after (s)':>17s}")
        for name, rate in table_ii(a.rate).items():
            lines.append(f"{name:<26s} {rate:12.2e} {merging_time(rate, a.settling):17.2e}")
    else:
        _, radius, factor = sphere(a.mass * AMU, a.distance * 1e-9, a.density)
        if max(radius, a.distance * 1e-9) > 2e-5:
            p.error("the radius of the sphere and the distance must stay below 20 micrometers")
        rate = a.rate * factor
        lines += [f"sphere of {a.mass:g} u, radius {radius * 1e9:.3g} nm, places {a.distance:g} nm apart",
                  f"Gamma = {rate:.2e} /s, merges after {merging_time(rate, a.settling):.2e} s"]

    top, low = upper_limits(a.settling), lower_limit(a.settling)
    name = min(top, key=top.get)
    lines.append(f"allowed at this tau: {low:.2e} < lambda < {top[name]:.2e} /s (limit from {name})")
    if a.rate < low:
        lines.append("this lambda is too small to merge a visible speck within 10 ms")
    elif a.rate > top[name]:
        lines.append("this lambda is excluded by experiment")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
