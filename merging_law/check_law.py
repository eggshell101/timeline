"""Checks the statements of "A law that merges the timelines of the whole world" on small systems.

Needs only NumPy.  Run:  python check_law.py
The noise is sampled, so averages carry a statistical error of about 1/sqrt(runs).
Units: hbar = 1, settling time tau = 1.
"""
from math import erf

import numpy as np

rng = np.random.default_rng(11)
dag = lambda a: np.conj(np.swapaxes(a, -1, -2))
G0 = 1 / np.sqrt(2 * np.pi)                       # g(0) for the Gaussian memory
DELAY = np.sqrt(2 / np.pi)                        # delay delta = 2 int u g(u) du


def g(u):
    return G0 * np.exp(-u ** 2 / 2)


def noise(runs, n, times, gamma, modes=80, wmax=7.0):
    """n independent stationary Gaussian fields with covariance gamma * g(t - s)."""
    dw = wmax / modes
    w = (np.arange(modes) + 0.5) * dw
    amp = np.sqrt(gamma * np.exp(-w ** 2 / 2) * dw / np.pi)
    a, b = rng.normal(size=(2, runs, n, modes)) * amp
    return a @ np.cos(np.outer(w, times)) + b @ np.sin(np.outer(w, times))      # runs, n, times


def F(t):
    """Double integral of g over [0, t]^2."""
    u = np.linspace(0, t, 4001)
    return 2 * np.trapezoid((t - u) * g(u), u)


def F_exchanged(t, theta):
    """The same with a sign that changes every theta, summed over pairs of intervals.

    G is a second antiderivative of g, so each pair of intervals has a closed form."""
    def G(x):
        return x / 2 * erf(x / np.sqrt(2)) + g(x)
    n = round(t / theta)
    return sum((n - abs(k)) * (-1) ** k * (G((k + 1) * theta) - 2 * G(k * theta) + G((k - 1) * theta))
               for k in range(1 - n, n))


def step(h, dt):
    """Evolution operator exp(-i h dt) from the eigenvalues of h."""
    e, v = np.linalg.eigh(h)
    return (v * np.exp(-1j * e * dt)[..., None, :]) @ dag(v)


def evolve(h, projections, psi, gamma, t, runs, steps, record=()):
    """State after t averaged over the runs, and the mean of H with its error at the recorded steps."""
    times = (np.arange(steps) + 0.5) * t / steps
    w = noise(runs, len(projections), times, gamma)
    states = np.broadcast_to(psi, (runs, len(psi))).copy()[..., None]
    out = {}
    for k in range(steps):
        v = np.einsum("ri,iab->rab", w[:, :, k], projections)
        states = step(h + v, t / steps) @ states
        if k + 1 in record:
            e = np.einsum("ra,ab,rb->r", states[..., 0].conj(), h, states[..., 0]).real
            out[k + 1] = (e.mean(), e.std() / np.sqrt(runs))
    return np.einsum("ra,rb->ab", states[..., 0], states[..., 0].conj()) / runs, out


def alternatives(sizes):
    d, out, k = sum(sizes), [], 0
    for s in sizes:
        p = np.zeros((d, d)); p[range(k, k + s), range(k, k + s)] = 1; out.append(p); k += s
    return np.array(out)


def random_h(d, scale=1.0):
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    a = (a + dag(a)) / 2
    return scale * a / np.linalg.norm(a, 2)


def random_psi(d):
    a = rng.normal(size=d) + 1j * rng.normal(size=d)
    return a / np.linalg.norm(a)


def main():
    print("Theorem 1: settled alternatives keep the factor exp(-Gamma F)")
    for sizes, gamma, t in [((1, 1, 1), 0.6, 2.0), ((2, 1), 0.3, 4.0), ((2, 2), 1.5, 1.0)]:
        P = alternatives(sizes)
        h = sum(p @ random_h(sum(sizes), 2) @ p for p in P)
        psi = random_psi(sum(sizes))
        rho, _ = evolve(h, P, psi, gamma, t, 12000, 40)
        free = step(h, t) @ psi
        r0 = np.outer(free, free.conj())
        diag = sum(p @ r0 @ p for p in P)
        want = diag + np.exp(-gamma * F(t)) * (r0 - diag)
        err = np.abs(rho - want).max()
        print(f"   {sizes}: factor {np.exp(-gamma * F(t)):.4f}, largest error of the average {err:.4f}")
        assert err < 0.02
    print("   F(t) for t = 0.2, 1, 5, 20: " + ", ".join(f"{F(t):.4f}" for t in (0.2, 1, 5, 20))
          + f"; t - delay at 20: {20 - DELAY:.4f}")

    print("Theorem 2: after any history, ||P_i rho P_j||_1 <= exp(-Gamma (F(t) - delay))")
    worst = -1
    for trial in range(6):
        sizes = [(1, 1), (1, 1, 1), (2, 1)][trial % 3]
        P, d, gamma = alternatives(sizes), sum(sizes), [0.4, 0.8][trial // 3]
        h1, h2 = random_h(d, 2), random_h(d, 2)
        settled = sum(p @ random_h(d, 2) @ p for p in P)
        dt, before, after, runs = 0.1, 40, 60, 6000
        times = (np.arange(before + after) + 0.5) * dt
        w = noise(runs, len(P), times, gamma)
        states = np.broadcast_to(random_psi(d), (runs, d)).copy()[..., None]
        for k, s in enumerate(times):                # the split forms under the same noise until k = before
            h = h1 + np.cos(s) * h2 if k < before else settled
            states = step(h + np.einsum("ri,iab->rab", w[:, :, k], P), dt) @ states
            if k >= before and (k + 1 - before) % 20 == 0:
                rho = np.einsum("ra,rb->ab", states[..., 0], states[..., 0].conj()) / runs
                size = max(np.linalg.norm(P[i] @ rho @ P[j], "nuc") for i in range(len(P)) for j in range(i))
                t = (k + 1 - before) * dt
                worst = max(worst, (size - 2 / np.sqrt(runs)) / np.exp(-gamma * (F(t) - DELAY)))
    print(f"   largest ratio interference / bound: {worst:.3f}")
    assert worst < 1

    print("Theorem 3: distance from the ordinary evolution <= Gamma F(t)")
    worst = -1
    for _ in range(20):
        sizes = [(1, 1), (1, 2), (1, 1, 1), (2, 2)][rng.integers(4)]
        gamma, t = rng.uniform(0.05, 0.6), rng.uniform(0.3, 2.5)
        h, psi = random_h(sum(sizes), rng.uniform(0.2, 4)), random_psi(sum(sizes))
        rho, _ = evolve(h, alternatives(sizes), psi, gamma, t, 2500, 40)
        free = step(h, t) @ psi
        dist = np.abs(np.linalg.eigvalsh(rho - np.outer(free, free.conj()))).sum() / 2
        worst = max(worst, dist / (gamma * F(t)))
    print(f"   largest ratio distance / bound: {worst:.3f}")
    assert worst < 1.05

    print("Theorem 4: energy change <= c_n Gamma (g(0) t + 1/2)")
    worst = -1
    for trial in range(16):
        n = [2, 2, 3, 4][trial % 4]
        sizes = tuple(rng.integers(1, 3, size=n))
        d = sum(sizes)
        gamma, t = rng.uniform(0.1, 1.5), 6.0
        h = random_h(d, [0.5, 1.0, 2.0, 30.0][trial // 4])
        e, v = np.linalg.eigh(h)
        steps = 120 if abs(e).max() < 5 else 600
        _, out = evolve(h, alternatives(sizes), v[:, 0], gamma, t, 1500 if steps == 120 else 400, steps,
                        record=(40, 80, 120, 600))
        for k, (mean, err) in out.items():
            tk = k * t / steps
            c = min(n / 2, 2)
            worst = max(worst, (abs(mean - e[0]) - 2 * err) / (c * gamma * (G0 * tk + 0.5)))
    print(f"   largest ratio change / bound: {worst:.3f}")
    assert worst < 1

    print("Theorem 5: price and delay, best two-level frequency (units hbar Gamma)")
    w = np.linspace(1e-4, 60, 600001)
    shapes = {                                   # name: (ghat, g(0), delay)
        "Gaussian": (np.exp(-w ** 2 / 2), G0, DELAY),
        "exponential": (1 / (1 + w ** 2), 0.5, 1.0),
        "triangle": (np.sinc(w / 2 / np.pi) ** 2, 1.0, 1 / 3)}
    x = np.linspace(1e-3, 20, 2000001)
    c = ((1 - np.cos(x)) / x).max()
    print(f"   constant max (1-cos x)/x = {c:.5f}, lower bound {1 / (8 * c):.4f} / delay")
    for name, (gh, g0, delay) in shapes.items():
        price = (w * gh / 2).max()
        print(f"   {name:<12s} price x delay = {price * delay:.4f},  price / upper bound = {price / g0:.3f}")
        assert 1 / (8 * c) <= price * delay and price <= g0
    # the weak-coupling price itself, from the noise average
    gamma, t = 0.05, 12.0
    h = np.diag([0.5, -0.5]).astype(complex)     # frequency 1 / tau, the best one for the Gaussian
    P = np.array([[[.5, .5], [.5, .5]], [[.5, -.5], [-.5, .5]]])
    _, out = evolve(h, P, np.array([0, 1.0 + 0j]), gamma, t, 20000, 120, record=(60, 120))
    slope = (out[120][0] - out[60][0]) / 6 / gamma
    r = gamma * np.exp(-0.5)                     # the two levels fill up at this rate
    want = np.exp(-0.5) / 2 * (np.exp(-6 * r) - np.exp(-12 * r)) / (6 * r)
    print(f"   Gaussian memory, power between t = 6 and 12: sampled {slope:.3f}, formula {want:.3f}")
    print(f"   (the power starts at {np.exp(-0.5) / 2:.3f} and falls as the upper level fills)")

    print("Theorem 6: the two alternatives are exchanged every theta")
    for theta in (3.0, 1.0, 0.5):
        k = np.arange(1, 200, 2)
        rate = 8 / np.pi ** 2 * (np.exp(-(k * np.pi / theta) ** 2 / 2) / k ** 2).sum()
        growth = (F_exchanged(24, theta) - F_exchanged(12, theta)) / 12
        print(f"   theta = {theta}: growth of F_theta per unit time {growth:.4e}, Eq. (22) {rate:.4e}")
        assert abs(growth / rate - 1) < 1e-3
    gamma, theta, t = 1.0, 1.0, 6.0
    times = (np.arange(600) + 0.5) * t / 600
    d = noise(10000, 2, times, gamma)
    s = np.sign(np.sin(np.pi * times / theta))
    contrast = np.cos(((d[:, 0] - d[:, 1]) * s).sum(1) * t / 600)
    err, want = contrast.std() / np.sqrt(len(contrast)), np.exp(-gamma * F_exchanged(t, theta))
    print(f"   contrast after 5 exchanges: sampled {contrast.mean():.4f} +- {err:.4f}, formula {want:.4f}")
    print(f"   contrast without exchanges: {np.exp(-gamma * F(t)):.4f}")
    assert abs(contrast.mean() - want) < 4 * err
    print("all statements hold")


if __name__ == "__main__":
    main()
