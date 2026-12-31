#!/usr/bin/env python3
"""
kerr_randers_medium.py

Verification script for "Anisotropic Randers-Finsler optical medium and
azimuthal mode splitting for equatorial Kerr geodesics".

Units G = c = M = 1 throughout; a is the dimensionless spin a_*.
Prograde = m > 0 (b > 0), retrograde = m < 0 (b < 0), with Re(omega) > 0.

What is checked
  [1] the Randers decomposition, symbolically (including the sign of g_phi)
  [2] throats R_+ and R_- against the Bardeen-Press-Teukolsky photon rings
  [3] ray tracing in the *tabulated flat-space medium* against exact Kerr null
      geodesics obtained from Carter's first-order equations
  [4] the near-horizon logarithmic spiral
  [5] fundamental Kerr quasinormal modes by Leaver's method (Table I)
  [6] scalar transmission through the l = 2, m = +-2 barriers (Fig. 1b)
  [7] the isotropic medium of the earlier note (Effective-Optical-Medium-Note),
      n = (R/r) sqrt(1 + 1/S^2), S = tau + r/sqrt(R^2 - r^2), against exact Kerr

Run:   python3 kerr_randers_medium.py            (about one minute)
Needs: numpy, scipy, sympy, matplotlib.  If the `qnm` package is installed it is
       used as an independent cross-check of the Leaver solver.
Writes results.txt, table1.tex, fig1.pdf and fig1.png to the working directory.
"""
import warnings
import numpy as np
from scipy.integrate import IntegrationWarning, quad, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar

# quad reports round-off near the horizon at the requested 1e-10; harmless here
warnings.filterwarnings("ignore", category=IntegrationWarning)

SPINS = [0.0, 0.5, 0.9, 0.956]
LOG = []


def say(*args):
    line = " ".join(str(x) for x in args)
    print(line, flush=True)
    LOG.append(line)


# ----------------------------------------------------------------------------
# Closed forms
# ----------------------------------------------------------------------------
def Delta(r, a):     return r * r - 2 * r + a * a
def C3(r, a):        return r**3 + a * a * r + 2 * a * a          # = r g_phiphi
def r_plus(a):       return 1 + np.sqrt(1 - a * a)
def r_minus(a):      return 1 - np.sqrt(1 - a * a)
def Omega_H(a):      return a / (2 * r_plus(a))
def g_phi(r, a):     return -2 * a / (r - 2)
def sqrt_hpp(r, a):  return r * np.sqrt(Delta(r, a)) / (r - 2)
def drift(r, a):     return 2 * a / C3(r, a)                      # varpi
def R_opt(r, a, s):  # optical radii; s=+1 regular for all r>r_+, s=-1 for r>2
    return C3(r, a) / (r * np.sqrt(Delta(r, a)) + s * 2 * a)
def Omega_pm(r, a, s):
    return drift(r, a) + s * r * np.sqrt(Delta(r, a)) / C3(r, a)
def r_ph(a, s):      return 2 * (1 + np.cos(2 / 3 * np.arccos(-s * a)))
def b_c(a, s):       return 0.5 * np.sqrt(r_ph(a, s)) * (r_ph(a, s) + 3)
def kappa(a, s):     return np.sqrt(3) / 2 * (r_ph(a, s) - 1) / np.sqrt(r_ph(a, s))


# ----------------------------------------------------------------------------
# [1] Symbolic check of the decomposition
# ----------------------------------------------------------------------------
def check_symbolic():
    import sympy as sp
    r, a = sp.symbols("r a", positive=True)
    dr, dp = sp.symbols("dr dphi", real=True)
    D = r**2 - 2 * r + a**2
    C = r**3 + a**2 * r + 2 * a**2
    gtt, gtp, grr, gpp = -(1 - 2 / r), -2 * a / r, r**2 / D, C / r
    hrr = r**3 / (D * (r - 2))
    hpp = r**2 * D / (r - 2)**2
    g = -2 * a / (r - 2)
    ds2 = lambda dt: gtt * dt**2 + 2 * gtp * dt * dp + grr * dr**2 + gpp * dp**2
    F = sp.sqrt(hrr * dr**2 + hpp * dp**2) + g * dp
    ok = {
        "ds^2 = 0 on dt = sqrt(h) + g_phi dphi": sp.simplify(sp.expand(ds2(F))) == 0,
        "1 - g_phi^2/h_phiphi = (r-2)C/(r^2 Delta)":
            sp.simplify(1 - g**2 / hpp - (r - 2) * C / (r**2 * D)) == 0,
        "R_+ R_- = C/(r-2)": sp.simplify(hpp - g**2 - C / (r - 2)) == 0,
        "Delta denominator (-2ar/Delta) solves ds^2 = 0":
            sp.simplify(sp.expand(ds2(sp.sqrt(hrr * dr**2 + hpp * dp**2)
                                      - 2 * a * r / D * dp))) == 0,
    }
    # ring identities: on r(r-3)^2 = 4a^2,  Delta = r(r-1)^2/4
    ok["Delta(r_ph) = r(r-1)^2/4"] = sp.simplify(
        D.subs(a**2, r * (r - 3)**2 / 4) - r * (r - 1)**2 / 4) == 0
    for k, v in ok.items():
        say(f"  {k:52s} {v}")


# ----------------------------------------------------------------------------
# [2] Flat-space maps:  lab radius rho(r) for the two forms of the medium
#     'R' Randers  : d ln rho/dr = sqrt(r(r-2))/Delta          (r > 2)
#     'Z' Zermelo  : d ln rho/dr = r^{3/2}/sqrt(Delta C3)      (r > r_+)
#     both normalised so that rho/r -> 1 at infinity
# ----------------------------------------------------------------------------
class Medium:
    """n(rho) and g_phi(rho) [Randers] or varpi(rho) [Zermelo] as splines on a
    flat plane.  After construction nothing in the ray tracer refers to r."""

    def __init__(self, a, form, rmax=4000.0, npts=16000):
        self.a, self.form = a, form
        r0 = 2.0 if form == "R" else r_plus(a)
        if form == "R":
            slope = lambda r: np.sqrt(r * (r - 2)) / Delta(r, a)
        else:
            slope = lambda r: r**1.5 / np.sqrt(Delta(r, a) * C3(r, a))
        # r = r0 + x^2 removes the inverse-square-root endpoint
        xmin = 3e-5 if form == "Z" else 2e-2
        x = np.geomspace(xmin, np.sqrt(rmax - r0), npts)
        r = r0 + x * x
        integrand = lambda xx: 2 * xx * slope(r0 + xx * xx)
        gx, gw = np.polynomial.legendre.leggauss(12)
        seg = np.array([0.5 * (x[i + 1] - x[i]) * np.dot(
            gw, integrand(0.5 * (x[i + 1] - x[i]) * gx + 0.5 * (x[i + 1] + x[i])))
            for i in range(npts - 1)])
        tail = quad(lambda u: (slope(1 / u) - u) / u**2, 1e-9, 1 / r[-1])[0]
        lnrho = np.log(r[-1]) - tail - np.concatenate(
            [np.cumsum(seg[::-1])[::-1], [0.0]])
        rho = np.exp(lnrho)
        if form == "R":
            n, w = sqrt_hpp(r, a) / rho, g_phi(r, a)
        else:
            n, w = C3(r, a) / (r * np.sqrt(Delta(r, a))) / rho, drift(r, a)
        # n diverges at the inner edge in both forms, so spline 1/n
        self._inv = CubicSpline(rho, 1 / n)
        self.n = lambda q: 1 / self._inv(q)
        self._dinv = self._inv.derivative()
        self.w = CubicSpline(rho, w)
        self.dw = self.w.derivative()
        self.rho_of_x = CubicSpline(x, rho)
        self.x_of_rho = CubicSpline(rho, x)
        self.r0, self.rho_min, self.rho_max = r0, rho[0], rho[-1]
        self.slope = slope

    def rho_of_r(self, r):  return float(self.rho_of_x(np.sqrt(r - self.r0)))
    def r_of_rho(self, q):  return self.r0 + self.x_of_rho(q)**2

    # --- Hamilton's equations on the flat plane (x, y, kx, ky), omega = 1 ---
    def rhs(self, t, s):
        x, y, kx, ky = s
        q = np.hypot(x, y)
        ex, ey = x / q, y / q                     # radial unit vector
        px, py = -ey, ex                          # azimuthal unit vector
        inv, dinv, w, dw = self._inv(q), self._dinv(q), self.w(q), self.dw(q)
        if self.form == "R":
            # H = [|k - g|^2/n^2 - 1]/2 with g = (g_phi/rho) phi_hat
            gm = w / q
            dgm = dw / q - w / q**2
            Kx, Ky = kx - gm * px, ky - gm * py
            K2, Kp, Kr = Kx * Kx + Ky * Ky, Kx * px + Ky * py, Kx * ex + Ky * ey
            vx, vy = Kx * inv**2, Ky * inv**2
            # force = -dH/dx at fixed k
            fr = -(K2 * inv * dinv - inv**2 * Kp * dgm)
            # d(phi_hat)/dphi = -e_r  contributes along phi_hat
            fp = -(inv**2 * gm * Kr) / q
            return [vx, vy, fr * ex + fp * px, fr * ey + fp * py]
        # Zermelo: omega = |k|/n + varpi (x ky - y kx)
        kk = np.hypot(kx, ky)
        m = x * ky - y * kx
        vx = kx / kk * inv - w * y
        vy = ky / kk * inv + w * x
        fr = -(kk * dinv + m * dw)
        return [vx, vy, fr * ex - w * ky, fr * ey + w * kx]

    def trace(self, b, r_start, r_stop=None, tmax=4000.0, rtol=1e-11):
        """Shoot inwards from r_start with omega = 1, k_phi = b."""
        q = self.rho_of_r(r_start)
        if self.form == "R":
            kr2 = self.n(q)**2 - ((b - self.w(q)) / q)**2
        else:
            kr2 = (self.n(q) * (1 - b * self.w(q)))**2 - (b / q)**2
        s0 = [q, 0.0, -np.sqrt(kr2), b / q]
        stop_q = self.rho_of_r(r_stop) if r_stop else self.rho_min * 1.0001
        ev1 = lambda t, s: np.hypot(s[0], s[1]) - stop_q
        ev2 = lambda t, s: np.hypot(s[0], s[1]) - q * 1.0000001
        ev1.terminal = ev2.terminal = True
        ev1.direction, ev2.direction = -1, 1
        sol = solve_ivp(self.rhs, [0, tmax], s0, method="DOP853", rtol=rtol,
                        atol=1e-12, events=[ev1, ev2], max_step=5.0)
        rho = np.hypot(sol.y[0], sol.y[1])
        phi = np.unwrap(np.arctan2(sol.y[1], sol.y[0]))
        return sol, rho, phi


# ----------------------------------------------------------------------------
# Exact Kerr equatorial null geodesics (Carter), E = 1, L = b
# ----------------------------------------------------------------------------
def carter_R(r, a, b):    # = (r^2+a^2-ab)^2 - Delta (b-a)^2
    return r * (r**3 - (b * b - a * a) * r + 2 * (b - a)**2)
def carter_num(r, a, b):  # r^2 dphi/dlambda
    return (b - a) + a * (r * r + a * a - a * b) / Delta(r, a)
def carter_dphi(r, a, b): # -dphi/dr on the ingoing leg
    return carter_num(r, a, b) / np.sqrt(carter_R(r, a, b))


def turning_point(a, b):
    """Outermost root of the radial potential, or None if the ray plunges."""
    s = 1 if b > 0 else -1
    if abs(b) <= b_c(a, s):
        return None
    return brentq(lambda r: r**3 - (b * b - a * a) * r + 2 * (b - a)**2,
                  r_ph(a, s) * (1 + 1e-9), 500.0, xtol=1e-15, rtol=1e-15)


def kerr_phi(a, b, r_from, r_to, rt=None):
    """Azimuth swept between r_from > r_to on the ingoing leg."""
    gauss = lambda f, ps: sum(quad(f, p, q, epsabs=1e-11, epsrel=1e-10, limit=400)[0]
                              for p, q in zip(ps[:-1], ps[1:]))
    if rt is not None:
        # R = r (r - rt)(r^2 + rt r + rt^2 - b^2 + a^2);  r = rt + y^2
        def f(y):
            r = rt + y * y
            return 2 * carter_num(r, a, b) / np.sqrt(
                r * (r * r + rt * r + rt * rt - b * b + a * a))
        lo, hi = np.sqrt(max(r_to - rt, 0.0)), np.sqrt(r_from - rt)
        return gauss(f, [lo] + [p for p in (.03, .1, .3, 1, 3) if lo < p < hi] + [hi])
    rp = r_plus(a)
    f = lambda z: np.exp(z) * carter_dphi(rp + np.exp(z), a, b)
    return gauss(f, np.linspace(np.log(r_to - rp), np.log(r_from - rp), 25))


# ----------------------------------------------------------------------------
# [5] Leaver's continued fraction for Kerr (radial) + spectral angular solver
# ----------------------------------------------------------------------------
def angular_A(s, m, c, nl=None):
    """Lowest separation constant A_lm (l = l_min) of the spin-weighted
    spheroidal equation; A -> l(l+1) - s(s+1) as c = a omega -> 0."""
    lmin = max(abs(m), abs(s))
    nl = nl or int(14 + 2 * abs(c))
    ls = np.arange(lmin, lmin + nl + 2)
    X = np.zeros((nl + 2, nl + 2), complex)
    for i, l in enumerate(ls):
        X[i, i] = -m * s / (l * (l + 1.0)) if l > 0 else 0.0
        if i + 1 < nl + 2:
            L = l + 1.0
            X[i, i + 1] = X[i + 1, i] = np.sqrt(
                (L * L - m * m) * (L * L - s * s) / (L * L * (4 * L * L - 1)))
    M = np.diag(ls * (ls + 1.0) - s * (s + 1.0)) - c * c * (X @ X) + 2 * c * s * X
    ev = np.linalg.eigvals(M[:nl, :nl])
    return ev[np.argmin(ev.real)]


def leaver_F(omega, a, s, m, N=None):
    """Leaver (1985) radial continued fraction; his units are 2M = 1."""
    A = angular_A(s, m, a * omega)
    w, q = 2 * omega, a / 2
    b = np.sqrt(1 - 4 * q * q)
    k = w / 2 - q * m
    c0 = 1 - s - 1j * w - (2j / b) * k
    c1 = -4 + 2j * w * (2 + b) + (4j / b) * k
    c2 = s + 3 - 3j * w - (2j / b) * k
    c3 = (w * w * (4 + 2 * b - q * q) - 2 * q * m * w - s - 1 + (2 + b) * 1j * w - A
          + ((4 * w + 2j) / b) * k)
    c4 = s + 1 - 2 * w * w - (2 * s + 3) * 1j * w - ((4 * w + 2j) / b) * k
    N = N or 800
    f = 0.0
    n = np.arange(N + 1)
    al = n * n + (c0 + 1) * n + c0
    be = -2.0 * n * n + (c1 + 2) * n + c3
    ga = n * n + (c2 - 3) * n + c4 - c2 + 2
    for j in range(N, 0, -1):
        f = ga[j] / (be[j] - al[j] * f)
    return be[0] - al[0] * f


def secant(F, x0, tol=1e-11, itmax=60):
    x1 = x0 * (1 + 1e-5)
    f0, f1 = F(x0), F(x1)
    for _ in range(itmax):
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        x0, f0, x1 = x1, f1, x2
        if abs(x1 - x0) < tol * abs(x1):
            return x1
        f1 = F(x1)
    raise RuntimeError("no convergence")


# Schwarzschild fundamental modes, used only as starting guesses for l = 2
_GUESS = {(-2, 2): 0.37367 - 0.08896j, (0, 2): 0.48364 - 0.09676j}


def qnm_track(s, l, sign, spins):
    """Follow the n = 0, l = |m| mode from a = 0; returns {a: omega}."""
    m = sign * l
    guess = _GUESS.get((s, l))
    if guess is None:
        L = l + 0.5
        beta = 1 - s * s
        guess = (L + (beta / 3 - 5 / 144 - 115 / 432) / L - 0.5j) / np.sqrt(27)
    grid = np.unique(np.round(np.concatenate(
        [np.arange(0, 0.9, 0.05), np.arange(0.9, max(spins) + 1e-9, 0.01), spins]), 6))
    eik = lambda a: (l + 0.5 * kappa(a, sign)) / b_c(a, sign)
    out, w_prev, a_prev = {}, guess, 0.0
    for a in grid[grid <= max(spins) + 1e-12]:
        w = secant(lambda z: leaver_F(z, a, s, m), w_prev + eik(a) - eik(a_prev))
        w_prev, a_prev = w, a
        for sp in spins:
            if abs(sp - a) < 1e-9:
                out[sp] = w
    return out


# ----------------------------------------------------------------------------
# [6] Scalar transmission factor in Kerr (s = 0)
# ----------------------------------------------------------------------------
def transmission(omega, a, m, rfar=None):
    """T = 1 - |R|^2 for l = |m|; negative T is superradiant amplification.
    Returns (T from reflection, T from horizon flux)."""
    rp, rm = r_plus(a), r_minus(a)
    lam = angular_A(0, m, a * omega).real + (a * omega)**2 - 2 * a * m * omega
    K = lambda r: (r * r + a * a) * omega - a * m
    Kp = K(rp)
    zi = -22.0
    rfar = rfar or max(400.0, 200.0 / omega)
    zf = np.log(rfar - rp)

    def rhs(z, y):
        e = np.exp(z); r = rp + e
        return [y[1] / (r - rm), -(K(r)**2 / (r - rm) - lam * e) * y[0]]
    sol = solve_ivp(rhs, [zi, zf], [1.0 + 0j, -1j * Kp], method="DOP853",
                    rtol=1e-10, atol=1e-13)
    r = rfar; D = Delta(r, a); s2 = r * r + a * a
    R, DR = sol.y[0, -1], sol.y[1, -1]                       # R and Delta R'
    u = np.sqrt(s2) * R
    du = (DR * s2 + r * D * R) / s2**1.5                     # du/dr_*

    def Q(r):
        D = Delta(r, a); s2 = r * r + a * a
        G = r * D / s2**2
        dG = (D + r * (2 * r - 2)) / s2**2 - 4 * r * r * D / s2**3
        return (K(r)**2 - lam * D) / s2**2 - G * G - dG * D / s2
    q = np.sqrt(Q(r)); h = 1e-3 * r
    dq = (np.sqrt(Q(r + h)) - np.sqrt(Q(r - h))) / (2 * h) * D / s2
    up = du + 0.5 * dq / q * u
    inc = 0.5 * (np.sqrt(q) * u + 1j * up / np.sqrt(q))      # e^{-i theta}
    ref = 0.5 * (np.sqrt(q) * u - 1j * up / np.sqrt(q))      # e^{+i theta}
    return 1 - abs(ref / inc)**2, Kp / abs(inc)**2


# ----------------------------------------------------------------------------
def main():
    say("[1] Randers decomposition (sympy)")
    check_symbolic()

    say("\n[2] Throats, critical impact parameters, polar factor, horizon limits")
    say("  a      branch  r_ph       b_c        kappa      r_num-r_ph   R_num-b_c   inside r<2")
    for a in SPINS:
        for s in (1, -1):
            lo = r_plus(a) * 1.0001 if s == 1 else max(2.0001, r_plus(a))
            res = minimize_scalar(lambda r: R_opt(r, a, s), bounds=(lo, 8), method="bounded",
                                  options=dict(xatol=1e-11))
            say(f"  {a:5.3f}  {'pro ' if s>0 else 'ret '}   {r_ph(a,s):.7f}  {b_c(a,s):.7f}  "
                f"{kappa(a,s):.6f}   {res.x-r_ph(a,s):+.1e}     {res.fun-b_c(a,s):+.1e}    "
                f"{r_ph(a,s) < 2}")
        if a > 0:
            say(f"         Omega_H = {Omega_H(a):.6f}  1/R_+(r_+) = "
                f"{1/R_opt(r_plus(a)*(1+1e-13),a,1):.6f}  Omega_H b_c+ = {Omega_H(a)*b_c(a,1):.4f}"
                f"  tau = {a/np.sqrt(1-a*a):.4f}")
    dol = max(abs((1 - 2 * x) / np.sqrt(1 - x * x) - kappa(a, s))
              for a in np.linspace(0, .99, 100) for s in (1, -1) for x in [s * a / b_c(a, s)])
    say(f"  kappa equals Dolan's (1-2x)/sqrt(1-x^2), x = a/b: max difference {dol:.1e}")
    acrit = brentq(lambda a: Omega_pm(r_ph(a, 1), a, -1) - Omega_pm(r_ph(a, -1), a, 1), .8, .95)
    say(f"  prograde ring crosses r = 2 at a = {brentq(lambda a: r_ph(a,1)-2, .5, .9):.6f}"
        f"   (1/sqrt2 = {1/np.sqrt(2):.6f})")
    say(f"  one rigidly rotating Randers frame can hold both rings only for a < {acrit:.4f}")

    say("\n[3] Ray tracing on the flat plane vs exact Kerr geodesics (max |delta phi| in rad)")
    say("  form  a      b/b_c     fate      winding/2pi   max|dphi|    max|identity-1|")
    r0 = 100.0
    worst = {"R": 0.0, "Z": 0.0}
    rays, spiral = {}, []
    for a in SPINS:
        med = {f: Medium(a, f) for f in "RZ"}
        for f in "RZ":
            for s in (1, -1):
                for fac in (1.001, 1.2, 0.98):
                    b = s * fac * b_c(a, s)
                    rt = turning_point(a, b)
                    r_stop = (2.05 if f == "R" else r_plus(a) + 1e-7)
                    # the static form is only used where it exists: r > 2
                    if f == "R" and rt is not None and rt < 2.05:
                        rt_use = None
                    else:
                        rt_use = rt
                    sol, rho, phi = med[f].trace(b, r0, None if rt_use else r_stop)
                    r = med[f].r_of_rho(rho)
                    iturn = np.argmin(rho) if rt_use else len(rho) - 1
                    idx = np.unique(np.linspace(1, iturn - (2 if rt_use else 0), 14).astype(int))
                    err = [abs(phi[i] - kerr_phi(a, b, r0, r[i], rt)) for i in idx]
                    if rt_use:   # full deflection as well
                        full = 2 * kerr_phi(a, b, r0, rt, rt)
                        err.append(abs(phi[-1] - full))
                    e = max(err); worst[f] = max(worst[f], e)
                    # generalised spiral identity  n rho = |b - g| sqrt(1 + 1/S^2)
                    ident = 0.0
                    if f == "R":
                        for i in idx:
                            S = carter_dphi(r[i], a, b) / med[f].slope(r[i])
                            lhs = med[f].n(rho[i]) * rho[i]
                            ident = max(ident, abs(abs(b - med[f].w(rho[i]))
                                                   * np.sqrt(1 + 1 / S**2) / lhs - 1))
                    fate = "scatters" if rt_use else ("plunges" if rt is None else "to r=2.05")
                    say(f"  {f}     {a:5.3f}  {s*fac:+.3f}    {fate:9s}  {phi[-1]/2/np.pi:+8.3f}"
                        f"     {e:.1e}" + (f"      {ident:.1e}" if f == "R" else ""))
                    if f == "Z" and rt is None and a > 0:
                        z = np.log(r - r_plus(a))
                        sel = (z < np.log(1e-5)) & (z > np.log(1.1e-7))
                        slope = np.polyfit(z[sel], phi[sel], 1)[0]
                        spiral.append((a, s, slope, -0.5 * a / np.sqrt(1 - a * a)))
    say(f"  worst case: Randers form {worst['R']:.1e} rad, Zermelo form {worst['Z']:.1e} rad")

    say("\n[4] Near-horizon spiral d phi/d ln(r - r_+) (plunging rays)")
    for a, s, num, th in spiral:
        say(f"  a={a:5.3f} {'pro' if s>0 else 'ret'}  medium {num:+.6f}   -tau/2 {th:+.6f}")

    say("\n[5] Fundamental l = |m| quasinormal modes, M Re(omega)")
    ls = [2, 5, 10, 20, 40]
    Q = {}
    for s in (0, -1, -2):
        for l in ls:
            for sg in (1, -1):
                for a, w in qnm_track(s, l, sg, SPINS).items():
                    Q[s, l, sg, a] = w
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import qnm as _q
            dmax, cnt, fail = 0.0, 0, 0
            for s in (0, -1, -2):
                for l in (2, 5, 10):
                    for sg in (1, -1):
                        try:
                            seq = _q.modes_cache(s=s, l=l, m=sg * l, n=0)
                            for a in SPINS:
                                dmax = max(dmax, abs(seq(a=a)[0] - Q[s, l, sg, a])); cnt += 1
                        except Exception:      # qnm's own root finder gave up
                            fail += 1
            say(f"  cross-check against the qnm package: {cnt} modes, max |d omega| = {dmax:.1e}"
                f" ({fail} sequences unavailable)")
    except ImportError:
        say("  (qnm package not installed: cross-check skipped)")

    e0 = lambda s, l, sg, a: (l / b_c(a, sg)) / Q[s, l, sg, a].real - 1
    e1 = lambda s, l, sg, a: ((l + 0.5 * kappa(a, sg)) / b_c(a, sg)) / Q[s, l, sg, a].real - 1

    def extrap(e, s, sg, a):       # Richardson in 1/l through l = 5, 10, 20, 40
        L = np.array([5, 10, 20, 40.0])
        return np.polyfit(1 / L, [e(s, int(l), sg, a) for l in L], 3)[-1]
    say("  a      br   s   " + "".join(f"l={l:<3d} omega_R    e0%     e1%    " for l in ls) + " l->inf e0%")
    big = 0.0
    for a in SPINS:
        for sg in (1, -1):
            for s in (0, -1, -2):
                x = extrap(e0, s, sg, a); big = max(big, abs(x))
                say(f"  {a:5.3f}  {'+' if sg>0 else '-'}  {s:+d}  " + "".join(
                    f"{Q[s,l,sg,a].real:10.6f} {100*e0(s,l,sg,a):+7.2f} {100*e1(s,l,sg,a):+7.3f}    "
                    for l in ls) + f"  {100*x:+.4f}")
    say(f"  largest extrapolated |e0(l->inf)| = {100*big:.4f} %")
    say("  measured l*e0 at l = 40 against -kappa/2 (s = 0):")
    for a in SPINS:
        for sg in (1, -1):
            say(f"    a={a:5.3f} {'+' if sg>0 else '-'}  {40*e0(0,40,sg,a):+.4f}   {-kappa(a,sg)/2:+.4f}")
    say("  splitting Re(omega_+) - Re(omega_-), medium (with polar term) vs exact")
    for a in SPINS[1:]:
        for s in (0, -1, -2):
            row = []
            for l in (2, 5, 10):
                ex = Q[s, l, 1, a].real - Q[s, l, -1, a].real
                m0 = l / b_c(a, 1) - l / b_c(a, -1)
                m1 = (l + .5 * kappa(a, 1)) / b_c(a, 1) - (l + .5 * kappa(a, -1)) / b_c(a, -1)
                row.append(f"l={l}: {ex:.5f} ({100*(m0/ex-1):+.2f}%, {100*(m1/ex-1):+.2f}%)")
            say(f"    a={a:5.3f} s={s:+d}  " + "   ".join(row))

    # ---- LaTeX body of Table I
    rows = []
    for a in SPINS:
        for sg in ((1,) if a == 0 else (1, -1)):
            for s in (-1, -2):
                br = r"\pm" if a == 0 else ("+" if sg > 0 else "-")
                head = (f"{a:g} & ${br}$ & {r_ph(a,sg):.4f} & {b_c(a,sg):.4f} & "
                        f"{kappa(a,sg):.4f}" if s == -1 else " & & & & ")
                cells = " & ".join(
                    f"{Q[s,l,sg,a].real:.4f} & ${100*e0(s,l,sg,a):+.1f}$ & ${100*e1(s,l,sg,a):+.2f}$"
                    for l in (2, 5, 10))
                rows.append(f"{head} & ${s}$ & {cells} & {100*abs(extrap(e0, s, sg, a)):.3f}")
    with open("table1.tex", "w") as fh:        # small gap after each s = -2 row
        fh.write("".join(q + (r" \\[1pt]" if i % 2 else r" \\") + "\n"
                         for i, q in enumerate(rows[:-1])) + rows[-1] + "%\n")

    say("\n[6] Scalar transmission, l = 2, m = +-2, a = 0.956")
    a = 0.956
    half, freqs = {}, np.linspace(0.04, 1.2, 233)
    T = {}
    dev = 0.0
    for sg in (1, -1):
        v = np.array([transmission(w, a, 2 * sg) for w in freqs])
        T[sg] = v[:, 0]
        dev = max(dev, np.abs(v[:, 0] - v[:, 1]).max())
        half[sg] = brentq(lambda w: transmission(w, a, 2 * sg)[1] - .5, .2, 1.1, xtol=1e-7)
        say(f"  {'pro' if sg>0 else 'ret'}: T = 1/2 at M omega = {half[sg]:.4f};  medium ring "
            f"|m|/b_c = {2/b_c(a,sg):.4f};  with polar term {(2+.5*kappa(a,sg))/b_c(a,sg):.4f};  "
            f"Re omega_QNM(s=0) = {Q[0,2,sg,a].real:.4f}, (s=-2) = {Q[-2,2,sg,a].real:.4f}")
    say(f"  flux balance |T_refl - T_horizon| < {dev:.1e}")
    mO = 2 * Omega_H(a)
    ws = np.linspace(0.3, mO * 0.9995, 60)
    amp = [transmission(w, a, 2)[1] for w in ws]
    say(f"  superradiant threshold m Omega_H = {mO:.4f};  max amplification "
        f"{-100*min(amp):.3f} % at M omega = {ws[int(np.argmin(amp))]:.3f}")
    say(f"  sign check: T(+2) at 0.99 mOmega_H = {transmission(.99*mO,a,2)[1]:+.2e}, "
        f"at 1.01 mOmega_H = {transmission(1.01*mO,a,2)[1]:+.2e}")
    say(f"  Hz for 10 Msun: f = {1/(2*np.pi*10*4.925490947e-6):.1f} Hz x M omega")

    say("\n[7] The isotropic medium of the earlier note against exact Kerr")
    compare_isotropic(Q)

    make_figure(a, freqs, T, half)
    with open("results.txt", "w") as fh:
        fh.write("\n".join(LOG) + "\n")


def compare_isotropic(Q):
    """n(r) = (R/r) sqrt(1+1/S^2), S = tau + r/sqrt(R^2-r^2), R = sqrt(27) M."""
    R = np.sqrt(27)
    tau = lambda a: a / np.sqrt(1 - a * a)
    nr = lambda x, a: np.sqrt(1 + 1 / (tau(a) + x / np.sqrt(1 - x * x))**2)   # n r / R, x = r/R

    # rays: k = (kr, m) in the isotropic medium, both senses -> mirror images
    def twist(a, sgn):
        f = lambda u: sgn / np.sqrt(nr(np.exp(-u), a)**2 - 1)                 # dtheta/du, u = ln(R/r)
        return quad(f, 12, 16)[0] / 4
    say("  twist per ln(distance) for light sent in with (+) and against (-) the spin")
    say("  a       tau        isotropic +   isotropic -   Kerr b=+0.98b_c+   Kerr b=-0.98b_c-")
    for a in SPINS[1:]:
        rp = r_plus(a)
        k = []
        for b in (0.98 * b_c(a, 1), -0.98 * b_c(a, -1)):
            f = lambda z: np.exp(z) * carter_dphi(rp + np.exp(z), a, b)
            z1, z2 = np.log(1e-9), np.log(1e-8)
            k.append(2 * quad(f, z1, z2)[0] / (z2 - z1))                      # ln(distance) = z/2
        say(f"  {a:5.3f}  {tau(a):.6f}   {twist(a,1):+.6f}     {twist(a,-1):+.6f}     "
            f"{k[0]:+.6f}           {k[1]:+.6f}")

    say("  widths and frequencies (units of M and of f_m = |m|c/2 pi sqrt27 M)")
    say("  a      guide R/a   Kerr c/Omega_H = 2r_+/a   f_guide: a   Kerr mOmega_H   "
        "f_+    f_-    (f_+ - f_-)/2 over 2a/sqrt27")
    for a in [0.01] + SPINS[1:]:
        say(f"  {a:5.3f}  {R/a:9.4f}   {2*r_plus(a)/a:9.4f}                 {a:.4f}       "
            f"{Omega_H(a)*R:.4f}          {R/b_c(a,1):.4f} {R/b_c(a,-1):.4f} "
            f"{(R/b_c(a,1)-R/b_c(a,-1))/2/(2*a/R):.5f}")
    say(f"  slow spin: shift of the ring rate over the frame-dragging rate at 3M: "
        f"{(1/b_c(1e-4,1)-1/b_c(1e-4,-1))/2/drift(3.0,1e-4):.6f}")
    say("  a = 0 rows of Table I in units of c/R (earlier note, Table II: 2.3777, 5.4451, 10.4713): "
        + ", ".join(f"{Q[-1,l,1,0.0].real*R:.4f}" for l in (2, 5, 10)))

    GM = 4.2996e6 * 4.925490947e-6                                            # Sgr A*, seconds
    ag = 1 / np.sqrt(1 + (2 * np.log((1 + 5**.5) / 2) / np.pi)**2)
    say(f"  Sgr A* (4.2996e6 Msun): time once around at sqrt27 GM/c^2: {2*np.pi*R*GM/60:.2f} min")
    for a in (0.5, 0.9, ag):
        say(f"    spin {a:.4f}: with the spin {2*np.pi*b_c(a,1)*GM/60:.2f} min, against it "
            f"{2*np.pi*b_c(a,-1)*GM/60:.2f} min; harmonics x {R/b_c(a,1):.3f} and x {R/b_c(a,-1):.3f}")


def make_figure(a, freqs, T, half):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "font.size": 9, "axes.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    CP, CR, INK, MUTE = "#257de0", "#f47230", "#191919", "#666666"
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.35))
    A = ax[0]
    A.axvspan(r_plus(a), 2, color="#000000", alpha=0.055, lw=0)
    r = np.linspace(r_plus(a) + 1e-9, 9, 3000)
    A.plot(r, R_opt(r, a, 1), color=CP, lw=1.7, label=r"prograde $R_+$")
    r2 = np.linspace(2.02, 9, 3000)
    A.plot(r2, R_opt(r2, a, -1), color=CR, lw=1.7, ls=(0, (5, 1.6)), label=r"retrograde $R_-$")
    for s, c in ((1, CP), (-1, CR)):
        A.plot(r_ph(a, s), b_c(a, s), "o" if s > 0 else "s", color=c, ms=5.5, mec="white", mew=0.9, zorder=5)
    A.annotate(rf"$r_{{\rm ph,+}}={r_ph(a,1):.3f}$" + "\n" + rf"$b_{{c,+}}={b_c(a,1):.3f}$",
               (r_ph(a, 1), b_c(a, 1)), xytext=(2.55, 1.15), color=INK, fontsize=8,
               arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTE, shrinkB=4))
    A.annotate(rf"$r_{{\rm ph,-}}={r_ph(a,-1):.3f}$" + "\n" + rf"$b_{{c,-}}={b_c(a,-1):.3f}$",
               (r_ph(a, -1), b_c(a, -1)), xytext=(4.0, 9.2), color=INK, fontsize=8, ha="center",
               arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTE, shrinkB=4))
    A.text(1.66, 12.6, "ergoregion", fontsize=7.5, color=MUTE, ha="center", va="top", rotation=90)
    A.set(xlim=(r_plus(a), 9), ylim=(0, 13), yticks=[0, 3, 6, 9, 12], xlabel=r"$r/M$", ylabel=r"optical radius $R_\pm/M$")
    A.legend(frameon=False, loc="lower right", fontsize=8, handlelength=2.4)
    A.set_title(r"(a)", loc="left", fontsize=9)
    B = ax[1]
    B.axhline(0, color="#bbbbbb", lw=0.6)
    B.plot(freqs, T[-1], color=CR, lw=1.7, ls=(0, (5, 1.6)), label=r"retrograde $m=-2$")
    B.plot(freqs, T[1], color=CP, lw=1.7, label=r"prograde $m=+2$")
    for s, c in ((1, CP), (-1, CR)):
        x = 2 / b_c(a, s)
        B.plot([x, x], [0, 1.0], color=MUTE, lw=0.7, ls=":")
        B.text(x, 1.03, rf"$2/b_{{c,{'+' if s>0 else '-'}}}$", fontsize=8, color=INK, ha="center")
    mO = 2 * Omega_H(a)
    B.plot([mO], [0], marker="v", ms=5, color=INK, mec="white", mew=0.6, zorder=6)
    B.text(mO - 0.015, 0.05, r"$m\Omega_H$", fontsize=8, color=INK, ha="right")
    B.set(xlim=(0, 1.1), ylim=(-0.03, 1.12), xlabel=r"$2\pi M f=M\omega$",
          ylabel=r"transmitted share $T_{2,\pm}$")
    B.text(0.27, 0.60, "retrograde\n$m=-2$", fontsize=8.5, color=INK, ha="right", va="center")
    B.text(0.765, 0.60, "prograde\n$m=+2$", fontsize=8.5, color=INK, ha="right", va="center")
    B.set_title(r"(b)", loc="left", fontsize=9)
    fig.tight_layout(pad=0.4, w_pad=1.8)
    fig.savefig("fig1.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig("fig1.png", dpi=220, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
