"""Potential energy surfaces of the fitted Hamiltonians.

E(beta, gamma) is the expectation value of H in the condensate
    [ s+ + beta cos(gamma) d+_0 + beta sin(gamma) (d+_2 + d+_-2)/sqrt(2) ]^N |0>,
measured from beta = 0. Every term of H is evaluated exactly in the complete space
for n = 1..4 bosons; its value for N bosons follows from  <O>_N = sum_k C(N,k) c_k.

    python pes.py           writes out/pes.csv (position and depth of the minimum, refined along gamma = 0,
                            and the lowest point on the oblate axis gamma = 60 deg)
"""
import csv, itertools, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ibm1 import CG, MS

BETA = np.linspace(0, 2.6, 105)
GAMMA = np.radians(np.linspace(0, 60, 49))
TERMS = ('LL', 'AA', 'AB', 'BB', 'LL2', 'nd', 'PP0', 'PP6')


def space(n):
    st = [o for o in itertools.product(*[range(n + 1)] * 5) if sum(o) <= n]
    return st, {o: i for i, o in enumerate(st)}


def operators(n):
    """Terms of the Hamiltonian in the complete n-boson space (all M)."""
    st, ix = space(n); D = len(st)

    def mat(fn):
        A = np.zeros((D, D))
        for j, s in enumerate(st):
            r = fn(s)
            if r:
                A[ix[r[0]], j] += r[1]
        return A

    def dds(s, m):
        ns = n - sum(s)
        if ns == 0:
            return None
        o = list(s); a = np.sqrt((o[m + 2] + 1) * ns); o[m + 2] += 1
        return tuple(o), a

    def ddd(s, m, mp):
        if s[mp + 2] == 0:
            return None
        o = list(s); a = np.sqrt(o[mp + 2]); o[mp + 2] -= 1
        a *= np.sqrt(o[m + 2] + 1); o[m + 2] += 1
        return tuple(o), a
    DS = {m: mat(lambda s, m=m: dds(s, m)) for m in MS}
    DD = {(m, mp): mat(lambda s, m=m, mp=mp: ddd(s, m, mp)) for m in MS for mp in MS}
    T = lambda k, mu: sum(CG(2, m, 2, mu - m, k, mu) * (-1) ** (mu - m) * DD[(m, m - mu)] for m in MS if abs(mu - m) <= 2)
    L = {mu: np.sqrt(10) * T(1, mu) for mu in (-1, 0, 1)}
    A = {mu: DS[mu] + (-1) ** mu * DS[-mu].T for mu in MS}; B = {mu: T(2, mu) for mu in MS}
    LL = sum((-1) ** mu * L[mu] @ L[-mu] for mu in (-1, 0, 1))
    out = dict(LL=LL, LL2=LL @ LL, nd=np.diag([float(sum(s)) for s in st]),
               AA=sum((-1) ** mu * A[mu] @ A[-mu] for mu in MS), BB=sum((-1) ** mu * B[mu] @ B[-mu] for mu in MS),
               AB=sum((-1) ** mu * (A[mu] @ B[-mu] + B[mu] @ A[-mu]) for mu in MS),
               PP0=np.zeros((D, D)), PP6=np.zeros((D, D)))
    if n >= 2:
        s2, i2 = space(n - 2)

        def pair(cd, cs):                      # cd (d.d) + cs (s s)
            P = np.zeros((len(s2), D))
            for j, s in enumerate(st):
                ns = n - sum(s)
                if ns >= 2:
                    P[i2[s], j] += cs * np.sqrt(ns * (ns - 1))
                for m in MS:
                    o = list(s)
                    if o[m + 2] == 0:
                        continue
                    a = np.sqrt(o[m + 2]); o[m + 2] -= 1
                    if o[-m + 2] == 0:
                        continue
                    a *= np.sqrt(o[-m + 2]); o[-m + 2] -= 1
                    P[i2[tuple(o)], j] += cd * (-1) ** m * a
            return P
        P0 = pair(1.0, -2.0); P6 = pair(0.5, -0.5)
        out['PP0'] = P0.T @ P0; out['PP6'] = P6.T @ P6
    return st, out


def condensate(st, n, b, g):
    al = [b * np.sin(g) / np.sqrt(2), 0.0, b * np.cos(g), 0.0, b * np.sin(g) / np.sqrt(2)]
    v = np.array([np.sqrt(math.factorial(n) / (np.prod([math.factorial(k) for k in s]) * math.factorial(n - sum(s))))
                  * np.prod([a ** k for a, k in zip(al, s)]) for s in st])
    return v / np.linalg.norm(v)


def coefficients():
    """c_k(beta, gamma), k = 1..4, of every term on the grid."""
    Bg, Gg = np.meshgrid(BETA, GAMMA); ops = {n: operators(n) for n in (1, 2, 3, 4)}
    ev = {k: np.zeros((4,) + Bg.shape) for k in TERMS}
    for i in range(Bg.shape[0]):
        for j in range(Bg.shape[1]):
            for n in (1, 2, 3, 4):
                v = condensate(ops[n][0], n, Bg[i, j], Gg[i, j])
                for k in TERMS:
                    ev[k][n - 1, i, j] = v @ ops[n][1][k] @ v
    c = {}
    for k in TERMS:
        c[k] = [ev[k][0]]
        for n in (2, 3, 4):
            c[k].append(ev[k][n - 1] - sum(math.comb(n, m) * c[k][m - 1] for m in range(1, n)))
    return Bg, Gg, c


def energy_line(ops, q, N, gamma_deg):
    """E(beta) along a fixed gamma, from the exact n = 1..4 values continued to N bosons."""
    g = np.radians(gamma_deg)

    def E(b):
        cs = {k: [] for k in TERMS}
        for n in (1, 2, 3, 4):
            v = condensate(ops[n][0], n, b, g)
            for k in TERMS:
                e = v @ ops[n][1][k] @ v
                cs[k].append(e - sum(math.comb(n, m) * cs[k][m - 1] for m in range(1, n)))
        t = {k: sum(math.comb(N, m) * cs[k][m - 1] for m in range(1, 5)) for k in TERMS}
        return (q['a1'] * t['LL'] + q['a2'] * (t['AA'] + q['chi'] * t['AB'] + q['chi'] ** 2 * t['BB']) + q['a3'] * t['LL2']
                + q['eps'] * t['nd'] + q['eta'] * t['PP0'] + q['kap'] * t['PP6'])
    return E


def refine(ops, q, N, gamma_deg, b0):
    """Minimum along a fixed gamma near the grid value b0 (Brent, tolerance 1e-6)."""
    from scipy.optimize import minimize_scalar
    E = energy_line(ops, q, N, gamma_deg); e0 = E(1e-9)
    r = minimize_scalar(E, bounds=(max(1e-3, b0 - 0.1), b0 + 0.1), method='bounded', options={'xatol': 1e-6})
    return float(r.x), float(r.fun - e0)


def surface(c, q, N):
    t = {k: sum(math.comb(N, m) * c[k][m - 1] for m in range(1, 5)) for k in TERMS}
    E = (q['a1'] * t['LL'] + q['a2'] * (t['AA'] + q['chi'] * t['AB'] + q['chi'] ** 2 * t['BB']) + q['a3'] * t['LL2']
         + q['eps'] * t['nd'] + q['eta'] * t['PP0'] + q['kap'] * t['PP6'])
    return E - E[0, 0]


if __name__ == '__main__':
    R = json.load(open(os.path.join(HERE, 'results.json')))
    Bg, Gg, c = coefficients(); rows = []; ops = {n: operators(n) for n in (1, 2, 3, 4)}
    for nuc in ('230Th', '232Th', '234U', '236U', '238U', '238Pu', '240Pu'):
        for mod in 'SABCDE':
            Z = surface(c, R['RES'][nuc + '|' + mod]['q'], R['NUC'][nuc]['N'])
            i, j = np.unravel_index(np.argmin(Z), Z.shape); q = R['RES'][nuc + '|' + mod]['q']; N = R['NUC'][nuc]['N']
            assert i == 0, (nuc, mod, 'minimum off the prolate axis')
            bmin, emin = refine(ops, q, N, 0.0, Bg[i, j])
            jo = int(np.argmin(Z[-1])); bobl, eobl = refine(ops, q, N, 60.0, Bg[-1, jo]) if 0 < jo < Z.shape[1] - 1 else (Bg[-1, jo], Z[-1, jo])
            rows.append(dict(nucleus=nuc, model=mod, N=N, beta_min=bmin, gamma_min_deg=0.0, E_min_MeV=emin,
                             beta_oblate=bobl, E_oblate_MeV=eobl, oblate_interior=0 < jo < Z.shape[1] - 1, E_oblate_minus_min_MeV=eobl - emin))
    os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
    with open(os.path.join(HERE, 'out', 'pes.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('out/pes.csv: %d rows' % len(rows))
