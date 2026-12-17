"""Full-space sd IBM-1 with SU(3)-breaking terms.

H = a1 L.L + a2 Q(chi).Q(chi) + a3 (L.L)^2 + eps n_d + eta P0+P0 + kap P+P        (MeV)
Q(chi) = (s+d~ + d+s)^(2) + chi (d+d~)^(2)
P0+ = d+.d+ - 2 s+s+ ,  P+ = (d+.d+ - s+s+)/2
T(E2) = eB [ (s+d~ + d+s)^(2) + chi_E2 (d+d~)^(2) ]

Requires ibm1.py (class Block: m-scheme matrices of the M = 0 block).
"""
import itertools
import numpy as np
import scipy.sparse as sp
from scipy.optimize import least_squares, minimize_scalar
from ibm1 import Block, CG, MS, CHI0, su3_content, C2val

KEYS = ('g', 'b', 'gm')
BASE = dict(eps=0.0, a1=0.003, a2=-0.011, chi=CHI0, a3=-3e-6, eta=0.0, kap=0.0)


def pair_ops(N):
    """M = 0 blocks of P0+P0 and of the O(6) pairing operator P+P for N bosons."""
    def basis(n):
        st = [o for o in itertools.product(*[range(n + 1)] * 5) if sum(o) <= n]
        st = [o for o in st if sum(m * k for m, k in zip(MS, o)) == 0]
        return st, {o: i for i, o in enumerate(st)}
    S, I = basis(N)
    S2, I2 = basis(N - 2)

    def build(cd, cs):                       # cd (d.d) + cs (s s) : N -> N-2 bosons
        r, c, v = [], [], []
        for j, st in enumerate(S):
            ns = N - sum(st)
            if ns >= 2:
                r.append(I2[st]); c.append(j); v.append(cs * np.sqrt(ns * (ns - 1)))
            for m in MS:                     # d.d = sum_m (-1)^m d_m d_-m
                o = list(st)
                if o[m + 2] == 0:
                    continue
                a = np.sqrt(o[m + 2]); o[m + 2] -= 1
                if o[-m + 2] == 0:
                    continue
                a *= np.sqrt(o[-m + 2]); o[-m + 2] -= 1
                r.append(I2[tuple(o)]); c.append(j); v.append(cd * (-1) ** m * a)
        return sp.csr_matrix((v, (r, c)), shape=(len(S2), len(S)))
    P0 = build(1.0, -2.0)
    P6 = build(0.5, -0.5)
    return S, (P0.T @ P0).toarray(), (P6.T @ P6).toarray()


def make_block(N):
    bl = Block(N)
    S, bl.PP0, bl.PP6 = pair_ops(N)
    assert S == bl.states0
    return bl


def solve(bl, q):
    H = (q['eps'] * bl.ND + q['a1'] * bl.LL + q['a2'] * (bl.AA + q['chi'] * bl.AB + q['chi'] ** 2 * bl.BB)
         + q['a3'] * bl.LL2 + q['eta'] * bl.PP0 + q['kap'] * bl.PP6)
    w, v = np.linalg.eigh(H)
    Lx = np.einsum('ij,ik,kj->j', v, bl.LL, v)
    L = np.rint((-1 + np.sqrt(1 + 4 * np.maximum(Lx, 0))) / 2).astype(int)
    return (w - w[0]) * 1000, v, L


def analyse(bl, q):
    """Energies (keV) of the ground, K = 0_2 and gamma bands; bands are traced by in-band E2 strength."""
    E, v, L = solve(bl, q)
    Qb = bl.A0 + CHI0 * bl.B0
    Sx = {l: [i for i in np.argsort(E) if L[i] == l] for l in range(0, 22)}

    def Bq(Q0, i, f):                         # B(E2; i -> f) in units of eB^2
        c = CG(int(L[i]), 0, 2, 0, int(L[f]), 0)
        if abs(c) < 1e-12:
            return np.nan
        return (2 * L[f] + 1) / (2 * L[i] + 1) * (v[:, f] @ Q0 @ v[:, i]) ** 2 / c ** 2
    g = {l: Sx[l][0] for l in range(0, 21, 2)}
    b = {0: Sx[0][1]}
    for l in (2, 4, 6, 8):
        b[l] = max(Sx[l][1:4], key=lambda c: Bq(Qb, c, b[l - 2]))
    gm = {2: min([c for c in Sx[2][1:4] if c != b[2]], key=lambda c: E[c]), 3: Sx[3][0]}
    for l in (4, 5, 6, 7, 8):
        cand = [c for c in Sx[l][(1 if l % 2 == 0 else 0):4] if c != b.get(l)]
        gm[l] = max(cand, key=lambda c: Bq(Qb, c, gm[l - 2]))
    return dict(g={l: E[i] for l, i in g.items() if l > 0}, b={l: E[i] for l, i in b.items()},
                gm={l: E[i] for l, i in gm.items()}, idx=dict(g=g, b=b, gm=gm), E=E, L=L, v=v, Bq=Bq)


# free parameters beyond a1, a2, a3: names, lower and upper bounds, scales
MODELS = {'A': (['chi'], [-3.5], [0.0], [0.2]),
          'B': (['eps'], [-0.6], [0.8], [0.05]),
          'C': (['eta'], [-0.02], [0.02], [0.001]),
          'D': (['kap'], [-0.08], [0.08], [0.005]),
          'E': (['eps', 'chi'], [-0.6, -3.5], [0.8, 0.0], [0.05, 0.2])}


def fit(bl, levels, model, starts, max_nfev=None):
    """Unweighted least-squares fit of one model; levels = {'g': {L: E}, 'b': {...}, 'gm': {...}} in keV."""
    names, lo, hi, xs = MODELS[model]

    def mk(x):
        q = dict(BASE); q.update(a1=x[0], a2=x[1], a3=x[2])
        for i, n in enumerate(names):
            q[n] = x[3 + i]
        return q

    def res(x):
        o = analyse(bl, mk(x))
        return np.array([o[k][l] - y for k in KEYS for l, y in levels[k].items()])
    best = None
    for x0 in starts:
        r = least_squares(res, list(x0), bounds=([-0.01, -0.06, -2e-5] + lo, [0.02, -0.001, 2e-5] + hi),
                          x_scale=[0.001, 0.005, 1e-6] + xs, diff_step=1e-4, max_nfev=max_nfev)
        if best is None or r.cost < best.cost:
            best = r
    r = best
    q = mk(r.x); o = analyse(bl, q)
    return dict(q=q, x=[float(t) for t in r.x], n=len(r.fun), k=len(r.x), status=int(r.status), nfev=int(r.nfev),
                rms=float(np.sqrt(np.mean(r.fun ** 2))),
                levels={kk: {str(l): float(o[kk][l]) for l in o[kk]} for kk in KEYS})


TR = {'g2g0': ('g', 2, 'g', 0), 'gm2g0': ('gm', 2, 'g', 0), 'gm2g2': ('gm', 2, 'g', 2), 'gm2g4': ('gm', 2, 'g', 4),
      'b2g0': ('b', 2, 'g', 0), 'b2g2': ('b', 2, 'g', 2), 'b2g4': ('b', 2, 'g', 4)}


def be2(bl, q, chiE2, b2g0_exp):
    """B(E2) values in W.u.; the boson charge is fixed by B(E2; 2+_1 -> 0+_1) = b2g0_exp."""
    o = analyse(bl, q); I = o['idx']; Q0 = bl.A0 + chiE2 * bl.B0
    raw = {k: float(o['Bq'](Q0, I[a][la], I[b][lb])) for k, (a, la, b, lb) in TR.items()}
    sc = b2g0_exp / raw['g2g0']
    return {k: x * sc for k, x in raw.items()}


def fit_chiE2(bl, q, xb):
    """chi_E2 from the gamma -> ground strengths (logarithmic least squares); xb = {key: (value, +err, -err)}."""
    ks = [k for k in xb if k.startswith('gm') and xb[k][1] is not None]
    if not ks:
        return None
    f = lambda c: sum(np.log10(be2(bl, q, c, xb['g2g0'][0])[k] / xb[k][0]) ** 2 for k in ks)
    return float(minimize_scalar(f, bounds=(-1.3, 0.6), method='bounded').x)


def purity(bl, q, N):
    """Probability of (2N-4,2) in the 0+_2 state."""
    o = analyse(bl, q)
    return float(su3_content(bl, o['v'][:, o['idx']['b'][0]]).get(C2val(2 * N - 4, 2), 0.0))
