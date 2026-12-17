# Full-space sd IBM-1 in the m-scheme (M = 0 block), CQF Hamiltonian
#   H = eps*n_d + a1*L.L + a2*Q(chi).Q(chi) + a3*(L.L)^2        (MeV)
#   Q(chi) = (s+d~ + d+s)^(2) + chi (d+d~)^(2),  T(E2) = eB*Q(chi_E2)
import itertools, time, json, os
import numpy as np, scipy.sparse as sp
from functools import lru_cache
from sympy.physics.wigner import clebsch_gordan

@lru_cache(None)
def CG(j1, m1, j2, m2, j, m): return float(clebsch_gordan(j1, j2, j, m1, m2, m))
MS = list(range(-2, 3)); CHI0 = -np.sqrt(7) / 2

class Block:
    def __init__(s, N):
        s.N = N
        states = [o for o in itertools.product(*[range(N + 1)] * 5) if sum(o) <= N]
        idx = {o: i for i, o in enumerate(states)}; D = len(states)
        Mv = np.array([sum(m * o for m, o in zip(MS, st)) for st in states]); nd = np.array([sum(st) for st in states])
        def op(f):
            r, c, v = [], [], []
            for i, st in enumerate(states):
                res = f(st)
                if res: r.append(res[0]); c.append(i); v.append(res[1])
            return sp.csr_matrix((v, (r, c)), shape=(D, D))
        def dds(st, m):                       # d+_m s
            ns = N - sum(st)
            if ns == 0: return None
            o = list(st); a = np.sqrt(o[m + 2] + 1) * np.sqrt(ns); o[m + 2] += 1; return idx[tuple(o)], a
        def sdd(st, m):                       # s+ d_m
            if st[m + 2] == 0: return None
            ns = N - sum(st); o = list(st); a = np.sqrt(o[m + 2]) * np.sqrt(ns + 1); o[m + 2] -= 1; return idx[tuple(o)], a
        def ddd(st, m, mp):                   # d+_m d_mp
            if st[mp + 2] == 0: return None
            o = list(st); a = np.sqrt(o[mp + 2]); o[mp + 2] -= 1; a *= np.sqrt(o[m + 2] + 1); o[m + 2] += 1; return idx[tuple(o)], a
        DDS = {m: op(lambda st, m=m: dds(st, m)) for m in MS}
        SDD = {m: op(lambda st, m=m: sdd(st, m)) for m in MS}
        DDD = {(m, mp): op(lambda st, m=m, mp=mp: ddd(st, m, mp)) for m in MS for mp in MS}
        def T(k, mu):
            o = sp.csr_matrix((D, D))
            for m in MS:
                for mp in MS:
                    c = CG(2, m, 2, mp, k, mu)
                    if c: o = o + c * (-1) ** mp * DDD[(m, -mp)]
            return o
        Lop = {mu: np.sqrt(10) * T(1, mu) for mu in (-1, 0, 1)}
        LL = sum((-1) ** mu * Lop[mu] @ Lop[-mu] for mu in (-1, 0, 1))
        A = {mu: SDD[-mu] * (-1) ** mu + DDS[mu] for mu in MS}; B = {mu: T(2, mu) for mu in MS}
        AA = sum((-1) ** mu * A[mu] @ A[-mu] for mu in MS); BB = sum((-1) ** mu * B[mu] @ B[-mu] for mu in MS)
        AB = sum((-1) ** mu * (A[mu] @ B[-mu] + B[mu] @ A[-mu]) for mu in MS)
        m0 = np.where(Mv == 0)[0]; ix = np.ix_(m0, m0)
        s.AA, s.AB, s.BB, s.LL = [x.toarray()[ix] for x in (AA, AB, BB, LL)]
        s.LL2 = s.LL @ s.LL; s.nd = nd[m0].astype(float); s.ND = np.diag(s.nd)
        s.A0 = A[0].toarray()[ix]; s.B0 = B[0].toarray()[ix]
        s.states0 = [states[i] for i in m0]
        # SU(3) Casimir  C2 = 2 Q.Q(chi0) + (3/4) L.L
        s.C2 = 2 * (s.AA + CHI0 * s.AB + CHI0 ** 2 * s.BB) + 0.75 * s.LL
        s.c2w, s.c2v = np.linalg.eigh(s.C2)
    def solve(s, eps, a1, a2, chi, a3=0.0):
        H = eps * s.ND + a1 * s.LL + a2 * (s.AA + chi * s.AB + chi ** 2 * s.BB) + a3 * s.LL2
        w, v = np.linalg.eigh(H)
        Lx = np.einsum('ij,ik,kj->j', v, s.LL, v)
        L = np.rint((-1 + np.sqrt(1 + 4 * np.maximum(Lx, 0))) / 2).astype(int)
        return (w - w[0]) * 1000, v, L

def analyse(bl, p, chiE2=None, full=False):
    eps, a1, a2, chi = p[:4]; a3 = p[4] if len(p) > 4 else 0.0
    E, v, L = bl.solve(eps, a1, a2, chi, a3)
    Q0 = bl.A0 + (chi if chiE2 is None else chiE2) * bl.B0
    S = {l: [i for i in np.argsort(E) if L[i] == l] for l in range(0, 22)}
    def B(i, f):                               # B(E2; i -> f) in units of eB^2
        c = CG(int(L[i]), 0, 2, 0, int(L[f]), 0)
        if abs(c) < 1e-12: return np.nan
        return (2 * L[f] + 1) / (2 * L[i] + 1) * (v[:, f] @ Q0 @ v[:, i]) ** 2 / c ** 2
    g = {l: S[l][0] for l in range(0, 21, 2)}
    b = {0: S[0][1]}
    for l in (2, 4, 6, 8): b[l] = max(S[l][1:4], key=lambda c: B(c, b[l - 2]))
    gm = {2: min([c for c in S[2][1:4] if c != b[2]], key=lambda c: E[c]), 3: S[3][0]}
    for l in (4, 5, 6, 7, 8):
        cand = [c for c in S[l][(1 if l % 2 == 0 else 0):4] if c != b.get(l)]
        gm[l] = max(cand, key=lambda c: B(c, gm[l - 2]))
    out = dict(g={l: E[i] for l, i in g.items() if l > 0}, b={l: E[i] for l, i in b.items()}, gm={l: E[i] for l, i in gm.items()})
    if full: out.update(idx=dict(g=g, b=b, gm=gm), B=B, E=E, L=L, v=v)
    return out

def su3_content(bl, vec):
    """probability distribution of a state over SU(3) irreps, keyed by rounded C2 eigenvalue"""
    amp = bl.c2v.T @ vec; d = {}
    for w, a in zip(np.rint(bl.c2w).astype(int), amp): d[w] = d.get(w, 0.0) + a * a
    return d
def C2val(l, m): return l * l + m * m + l * m + 3 * l + 3 * m
