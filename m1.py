"""B(M1) values and E2/M1 mixing ratios for the fitted Hamiltonians.

T(M1) = sqrt(3/4pi) [ g L + B (Q x L)^(1) + C n_d L ]        (mu_N)
Q is the quadrupole operator of T(E2), with chi_E2. The term in g gives no transitions.
B is fixed by delta(2+_gamma -> 2+_g) = 23(10) of 232Th and used for all nuclei; C = 0.
Energies: experimental where both levels are known, otherwise calculated (column E_gamma_from).

    python m1.py            writes out/m1.csv
    python m1.py --check    compares the matrix-element formulas with a direct
                            calculation in the complete space for N = 3
"""
import itertools, json, os, sys
import numpy as np
from sympy.physics.wigner import wigner_6j

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibm1_models as M
from ibm1 import CG, MS

K = np.sqrt(3 / (4 * np.pi))
WU_M1 = 1.790                                  # mu_N^2 per W.u.
DELTA_REF = ('232Th', 23.0, 10.0)              # nucleus, delta, uncertainty
TRANS = [('gm', 2, 'g', 2), ('gm', 3, 'g', 2), ('gm', 3, 'g', 4), ('gm', 4, 'g', 4),
         ('b', 2, 'g', 2), ('b', 4, 'g', 4), ('gm', 2, 'b', 2)]
# measured values of the evaluated data (ENSDF, refs. in the paper)
# mixing ratios: (value, +unc, -unc, relation); relation '>' marks a lower limit
DELTA_EXP = {('232Th', 'gm', 2, 'g', 2): (23.0, 10.0, 10.0, ''), ('238U', 'gm', 2, 'g', 2): (10.0, 1.5, 1.4, ''),
             ('238U*', 'gm', 2, 'g', 2): (10.0, 1.5, 1.4, ''), ('238Pu', 'gm', 2, 'g', 2): (23.0, None, None, '>'),
             ('238Pu', 'gm', 3, 'g', 2): (31.0, None, None, '>'), ('238Pu', 'gm', 3, 'g', 4): (44.0, 72.0, 8.0, ''),
             # K = 0 bands of 238U (Coulomb excitation; E2+M1+E0 transitions)
             ('238U', 'b', 2, 'g', 2): (4.1, 0.6, 0.5, ''), ('238U*', 'b', 2, 'g', 2): (3.50, 0.20, 0.25, '')}
# B(M1) in W.u.: (value, unc)
BM1_EXP = {('232Th', 'gm', 2, 'g', 2): (2.4e-5, 2.2e-5), ('238U', 'gm', 2, 'g', 2): (2.0e-4, 0.6e-4),
           ('238U*', 'gm', 2, 'g', 2): (2.0e-4, 0.6e-4), ('238U', 'b', 2, 'g', 2): (1.1e-4, 0.8e-4),
           ('238U*', 'b', 2, 'g', 2): (3.4e-4, 0.6e-4)}


def wu_e2(A):
    return 5.940e-6 * A ** (4 / 3)             # e^2 b^2 per W.u.


def mass(nuc):
    return int(''.join(c for c in nuc if c.isdigit()))


def rect(bl):
    """L_{+1} from the M = 0 to the M = 1 block and the two parts of Q_{-1} back."""
    N = bl.N; S0 = bl.states0; I0 = {s: i for i, s in enumerate(S0)}
    S1 = [o for o in itertools.product(*[range(N + 1)] * 5)
          if sum(o) <= N and sum(m * k for m, k in zip(MS, o)) == 1]
    I1 = {s: i for i, s in enumerate(S1)}
    LP = np.zeros((len(S1), len(S0))); Am = np.zeros((len(S0), len(S1))); Bm = np.zeros((len(S0), len(S1)))

    def dd(s, m, mp):                          # d+_m d_mp
        if s[mp + 2] == 0:
            return None
        o = list(s); a = np.sqrt(o[mp + 2]); o[mp + 2] -= 1
        a *= np.sqrt(o[m + 2] + 1); o[m + 2] += 1
        return tuple(o), a
    for j, s in enumerate(S0):
        for m in MS:
            mp = 1 - m
            if abs(mp) > 2:
                continue
            c = CG(2, m, 2, mp, 1, 1); r = dd(s, m, -mp)
            if c and r:
                LP[I1[r[0]], j] += np.sqrt(10) * c * (-1) ** mp * r[1]
    for j, s in enumerate(S1):
        ns = N - sum(s)
        if s[3] > 0:                           # -s+ d_{+1}
            o = list(s); o[3] -= 1; Am[I0[tuple(o)], j] -= np.sqrt(s[3] * (ns + 1))
        if ns > 0:                             # d+_{-1} s
            o = list(s); o[1] += 1; Am[I0[tuple(o)], j] += np.sqrt((s[1] + 1) * ns)
        for m in MS:
            mp = -1 - m
            if abs(mp) > 2:
                continue
            c = CG(2, m, 2, mp, 2, -1); r = dd(s, m, -mp)
            if c and r:
                Bm[I0[r[0]], j] += c * (-1) ** mp * r[1]
    return LP, Am, Bm


def red_q(bl, vi, vf, Li, Lf, chi):
    """<f||Q||i>; for odd Li + Lf the M = 0 component vanishes and the M = 1 states are used."""
    c = CG(Li, 0, 2, 0, Lf, 0)
    if abs(c) > 1e-12:
        return np.sqrt(2 * Lf + 1) * (vf @ (bl.A0 + chi * bl.B0) @ vi) / c
    if not hasattr(bl, 'LP'):
        bl.LP, bl.Am, bl.Bm = rect(bl)
    x = vf @ (bl.Am + chi * bl.Bm) @ (bl.LP @ vi)
    return np.sqrt(2 * Lf + 1) * x / (-np.sqrt(Li * (Li + 1) / 2)) / CG(Li, 1, 2, -1, Lf, 0)


def red_m1(Li, Lf, rq, nd_fi):
    """<f||(Q x L)^(1)||i> and <f||n_d L||i>."""
    w = np.sqrt(Li * (Li + 1) * (2 * Li + 1))
    ql = (-1) ** (Lf + Li + 1) * np.sqrt(3) * float(wigner_6j(2, 1, 1, Li, Lf, Li)) * rq * w
    return ql, (nd_fi * w if Li == Lf else 0.0)


def matrix_elements(R):
    blocks = {}; out = {}
    for key in sorted(R['RES']):
        nuc, mod = key.split('|'); r = R['RES'][key]; N = R['NUC'][nuc]['N']
        if N not in blocks:
            blocks[N] = M.make_block(N)
        bl = blocks[N]; o = M.analyse(bl, r['q']); I = o['idx']; v = o['v']; E = o['E']
        chi = r['chiE2'] if r.get('chiE2') is not None else r['chiE2_mean']
        g = red_q(bl, v[:, I['g'][2]], v[:, I['g'][0]], 2, 0, chi)
        eB = np.sqrt(R['XB'][nuc]['g2g0'][0] * wu_e2(mass(nuc)) * 5) / abs(g)
        for a, la, b, lb in TRANS:
            i, f = I[a][la], I[b][lb]
            rq = red_q(bl, v[:, i], v[:, f], la, lb, chi)
            ql, ndl = red_m1(la, lb, rq, v[:, f] @ bl.ND @ v[:, i])
            lv = R['NUC'][nuc]; ei = lv[a].get(str(la)); ef = lv[b].get(str(lb))
            eg, src = ((ei - ef) / 1000, 'exp') if ei is not None and ef is not None else ((E[i] - E[f]) / 1000, 'calc')
            out[(nuc, mod, a, la, b, lb)] = dict(eB=eB, rq=rq, ql=ql, ndl=ndl, eg=eg, src=src)
    return out


def table(R):
    me = matrix_elements(R); rows = []
    ref, dref, uref = DELTA_REF
    for mod in 'SABCDE':
        x = me[(ref, mod, 'gm', 2, 'g', 2)]
        Bc, Blo, Bhi = (0.835 * x['eg'] * x['eB'] * x['rq'] / (K * x['ql'] * d) for d in (dref, dref + uref, dref - uref))
        for (nuc, m, a, la, b, lb), y in me.items():
            if m != mod:
                continue
            e2 = y['eB'] * y['rq']; m1 = K * Bc * y['ql']; t = (nuc, a, la, b, lb)
            rows.append(dict(
                nucleus=nuc, model=mod, band_i=a, L_i=la, band_f=b, L_f=lb,
                E_gamma_keV=round(1000 * y['eg'], 2), E_gamma_from=y['src'],
                B_E2_Wu=e2 ** 2 / (2 * la + 1) / wu_e2(mass(nuc)),
                B_M1_Wu=m1 ** 2 / (2 * la + 1) / WU_M1,
                B_M1_Wu_low=(K * Blo * y['ql']) ** 2 / (2 * la + 1) / WU_M1,
                B_M1_Wu_high=(K * Bhi * y['ql']) ** 2 / (2 * la + 1) / WU_M1,
                B_M1_exp_Wu=BM1_EXP.get(t, ('', ''))[0], B_M1_exp_unc=BM1_EXP.get(t, ('', ''))[1],
                delta=0.835 * y['eg'] * e2 / m1,
                delta_exp=DELTA_EXP.get(t, ('', '', '', ''))[0], delta_exp_up=DELTA_EXP.get(t, ('', '', '', ''))[1] or '',
                delta_exp_down=DELTA_EXP.get(t, ('', '', '', ''))[2] or '', delta_exp_relation=DELTA_EXP.get(t, ('', '', '', ''))[3],
                QL_over_Q=y['ql'] / y['rq'], ndL_over_QL=y['ndl'] / y['ql'], B_muN=Bc, eB_eb=y['eB']))
    return rows


def check():
    """Formulas against a direct calculation with M = 1 states in the complete space, N = 3."""
    N, chi = 3, -0.8
    st = [o for o in itertools.product(*[range(N + 1)] * 5) if sum(o) <= N]; ix = {o: i for i, o in enumerate(st)}; D = len(st)

    def mat(fn):
        A = np.zeros((D, D))
        for j, s in enumerate(st):
            r = fn(s)
            if r:
                A[ix[r[0]], j] += r[1]
        return A

    def dds(s, m):
        ns = N - sum(s)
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
    Q = {mu: DS[mu] + (-1) ** mu * DS[-mu].T + chi * T(2, mu) for mu in MS}
    nd = np.diag([float(sum(s)) for s in st]); Mz = np.array([sum(m * k for m, k in zip(MS, s)) for s in st], float)
    LL = sum((-1) ** mu * L[mu] @ L[-mu] for mu in (-1, 0, 1)); QQ = sum((-1) ** mu * Q[mu] @ Q[-mu] for mu in MS)
    w, v = np.linalg.eigh(0.01 * LL - 0.02 * QQ + 0.3 * nd + 5.0 * np.diag(Mz) ** 2)
    Lq = np.rint((-1 + np.sqrt(1 + 4 * np.einsum('ij,ik,kj->j', v, LL, v))) / 2).astype(int)
    m0 = [i for i in np.argsort(w) if abs(v[:, i] @ (Mz * v[:, i])) < 1e-8]
    QL = sum(CG(2, m, 1, -m, 1, 0) * Q[m] @ L[-m] for m in (-1, 0, 1))

    def direct(op, i, f, k):
        vi, vf = L[1] @ v[:, i], L[1] @ v[:, f]; vi /= np.linalg.norm(vi); vf /= np.linalg.norm(vf)
        return np.sqrt(2 * Lq[f] + 1) * (vf @ op @ vi) / CG(int(Lq[i]), 1, k, 0, int(Lq[f]), 1)
    bl = M.make_block(N); q = dict(M.BASE, eps=0.3, a1=0.01, a2=-0.02, chi=chi, a3=0.0); E, vb, Lb = M.solve(bl, q)
    worst = 0.0
    for (li, ni), (lf, nf) in (((2, 1), (2, 0)), ((3, 0), (2, 0)), ((3, 0), (4, 0)), ((4, 1), (4, 0)), ((2, 2), (2, 1)), ((3, 0), (2, 1))):
        i = [j for j in m0 if Lq[j] == li][ni]; f = [j for j in m0 if Lq[j] == lf][nf]
        a = [j for j in np.argsort(E) if Lb[j] == li][ni]; b = [j for j in np.argsort(E) if Lb[j] == lf][nf]
        fq = direct(Q[0], i, f, 2); fql = direct(QL, i, f, 1); fnd = direct(nd @ L[0], i, f, 1)
        rq = red_q(bl, vb[:, a], vb[:, b], li, lf, chi); ql, ndl = red_m1(li, lf, rq, vb[:, b] @ bl.ND @ vb[:, a])
        d = max(abs(abs(fq) - abs(rq)), abs(fql / fq - ql / rq), abs(fnd / fq - ndl / rq)); worst = max(worst, d)
        print('%d -> %d   |<Q>| %.6f %.6f   <QxL>/<Q> %.6f %.6f   <n_d L>/<Q> %.6f %.6f' % (li, lf, abs(fq), abs(rq), fql / fq, ql / rq, fnd / fq, ndl / rq))
    print('largest difference: %.1e' % worst)
    return worst


if __name__ == '__main__':
    if '--check' in sys.argv:
        sys.exit(0 if check() < 1e-8 else 1)
    import csv
    R = json.load(open(os.path.join(HERE, 'results.json')))
    rows = table(R); os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
    with open(os.path.join(HERE, 'out', 'm1.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print('out/m1.csv: %d rows' % len(rows))
