"""Reproduce the numbers of the paper
"E2 decay of the K = 0+_2 bands in 230,232Th, 234-238U and 238,240Pu".

    python run_all.py                 recompute every table from the stored parameters (about 2 min)
    python run_all.py --errors        also parameter uncertainties and correlation matrices
    python run_all.py --refit 230Th   repeat the least-squares fits of one or more nuclei (slow)
    python run_all.py --refit all     repeat all fits (several hours on a desktop computer)

Output: CSV files in the folder out/ and a line-by-line comparison with results.json.
"""
import csv, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ibm1_models as M
from ibm1 import CHI0

D = json.load(open(os.path.join(HERE, 'results.json')))
RES, NUC, XB, CH = D['RES'], D['NUC'], D['XB'], D['CH']
NUCLEI = ['230Th', '232Th', '234U', '236U', '238U', '238U*', '238Pu', '240Pu']
MAIN = [a for a in NUCLEI if a != '238U*']            # 238U* = 238U with the K = 0 band on the 997-keV level
MODELS = ['S', 'A', 'B', 'C', 'D', 'E']
BG = ('b2g0', 'b2g2', 'b2g4')
OUT = os.path.join(HERE, 'out')
_blocks = {}


def block(N):
    if N not in _blocks:
        _blocks[N] = M.make_block(N)
    return _blocks[N]


def levels_of(a):
    return {k: {int(l): e for l, e in NUC[a][k].items()} for k in M.KEYS}


def chi2(be2, sets):
    """Chi-square of the unfitted K = 0_2 -> ground strengths with asymmetric experimental errors:
    the upper error is used when the calculation lies above the measurement, the lower one otherwise."""
    t = 0.0
    for a, m in sets:
        for k in BG:
            if k in XB[a] and XB[a][k][1] is not None:
                e, up, dn = XB[a][k]
                d = be2[a, m][k] - e
                t += (d / (up if d > 0 else dn)) ** 2
    return t


def recompute():
    """Levels, chi_E2, B(E2), SU(3) content and chi-square from the stored Hamiltonian parameters."""
    lev, sig, cE, pur = {}, {}, {}, {}
    for a in NUCLEI:
        bl = block(NUC[a]['N'])
        for m in MODELS:
            q = RES[a + '|' + m]['q']
            o = M.analyse(bl, q)
            lev[a, m] = {k: {l: float(o[k][l]) for l in levels_of(a)[k]} for k in M.KEYS}
            r = [lev[a, m][k][l] - e for k in M.KEYS for l, e in levels_of(a)[k].items()]
            sig[a, m] = float(np.sqrt(np.mean(np.square(r))))
            cE[a, m] = M.fit_chiE2(bl, q, XB[a])
            pur[a, m] = M.purity(bl, q, NUC[a]['N'])
    mean = {m: float(np.mean([cE[a, m] for a in MAIN if cE[a, m] is not None])) for m in MODELS}
    be2 = {}
    for a in NUCLEI:
        bl = block(NUC[a]['N'])
        for m in MODELS:
            c = cE[a, m] if cE[a, m] is not None else mean[m]
            be2[a, m] = M.be2(bl, RES[a + '|' + m]['q'], c, XB[a]['g2g0'][0])
    return lev, sig, cE, mean, pur, be2


def write_tables(lev, sig, cE, mean, pur, be2):
    os.makedirs(OUT, exist_ok=True)
    w = lambda name, head, rows: csv.writer(open(os.path.join(OUT, name), 'w', newline='')).writerows([head] + rows)
    w('parameters.csv', ['nucleus', 'model', 'a1_keV', 'a2_keV', 'a3_eV', 'eps_keV', 'chi', 'eta_keV', 'kappa_keV', 'chi_E2', 'sigma_keV'],
      [[a, m] + [round(v, 5) for v in (q['a1'] * 1e3, q['a2'] * 1e3, q['a3'] * 1e6, q['eps'] * 1e3, q['chi'], q['eta'] * 1e3, q['kap'] * 1e3)]
       + [round(cE[a, m] if cE[a, m] is not None else mean[m], 4), round(sig[a, m], 3)]
       for a in NUCLEI for m in MODELS for q in [RES[a + '|' + m]['q']]])
    w('levels.csv', ['nucleus', 'band', 'L', 'exp_keV'] + MODELS,
      [[a, k, l, e] + [round(lev[a, m][k][l], 2) for m in MODELS] for a in NUCLEI for k in M.KEYS for l, e in levels_of(a)[k].items()])
    w('be2.csv', ['nucleus', 'transition', 'exp_Wu', 'err_up', 'err_down'] + MODELS,
      [[a, k] + list(XB[a].get(k, ['', '', ''])) + [round(be2[a, m][k], 4) for m in MODELS]
       for a in NUCLEI for k in ('gm2g0', 'gm2g2', 'gm2g4') + BG])
    w('su3_content.csv', ['nucleus'] + MODELS, [[a] + [round(pur[a, m], 4) for m in MODELS] for a in NUCLEI])
    sets = {'all': MAIN, 'no230Th': [a for a in MAIN if a != '230Th'], 'no238U': [a for a in MAIN if a != '238U'],
            'with238Ustar': [a if a != '238U' else '238U*' for a in MAIN]}
    c = {s: {m: chi2(be2, [(a, m) for a in A]) for m in MODELS} for s, A in sets.items()}
    w('chi2.csv', ['data set'] + MODELS, [[s] + [round(c[s][m], 2) for m in MODELS] for s in sets])
    return c


def compare(lev, sig, cE, pur, be2, c):
    """Largest differences between this run and results.json."""
    has = lambda a, m, key: key in RES[a + '|' + m]
    pairs = [(a, m) for a in NUCLEI for m in MODELS]
    dl = max(abs(lev[a, m][k][l] - RES[a + '|' + m]['levels'][k][str(l)]) for a, m in pairs if has(a, m, 'levels') for k in M.KEYS for l in lev[a, m][k])
    ds = max(abs(sig[a, m] - RES[a + '|' + m]['rms']) for a, m in pairs if has(a, m, 'rms'))
    dc = max(abs(cE[a, m] - RES[a + '|' + m]['chiE2']) for a, m in pairs if cE[a, m] is not None and RES[a + '|' + m].get('chiE2') is not None)
    dp = max(abs(pur[a, m] - RES[a + '|' + m]['purity']['b0']) for a, m in pairs if has(a, m, 'purity'))
    db = max(abs(be2[a, m][k] / RES[a + '|' + m]['be2'][k] - 1) for a, m in pairs if has(a, m, 'be2') for k in ('gm2g0',) + BG)
    dx = max(abs(c[s][m] / CH[s][m] - 1) for s in c for m in MODELS)
    print('largest difference from results.json')
    print('  level energies      %.2e keV' % dl)
    print('  r.m.s. deviations   %.2e keV' % ds)
    print('  chi_E2              %.2e' % dc)
    print('  SU(3) content       %.2e' % dp)
    print('  B(E2), relative     %.2e' % db)
    print('  chi-square, relative %.2e' % dx)
    for s in c:
        print('  chi2 %-13s' % s + '  '.join('%s %.1f' % (m, c[s][m]) for m in MODELS))
    return max(dl, ds) < 0.01 and dc < 1e-3 and dp < 1e-3 and db < 1e-2 and dx < 1e-2


def vector(a, m):
    q = RES[a + '|' + m]['q']
    return [q['a1'], q['a2'], q['a3']] + [q[n] for n in M.MODELS[m][0]]


def errors():
    """Parameter uncertainties and correlations from the Jacobian at the minimum:
    cov = s^2 (J^T J)^-1 with s^2 = sum of squared residuals / (n - k)."""
    os.makedirs(OUT, exist_ok=True)
    rows, out = [], {}
    for a in NUCLEI:
        bl, L = block(NUC[a]['N']), levels_of(a)
        for m in ('A', 'B', 'C', 'D', 'E'):
            names = ['a1', 'a2', 'a3'] + M.MODELS[m][0]
            x0 = np.array(vector(a, m)); sc = np.array([0.001, 0.005, 1e-6] + M.MODELS[m][3])

            def res(x):
                q = dict(M.BASE); q.update(dict(zip(names, x)))
                o = M.analyse(bl, q)
                return np.array([o[k][l] - y for k in M.KEYS for l, y in L[k].items()])
            r0 = res(x0); J = np.zeros((len(r0), len(x0)))
            for i in range(len(x0)):
                h = 1e-3 * sc[i]; e = np.zeros(len(x0)); e[i] = h
                J[:, i] = (res(x0 + e) - res(x0 - e)) / (2 * h)
            Js = J * sc                                             # scaled parameters for a well-conditioned inverse
            cov = np.linalg.pinv(Js.T @ Js) * (r0 @ r0) / max(len(r0) - len(x0), 1)
            sd = np.sqrt(np.diag(cov)); cor = cov / np.outer(sd, sd)
            out[a + '|' + m] = dict(names=names, sd=(sd * sc).tolist(), corr=cor.tolist(), cond=float(np.linalg.cond(Js)))
            rows.append([a, m, len(r0), len(x0)] + ['%s=%.3g' % (n, s) for n, s in zip(names, sd * sc)]
                        + ['r(%s,%s)=%.2f' % (names[i], names[j], cor[i, j]) for i in range(len(x0)) for j in range(i) if abs(cor[i, j]) > 0.8])
    json.dump(out, open(os.path.join(OUT, 'errors.json'), 'w'), indent=1)
    with open(os.path.join(OUT, 'errors.csv'), 'w', newline='') as f:
        csv.writer(f).writerows([['nucleus', 'model', 'n', 'k', 'standard deviations and correlations above 0.8']] + rows)
    return out


def starts(a, m):
    """Starting points of a fit: (1) the exact-SU(3) solution of the same nucleus with the breaking term switched off
    (chi = -sqrt(7)/2 for models A and E); (2) and (3) the same with the first breaking parameter displaced by + and - one
    scale unit of ibm1_models.MODELS, within the bounds."""
    q = RES[a + '|S']['q']; names, lo, hi, xs = M.MODELS[m]
    base = [q['a1'], q['a2'], q['a3']] + [CHI0 if n == 'chi' else 0.0 for n in names]
    pts = [list(base)]
    for s in (+1, -1):
        p = list(base); p[3] = float(np.clip(p[3] + s * xs[0], lo[0] + 1e-6, hi[0] - 1e-6)); pts.append(p)
    return pts


def refit(which):
    """Repeat the fits. Stopping rule: scipy.optimize.least_squares (trust-region reflective) with its default
    tolerances ftol = xtol = gtol = 1e-8 and forward differences of relative step 1e-4; the start with the lowest
    sum of squares is kept."""
    os.makedirs(OUT, exist_ok=True); rows = []
    for a in (NUCLEI if which == ['all'] else which):
        bl = block(NUC[a]['N'])
        for m in ('A', 'B', 'C', 'D', 'E'):
            t = time.time(); r = M.fit(bl, levels_of(a), m, starts(a, m))
            old = RES[a + '|' + m]
            rows.append([a, m, round(r['rms'], 3), round(old['rms'], 3)] + [float('%.5g' % v) for v in r['x']] + [float('%.5g' % v) for v in vector(a, m)])
            print('%-6s %s  sigma %.3f keV (stored %.3f)  %.0f s' % (a, m, r['rms'], old['rms'], time.time() - t), flush=True)
            with open(os.path.join(OUT, 'refit.csv'), 'w', newline='') as f:
                csv.writer(f).writerows([['nucleus', 'model', 'sigma_refit', 'sigma_stored', 'refit parameters ...', 'stored parameters ...']] + rows)


if __name__ == '__main__':
    t0 = time.time()
    if '--refit' in sys.argv:
        refit(sys.argv[sys.argv.index('--refit') + 1:])
    else:
        r = recompute(); c = write_tables(*r)
        ok = compare(r[0], r[1], r[2], r[4], r[5], c)
        if '--errors' in sys.argv:
            errors()
        print('tables written to', OUT, '| agreement with results.json:', 'yes' if ok else 'NO', '| %.0f s' % (time.time() - t0))
