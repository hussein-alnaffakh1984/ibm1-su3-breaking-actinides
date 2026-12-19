# ibm1-su3-breaking-actinides

Code and numerical results for the paper

> H. A. H. Al-Naffakh, F. I. Sharrad, N. S. A. Bagish, *E2 and M1 decay of the K = 0+_2 and gamma bands of 230,232Th, 234,236,238U and 238,240Pu and the breaking of SU(3) symmetry in the interacting boson model*

The interacting boson model (sd IBM-1) is diagonalised without truncation in an m-scheme basis. Five Hamiltonians that break the SU(3) symmetry are fitted to the ground, K = 0+_2 and gamma bands of seven actinide nuclei, and the unfitted B(E2) values of the K = 0+_2 -> ground transitions are compared with experiment.

```
Files
-----
ibm1.py            m-scheme construction of the sd-boson operators (M = 0 block) and SU(3) Casimir projection
ibm1_models.py     Hamiltonian with the symmetry-breaking terms, band identification, least-squares fits,
                   B(E2) values and SU(3) content
run_all.py         regenerates Tables 2-4, 6 and 10-18 and the first four rows of Table 5, and compares the numbers with results.json
m1.py              B(M1) values and E2/M1 mixing ratios
pes.py             potential energy surfaces
results.json       experimental input (ENSDF levels and B(E2) values), fitted parameters, calculated levels,
                   B(E2) values, SU(3) content and chi-square values of all models
requirements.txt   library versions with which the results were produced (Python 3.13)

Installation
------------
    python -m pip install -r requirements.txt

Reproducing the tables (about 5 minutes on a desktop computer)
---------------------------------------------------------------
    python run_all.py

The script diagonalises the Hamiltonian of every nucleus and model with the stored parameters, refits chi_E2 to
the gamma -> ground strengths, recomputes the B(E2) values, the SU(3) content of the 0+_2 state and chi-square,
writes them to out/ and prints the largest difference from results.json:

    out/parameters.csv     Tables 2 and 10
    out/levels.csv         Fig. 2 and Tables 11-18
    out/be2.csv            Tables 3 and 4
    out/chi2.csv           first four rows of Table 5
    out/su3_content.csv    Table 6

B(M1) values and mixing ratios, and the potential energy surfaces:

    python m1.py           out/m1.csv   Tables 7 and 8 and the data of Fig. 4 (python m1.py --check tests the formulas)
    python pes.py          out/pes.csv  Table 9 (minima of the surfaces shown in Fig. 5)

Parameter uncertainties and correlations (adds about 1 minute)
--------------------------------------------------------------
    python run_all.py --errors

Covariance = s^2 (J^T J)^-1 from the Jacobian at the minimum, s^2 = sum of squared residuals / (n - k).
Output: out/errors.csv and out/errors.json.

Repeating the fits
------------------
    python run_all.py --refit 230Th 232Th        selected nuclei
    python run_all.py --refit all                all nuclei (about 40 minutes on a two-core machine)

Fitted quantities   ground-band levels 2+ to 12+ and all adopted members of the K = 0+_2 and gamma bands,
                    equal weights
Parameters          a1, a2, a3 and the breaking parameter(s) of the model (ibm1_models.MODELS)
Bounds              a1 in [-0.01, 0.02] MeV, a2 in [-0.06, -0.001] MeV, a3 in [-2e-5, 2e-5] MeV,
                    chi in [-3.5, 0], eps in [-0.6, 0.8] MeV, eta in [-0.02, 0.02] MeV, kappa in [-0.08, 0.08] MeV
Starting points     (1) the exact-SU(3) solution of the same nucleus (model S in results.json) with the breaking
                    term switched off; (2), (3) the same with the breaking parameter displaced by plus and minus
                    one scale unit (0.2 for chi, 50 keV for eps, 1 keV for eta, 5 keV for kappa)
Algorithm           scipy.optimize.least_squares, trust-region reflective, forward differences with relative
                    step 1e-4, parameter scales as in ibm1_models.fit
Stopping rule       SciPy defaults: ftol = xtol = gtol = 1e-8; the start with the lowest sum of squares is kept
Output              out/refit.csv (refitted and stored sigma and parameters side by side)

Nuclei: 230Th, 232Th, 234U, 236U, 238U, 238Pu, 240Pu; "238U*" is 238U with the K = 0+ band built on the 997.2-keV
level in place of the band on the 927.2-keV level.
```

The folder `tables/` holds the output of `python run_all.py`, `python run_all.py --errors`, `python run_all.py --refit all`, `python m1.py` and `python pes.py` as produced for the paper.

## Contact

Hussein Ali Hussein Al-Naffakh, College of Health and Medical Technologies, University of Alkafeel, Najaf, Iraq (hussein.alnaffakh@alkafeel.edu.iq)
