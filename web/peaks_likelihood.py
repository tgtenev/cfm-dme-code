r"""The Planck 2018 high-multipole likelihood in its foreground-marginalized form, Plik lite.

The question. The fits of peaks_fit.py need the likelihood of the measured TT, TE and EE spectra at multipoles 30 to
2508 (TT) and 30 to 1996 (TE and EE). This module reimplements the Plik lite likelihood of the Planck 2018 release
from its data files, read as text and as one Fortran record, and checks it against the release's known answer.

The model. The data are 613 band powers: 215 in TT, 199 in TE and 199 in EE, in units of C_l in muK^2, with the full
613 by 613 covariance. A theory spectrum C_l is binned with the release's weights, divided by the square of the
calibration A_planck, and compared by
    chi^2 = (X_data - X_model / A_planck^2)^T C^-1 (X_data - X_model / A_planck^2).
The fits add the release's Gaussian prior on A_planck, 1 +- 0.0025, as a separate term.

Known answer, returned first. At the reference spectrum that the data folder holds (Dl_planck2015fit.dat, computed by
CLASS within cobaya at the Planck 2015 best fit), the release's Plik lite code returns ln L = -291.33481235418
(the value that planck-lite-py and cobaya's native Plik lite both print), that is chi^2 = 582.6696 on 613 band
powers with A_planck = 1. The module must return that value.

peaks_fit.py and peaks_refit.py import this module for Paper II §4.1.
Inputs, under the data folder given as the first argument (default data/ at the repository root):
planck2018-plik-lite-2026-11-30/ (cl_cmb_plik_v22.dat, c_matrix_plik_v22.dat, blmin.dat, blmax.dat, bweight.dat and the
reference spectrum Dl_planck2015fit.dat). Output: web/peaks_likelihood-results.txt.
Command, from the repository root (a few seconds):
    python -I -B web/peaks_likelihood.py data
Needs numpy.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
import runs  # noqa: E402

DATA = os.path.join(runs.data_folder(sys.argv), 'planck2018-plik-lite-2026-11-30')
NTT, NTE, NEE = 215, 199, 199
NBIN = NTT + NTE + NEE
PLMIN, PLMAX = 30, 2508
APL_SIGMA = 0.0025
REF_LNL = -291.33481235418026        # planck-lite-py's expected value; cobaya's Plik lite gives -291.33481235418003


def read_fortran_record(path, n):
    """One unformatted sequential record of n float64 values, with its 4-byte length markers."""
    raw = np.fromfile(path, dtype=np.uint8)
    head = int(np.frombuffer(raw[:4].tobytes(), dtype='<i4')[0])
    if head != 8 * n:
        raise ValueError(f'unexpected record length {head} in {path}')
    vals = np.frombuffer(raw[4:4 + 8 * n].tobytes(), dtype='<f8')
    tail = int(np.frombuffer(raw[4 + 8 * n:8 + 8 * n].tobytes(), dtype='<i4')[0])
    if tail != head or raw.size != 8 * n + 8:
        raise ValueError(f'unexpected record trailer in {path}')
    return vals.copy()


class PlikLite:
    def __init__(self, data_dir=DATA):
        d = np.loadtxt(os.path.join(data_dir, 'cl_cmb_plik_v22.dat'))
        self.bval, self.X, self.sig = d[:, 0], d[:, 1], d[:, 2]
        blmin = np.loadtxt(os.path.join(data_dir, 'blmin.dat')).astype(int)
        blmax = np.loadtxt(os.path.join(data_dir, 'blmax.dat')).astype(int)
        w = np.loadtxt(os.path.join(data_dir, 'bweight.dat'))
        self.blmin, self.blmax, self.w = blmin, blmax, w
        M = read_fortran_record(os.path.join(data_dir, 'c_matrix_plik_v22.dat'), NBIN * NBIN).reshape(NBIN, NBIN)
        # the release fills one triangle; the other is mirrored, as in the release's own reader
        C = np.tril(M) + np.tril(M, -1).T
        self.cov = C
        self.icov = np.linalg.inv(C)
        self.icov = 0.5 * (self.icov + self.icov.T)
        # a binning matrix acting on C_l at l = 30..2508
        nl = PLMAX - PLMIN + 1
        Bm = np.zeros((max(NTT, NTE), nl))
        for i in range(max(NTT, NTE)):
            Bm[i, blmin[i]:blmax[i] + 1] = w[blmin[i]:blmax[i] + 1]
        self.Btt = Bm[:NTT]
        self.Bpol = Bm[:NTE]
        self.nl = nl

    def bin(self, cl_tt, cl_te, cl_ee, lmin_of_arrays=0):
        """Binned model vector (613) from C_l arrays (muK^2) whose first entry is multipole lmin_of_arrays."""
        o = PLMIN - lmin_of_arrays
        tt = np.asarray(cl_tt)[o:o + self.nl]
        te = np.asarray(cl_te)[o:o + self.nl]
        ee = np.asarray(cl_ee)[o:o + self.nl]
        return np.concatenate([self.Btt @ tt, self.Bpol @ te, self.Bpol @ ee])

    def chi2(self, Xm, A_planck=1.0):
        r = self.X - Xm / A_planck ** 2
        return float(r @ self.icov @ r)

    def chi2_parts(self, Xm, A_planck=1.0):
        r = self.X - Xm / A_planck ** 2
        parts = {}
        for name, s in (('TT', slice(0, NTT)), ('TE', slice(NTT, NTT + NTE)), ('EE', slice(NTT + NTE, NBIN))):
            rs = r[s]
            parts[name] = float(rs @ np.linalg.inv(self.cov[s, s]) @ rs)
        return parts

    def best_calibration(self, Xm, prior=True):
        """The A_planck that minimizes chi^2 (with its prior) for a fixed model, by Newton steps in y = 1/A^2."""
        A = 1.0
        for _ in range(30):
            def f(a):
                return self.chi2(Xm, a) + (((a - 1.0) / APL_SIGMA) ** 2 if prior else 0.0)
            h = 1e-5
            f0, fp, fm = f(A), f(A + h), f(A - h)
            g = (fp - fm) / (2 * h)
            c = (fp - 2 * f0 + fm) / h ** 2
            step = -g / c
            A += step
            if abs(step) < 1e-10:
                break
        return A


LINES = []


def P(s=''):
    LINES.append(s)
    print(s, flush=True)


def main():
    P('The Planck 2018 high-multipole likelihood, Plik lite (peaks_likelihood.py)')
    lk = PlikLite()
    P(f'data: {NBIN} band powers ({NTT} TT at l {PLMIN} to {PLMAX}, {NTE} TE and {NEE} EE at l {PLMIN} to 1996), '
      f'covariance {lk.cov.shape[0]} by {lk.cov.shape[1]}, symmetric to {np.max(np.abs(lk.cov - lk.cov.T)):.1e}, '
      f'smallest eigenvalue {np.linalg.eigvalsh(lk.cov).min():.3e}')
    P(f'bins: the first TT bin spans l {lk.blmin[0] + PLMIN} to {lk.blmax[0] + PLMIN}, the last {lk.blmin[NTT - 1] + PLMIN} '
      f'to {lk.blmax[NTT - 1] + PLMIN}; the last TE and EE bin {lk.blmin[NTE - 1] + PLMIN} to {lk.blmax[NTE - 1] + PLMIN}; '
      f'the weights of each bin sum to 1 within {np.max(np.abs(lk.Btt.sum(axis=1) - 1)):.1e}')
    # known answer
    d = np.loadtxt(os.path.join(DATA, 'Dl_planck2015fit.dat'))
    ell = d[:, 0]
    fac = ell * (ell + 1) / (2 * math.pi)
    Xm = lk.bin(d[:, 1] / fac, d[:, 2] / fac, d[:, 3] / fac, lmin_of_arrays=int(ell[0]))
    c2 = lk.chi2(Xm, 1.0)
    P('')
    P('(d) Known answer: the release\'s reference spectrum (Dl_planck2015fit.dat), A_planck = 1')
    P(f'   chi^2 = {c2:.6f}, ln L = {-0.5 * c2:.8f}; the release gives ln L = {REF_LNL:.8f}, chi^2 = {-2 * REF_LNL:.6f}; '
      f'difference {c2 + 2 * REF_LNL:+.2e}')
    parts = lk.chi2_parts(Xm)
    P(f"   by spectrum (each with its own block of the covariance): TT {parts['TT']:.2f}, TE {parts['TE']:.2f}, EE {parts['EE']:.2f}")
    ok = abs(c2 + 2 * REF_LNL) < 1e-3
    P(f"   reproduced: {'yes' if ok else 'NO'}")
    with open(os.path.join(HERE, 'peaks_likelihood-results.txt'), 'w', encoding='utf-8', newline='\n') as fh:
        fh.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
