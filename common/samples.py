r"""Two samples that several computations of Paper II fit: the KiDS-1000 isolated lenses and the lensing of the web.

Kids holds the four bins of isolated lenses of Brouwer et al. (2021), Figure 3 (galaxies.read_brouwer_fig3), with the
inverse covariance of all 60 points, of the 28 inside 0.3 Mpc and of the 32 beyond it, and the halo mass M200c that the
stellar-to-halo relation of Moster et al. (2013) gives each bin's lens at redshift 0.2. stats(models) returns the
chi2 of a model's ESD on the 60 points and on the 28 inside 0.3 Mpc, and the amplitude alpha = data/model beyond
0.3 Mpc with its error (Paper II §3.2, Appendix B).

Web holds the lensing of the web (Paper II §4.2, Appendix A): the lensing power of the microwave background against
the Planck 2018 lensing bandpowers (9 bins) and the ACT DR6 baseline bandpowers (10 bins), and the KiDS-1000 cosmic
shear (225 points of xi+ and xi-, the survey's cuts, intrinsic alignment off), as Limber integrals of the Planck 2018
fit's matter power (lensing_common) on the background of that fit. Its grids hold the nonlinear power P_nl, the linear
power P_lin and their difference, the standard nonlinear excess. The lensing contrast of the pattern alone is
comp delta_m with comp(k, z) = f_b + (1 - f_b) A T_cap(k, z): the baryons and the dark sessile mass under its cap
(law_common.pattern_transfer), at the amplitude A in units of the Planck fit's field. at() returns the statistics of
two readings of that pattern,
    'pattern'    comp^2 P_nl, the pattern alone;
    'restored'   comp^2 P_lin + max(P_nl - P_lin, 0), the pattern's linear power plus the standard nonlinear excess for
                 the bound systems, the reference that halo_model.py corrects;
and lcdm() those of the standard model, P_nl. stats(Pc, Ps) gives, for a power on the two grids, the amplitude of the
data relative to the model (alpha), its error and the chi2 at alpha = 1 for each of the three data sets.

Inputs, under the data folder given as the first command-line argument (default data/ at the repository root):
    planck2018-lensing/       the Planck 2018 lensing bandpowers, covariance, fiducial correction, win/ and lensdelta/
    act-dr6/v1.2/             binning_matrix_act.txt, clkk_bandpowers_act.txt and covmat_act_cmbmarg.txt
    kids1000/xipm_k1000.fits  the KiDS-1000 cosmic-shear data vector, covariance and n(z)
    brouwer2021-rar/extracted/  (Kids, through galaxies.py)
Building Web takes a few seconds (one CAMB run and the Limber grids).
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import law_common as lc  # noqa: E402
import galaxies as gal  # noqa: E402
import lensing_common as lens  # noqa: E402
import web_lensing_core as wlc  # noqa: E402

DATA = gal.DATA


class Kids:
    """The four bins of KiDS-1000 isolated lenses of Brouwer et al. (2021), Figure 3."""

    def __init__(self):
        self.lp = lc.LinearPower(gal.Z_LENS)
        self.bins, C, _ = gal.read_brouwer_fig3()
        self.Cinv = np.linalg.inv(C)
        R_all = np.concatenate([b['R'] for b in self.bins])
        self.d = np.concatenate([b['esd'] for b in self.bins])
        self.small = R_all < 0.3
        self.large = ~self.small
        self.Cs_inv = np.linalg.inv(C[np.ix_(self.small, self.small)])
        self.Cl_inv = np.linalg.inv(C[np.ix_(self.large, self.large)])
        self.halos = []
        for lm in gal.LOGMGAL:
            Mgal = 10 ** lm
            ms = gal.mstar_from_mgal(Mgal)
            self.halos.append((Mgal, lc.moster_halo(ms, gal.Z_LENS)))

    def stats(self, models):
        """chi2 on the 60 points and on the 28 inside 0.3 Mpc, and alpha = data/model beyond 0.3 Mpc with its error,
        for the models' ESD per bin (Msun/pc^2 on each bin's radii)."""
        m = np.concatenate(models)
        r = self.d - m
        rs = r[self.small]
        ml, dl = m[self.large], self.d[self.large]
        alpha = float((ml @ self.Cl_inv @ dl) / (ml @ self.Cl_inv @ ml))
        return dict(chi2=float(r @ self.Cinv @ r), chi2_small=float(rs @ self.Cs_inv @ rs), alpha=alpha,
                    alpha_err=float(1.0 / math.sqrt(ml @ self.Cl_inv @ ml)))


class Web:
    """The lensing of the microwave background (Planck 2018, ACT DR6) and the KiDS-1000 cosmic shear."""

    def __init__(self):
        self.tpl = lens.Template(zs=lens.default_z_cmb())
        geom = lens.ModelGeometry(om=lc.OM)
        self.Lc = np.unique(np.round(np.geomspace(2, 4000, 260)).astype(int)).astype(float)
        zc = lens.cmb_lensing_z(geom, n=900)
        self.grid = lens.LimberGrid(geom, self.Lc, zc)
        self.Pz, _ = self.grid.arrays(self.tpl)
        self.Pl, _ = self.grid.arrays(self.tpl, nonlinear=False)
        self.kern = lens.cmb_kernel_sq(geom, zc)
        self.pl = wlc.PlanckPR3Lensing(os.path.join(DATA, 'planck2018-lensing'))
        self.act = wlc.ACTDR6Lensing(os.path.join(DATA, 'act-dr6', 'v1.2'))
        sd = lens.load_shear(os.path.join(DATA, 'kids1000', 'xipm_k1000.fits'), 'kids1000')
        self.sm = lens.ShearModel(sd, geom)
        self.Ps, _ = self.sm.grid.arrays(self.tpl)
        self.Psl, _ = self.sm.grid.arrays(self.tpl, nonlinear=False)
        self.Cinv = np.linalg.inv(sd['cov'])
        self.d = sd['data']
        self.exc_c = np.clip(self.Pz - self.Pl, 0.0, None)
        self.exc_s = np.clip(self.Ps - self.Psl, 0.0, None)

    def full(self, c):
        """C_L^kk on the multipoles 0 to 4000 from the grid's multipoles."""
        L = np.arange(0, 4001)
        out = np.interp(L, self.Lc, c)
        out[:2] = 0.0
        return out

    def stats(self, Pc, Ps):
        """Amplitudes (data = alpha x model), their errors and chi2 at alpha = 1 for Planck, ACT and the shear, for a
        power Pc on the lensing grid and Ps on the shear grid."""
        c = self.full(self.grid.cl(Pc, self.kern))
        ap, ape = self.pl.amplitude(c)
        aa, aae = self.act.amplitude(c)
        v = self.sm.vector(Ps)
        a = float((v @ self.Cinv @ self.d) / (v @ self.Cinv @ v))
        r1 = self.d - v
        return dict(pl_alpha=float(ap), pl_err=float(ape), pl_chi2=float(self.pl.chi2(c)),
                    act_alpha=float(aa), act_err=float(aae), act_chi2=float(self.act.chi2(c)),
                    sh_alpha=a, sh_chi2=float(r1 @ self.Cinv @ r1))

    def comp(self, grid):
        """comp(k, z) = f_b + (1 - f_b) A T_cap(k, z) on a Limber grid."""
        return lc.FB + (1.0 - lc.FB) * lc.A_PATTERN * lc.pattern_transfer(grid.k, grid.z[None, :])

    def at(self):
        """The two readings of the pattern: 'pattern', comp^2 P_nl, and 'restored', comp^2 P_lin + max(P_nl - P_lin, 0)."""
        cc, cs = self.comp(self.grid), self.comp(self.sm.grid)
        return {'pattern': self.stats(cc ** 2 * self.Pz, cs ** 2 * self.Ps),
                'restored': self.stats(cc ** 2 * self.Pl + self.exc_c, cs ** 2 * self.Psl + self.exc_s)}

    def lcdm(self):
        """The standard model: the Planck fit's nonlinear power."""
        return self.stats(self.Pz, self.Ps)
