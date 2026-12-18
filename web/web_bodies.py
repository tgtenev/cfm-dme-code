r"""The web's halo model with every body's boost ended at its edge, and the run with the edges at Lagrangian radii.

The bodies. Paper II §2.2 takes the gathered mass of a body of baryonic mass M_b as its baryons less a uniform loss
inside its edge r_e, Eq. (7),

    M_g(<r) = M_b(<r) - M_b min(1, r^3 / r_e^3),

and the law boosts the field of that mass in the ambient field, so that the body's effective profile is
nu[M_g(<r)] and returns to zero at the edge. This module changes stage 2 of common/halo_model.py accordingly: each of
the three profiles of a body holds that effective profile with its own edge, and nothing else ends the boost. The
baryons in the cosmic proportion to the dark sessile mass are already in the web's two-halo term, which counts the
baryons at their cosmic share, so the baryons' own transforms of stage 2 are set to zero, and the halo model's terms
    F = sum n b (u_eff - u_b) / rho_m,     Q = sum n u_eff^2 / rho_m^2
become the two-halo and one-halo terms of the bodies' boosted fields of gathered mass.

The drive. Under the rule's drive (the default) a body's drive holds the field of the other bodies' gathered mass
alone, so the power behind the ambient field is that of the bodies' boosted fields, (F - F_std)^2 P_lin + (Q - Q_std),
with no dark sessile mass, no baryons outside bodies and no standard halos (p_op_gathered). Those fields give an
ambient field of 0.00003 to 0.00005 a_MOND (Paper II §3.1), so the run takes the grid of ambient fields extended to
1e-5 a_MOND (halo_model.extend_ambient_grid), and the fixed point is held at the lowest field of the bodies' tables
(field_floor), which it does not reach. With the environment variable DRIVE=whole the drive holds the whole field,
the rms field of the reading's whole effective power, as halo_model.py computes it, on the grid of 21 fields from
0.002 to 0.4 a_MOND. The other scripts of web/ import this module, set the edges of their own bodies and take the
drive from DRIVE.

The run. Run directly, the script makes the run lagrangian-edges (common/runs.py): under the rule's drive, every body's
edge at 0.75, 1 and 1.5 times the Lagrangian radius of its standard halo, the sphere that holds its M200c at the mean
matter density, physical at the body's redshift, in the three profiles. halo_model.py's readings then hold:
    'none'         the edge at 0.75 Lagrangian radii,
    'continuous'   the edge at one Lagrangian radius,
    'point-wise'   the edge at 1.5 Lagrangian radii,
each for the law on every body and for the law below 10^13 solar masses with standard halos above. The stages that do
not depend on the law (stage 1) are copied from the run base, the ambient field is solved to its fixed point on the new
power, and the results compare each reading with the same reading of the run base, the law on every body without end,
held beyond or ended at the binding radius. It supports Paper II §4.2, Table 1: with standard halos above the threshold
and the baryons outside bodies on the linear field, edges at one and 1.5 Lagrangian radii give the shear 416.7 and
582.8 (-77 and +89 against the edge at the binding radius, 493.8 in web_edges-results.txt).

Inputs: the run base (stage 1, and stages 4 and 5 for the comparison); under the data folder given as the first
argument (default data/ at the repository root) those of samples.Web (planck2018-lensing/, act-dr6/v1.2/,
kids1000/xipm_k1000.fits).
Output: web/web_bodies-lagrangian-results.txt, and the run folder runs/lagrangian-edges/halos/.
Commands, from the repository root:
    python -I -B web/web_bodies.py data --workers 6      the run, about an hour on 6 workers, most of it stage 2
    python -I -B web/web_bodies.py data --report         the results file from the stored stages, a few seconds
Needs numpy, scipy, astropy and camb.
"""
import json
import math
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DRIVE = os.environ.get('DRIVE', 'gathered')
assert DRIVE in ('gathered', 'whole'), DRIVE
if __name__ == '__main__':
    if DRIVE != 'gathered':
        raise SystemExit('the run lagrangian-edges is made under the rule\'s drive; unset DRIVE')
    os.environ['RUN_NAME'] = 'lagrangian-edges'
sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
import numpy as np  # noqa: E402
import law_common as lc  # noqa: E402
import binding as bnd  # noqa: E402
import runs  # noqa: E402
import halo_model as hm  # noqa: E402

if DRIVE == 'gathered' and hm.EGRID_OFFSET == 0:
    # a new run under the rule's drive; a run whose stage 2 is stored has adopted its own grid on import
    hm.extend_ambient_grid()
BASE_CK = runs.checkpoints('halos', 'base')
COPY = ('stage1.json', 'stage1.npz')
SCALES = (0.75, 1.0, 1.5)                            # the edges of the three profiles, in Lagrangian radii
OUTFILE = os.path.join(HERE, 'web_bodies-lagrangian-results.txt')
_BARYONS = hm.baryon_mass
_STAGE2 = hm.stage2


def lagrangian_radius(z):
    """The Lagrangian radius of every body of the mass grid, the sphere that holds its M200c at the mean matter
    density, in physical Mpc at the redshift z."""
    M = 10.0 ** hm.LOGM * hm.H
    return (3.0 * M / (4.0 * math.pi * hm.RHO_M)) ** (1.0 / 3.0) / hm.H / (1.0 + z)


def gathered_profiles(r, Mb, edges, e):
    """The effective profile nu[M_g(<r)] of Eq. (7) for every body, with the baryons' enclosed masses Mb (bodies,
    radii), the edges (physical Mpc, one per body) and the ambient field e (a_MOND); also the gathered mass M_g."""
    mtot = Mb[:, -1]
    rm = r * lc.MPC
    loss = mtot[:, None] * np.minimum(1.0, (r[None, :] / edges[:, None]) ** 3)
    mg = np.maximum(Mb - loss, 0.0)
    gN = lc.G * mg * lc.MSUN / rm[None, :] ** 2
    g = lc.internal_boost_unboosted_external(gN, e * lc.A_MOND)
    return g * rm[None, :] ** 2 / lc.G / lc.MSUN, mg


def _task2_lagrangian(a):
    """halo_model._task2 with the gathered mass of Eq. (7) in each profile, its edge at a multiple of the Lagrangian
    radius. Stage 2 stores the edge of the third profile in place of the binding radius."""
    iz, ie, z, e, b = a
    r = hm.RGRID
    Mb = _BARYONS(r, b)
    mtot = Mb[:, -1]
    nm = Mb.shape[0]
    prof = np.empty((3, nm, r.size))
    mnet = np.empty((3, nm))
    edge = np.zeros(nm)
    for s, sc in enumerate(SCALES):
        edge = sc * lagrangian_radius(z)
        prof[s], mg = gathered_profiles(r, Mb, edge, e)
        mnet[s] = mtot + np.max(prof[s] - mg, axis=1)        # the baryons and the largest phantom enclosed
    u = hm.transform(prof, hm.transform_matrix(z))
    return iz, ie, u, mnet, edge, mnet[2].copy(), edge.copy()


def stage2_gathered(args):
    """halo_model.stage2 with the baryons' own transforms set to zero: the profiles hold the gathered mass alone."""
    ok, why = _STAGE2(args)
    d = hm.load_npz(hm.ck_path(2))
    d['ub'] = np.zeros_like(d['ub'])
    hm.save_npz(hm.ck_path(2), **d)
    return ok, why


def p_op_gathered(self, var, iz, e, A):
    """The power behind the ambient field under the rule's drive: the bodies' boosted fields of gathered mass alone,
    with no dark sessile mass, no baryons outside bodies and no standard halos."""
    p = self.parse(var)
    core = p['core']
    if core in ('faults', 'std-bodies'):
        Pk = np.zeros(hm.KTAB.size)
    else:
        T = self.tab[p['tabset']]
        g = T['law'] if core in hm.MODES else T[f"gal{float(core[3:].split(':')[0]):g}"]
        F, Q = self.parts(core, p['tabset'], iz, e * p['escale'])
        Pk = (F - g['F0'][iz]) ** 2 * self.Plin[iz] + (Q - g['Q0'][iz])
    return np.exp(np.interp(self.lkop, self.lk, np.log(np.maximum(Pk, 1e-300))))


_FIELD = hm.Model.field


def field_floor(self, var, iz, e, A, R):
    """The ambient field, held at the lowest field of the bodies' tables, below which the tables would extrapolate the
    phantom mass as the inverse of the field."""
    return max(_FIELD(self, var, iz, e, A, R), float(hm.EGRID[0]))


hm._task2 = _task2_lagrangian
hm.stage2 = stage2_gathered
if DRIVE == 'gathered':
    hm.Model.p_op = p_op_gathered
    hm.Model.field = field_floor


class _CappedBaryons:
    """law_common as halo_model sees it, with a transfer that puts the baryons outside bodies on the capped pattern."""

    def __getattr__(self, name):
        return getattr(lc, name)

    @staticmethod
    def pattern_transfer(k_h, z):
        return (lc.pattern_transfer(k_h, z) - hm.FB) / hm.FF


def capped_baryons():
    """Put the baryons outside bodies on the capped pattern of the dark sessile mass. halo_model.py writes the web's
    two-halo amplitude as f_b + (1 - f_b) A X(k, z), the baryons on the linear field and the dark sessile mass under
    its cap X; with the baryons on the capped pattern as well it is [f_b + (1 - f_b) A] X(k, z), which the transfer
    (X - f_b) / (1 - f_b) gives at the amplitude A = 1 of this background."""
    assert abs(hm.A_REC - 1.0) < 1e-12, hm.A_REC
    hm.lc = _CappedBaryons()


def copy_base_stages():
    """Copy the stages that do not depend on the law from the run base."""
    os.makedirs(hm.CK, exist_ok=True)
    for f in COPY:
        dst = os.path.join(hm.CK, f)
        if not (os.path.exists(dst) and os.path.getsize(dst) > 0):
            shutil.copyfile(os.path.join(BASE_CK, f), dst)


def rel(path):
    """A path relative to the repository root, as the results files print it."""
    return os.path.relpath(path, runs.ROOT).replace('\\', '/')


def load(ck, name):
    with open(os.path.join(ck, name), encoding='utf-8') as f:
        return json.load(f)


def make_run():
    """The halo model's stages that the run folder does not hold yet, then halo_model.py's own results file."""
    if '--resume' not in sys.argv:
        sys.argv.append('--resume')
    print(lc.banner(), file=sys.stderr)
    copy_base_stages()
    hm.main()


def compare():
    base4, base5 = load(BASE_CK, 'stage4.json'), load(BASE_CK, 'stage5.json')
    new4, new5 = load(hm.CK, 'stage4.json'), load(hm.CK, 'stage5.json')
    L = ["The web with every body's boost ended at an edge set by the Lagrangian radius, under the rule's drive (web_bodies.py)",
         lc.banner(),
         f'setup: {lc.bg.label()}; {lc.pattern_label()}; the edges of the three profiles: 0.75, 1 and 1.5 Lagrangian radii',
         f'the run base: {rel(BASE_CK)}', f'this run:     {rel(hm.CK)}',
         'Model over data is the inverse of the fitted amplitude; chi2 at unit amplitude. Planck 2018 lensing (9 bins), ACT DR6 lensing (10 bins),',
         'KiDS-1000 shear (225 points, intrinsic alignment off), each at its own fixed point of the ambient field: the run base -> this run.',
         'The run base holds the law on every body with no end or held beyond or ended at the binding radius; this run holds in each the gathered mass,',
         'the baryons less a uniform loss inside the edge.',
         '']
    iz = hm.zi(0.25)
    edge = dict(zip(hm.MODES, (f'edge at {s:g} Lagrangian radii' for s in SCALES)))
    for var in ('gal13:point-wise', 'gal13:continuous', 'point-wise', 'continuous', 'none', 'faults', 'std-bodies'):
        key = f'{var}|{hm.KEY}'
        a, b = base5['fixed'][key], new5['fixed'][key]
        cell = lambda k, c: f"{1 / a[k]:6.3f} ({a[c]:7.1f}) -> {1 / b[k]:7.3f} ({b[c]:8.1f})"
        ea, eb = base4['fixed'][key]['e'][iz], new4['fixed'][key]['e'][iz]
        ra, rb = base4['fixed'][key]['omega_reach'][0], new4['fixed'][key]['omega_reach'][0]
        mode = var.split(':')[-1]
        L.append(f"  {hm.label(var):44s} [{edge.get(mode, 'no bodies under the law')}]")
        L.append(f"  {'':44s} Planck {cell('pl_alpha', 'pl_chi2')}  ACT {cell('act_alpha', 'act_chi2')}  shear {cell('sh_alpha', 'sh_chi2')}")
        # on the extended grid this run's field lies far below 0.0001, so it is given to six decimals
        ef = new4['fixed'][key]['e']
        L.append(f"  {'':44s} ambient field at z = 0.25 {ea:.4f} -> {eb:.6f} a_MOND, and at z = 0, 0.5, 1 in this run "
                 + ', '.join(f'{ef[hm.zi(z)]:.6f}' for z in (0.0, 0.5, 1.0))
                 + f"; phantom mass at z = 0, within the binding radius -> the largest enclosed, {ra:.3f} -> {rb:.3f} of the critical density")
    text = '\n'.join(L) + '\n'
    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print(text)


def main():
    if '--report' not in sys.argv:
        make_run()
    compare()


if __name__ == '__main__':
    main()
