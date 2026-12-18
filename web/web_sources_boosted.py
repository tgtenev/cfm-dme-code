r"""The web under the rule of gathered mass with a share of the dark sessile mass inside each body's edge boosted with
the body.

The question. Under the rule the law boosts neither the dark sessile mass nor the baryons in the cosmic proportion to
it (Paper II §2.2). This script puts the opposite to the web's lensing: a share of the dark sessile mass that the body
correlates round itself, inside its edge, enters the law's source beside the body's gathered mass.

What it computes. web_edges.py with the edge at one binding radius in each of the three profiles of halo_model.py,
under the rule's drive on the grid of ambient fields extended to 1e-5 a_MOND, the binding radii read from the run edges
at every field. In each profile a share s of the dark sessile mass inside the binding radius r_b enters the source:

    source(<r) = M_g(<r) + s M_c(<r) [r < r_b],      profile = nu[source] - s M_c(<r) [r < r_b],

where M_g is the gathered mass of Eq. (7) and M_c the dark sessile mass correlated with the body, the two-halo term of
the capped pattern with the body's bias. That mass stays in the linear pattern, so the profile holds the gathered
baryons and the phantom mass of the whole source; beyond the edge it holds neither. The three profiles hold the shares
0.03, 0.1836 and 1; the second is about the baryons in the cosmic proportion to that dark mass, which carry the same
pattern. Standard halos stand above 10^13 solar masses and the baryons outside bodies on the linear field, as in
web_edges.py, whose row at one binding radius is the reference, 493.8.

It supports Paper II §4.2: boosted with its body, the dark sessile mass inside each edge would put the shear at 40
times the data, and every baryon inside the edges at 8.5 times.

Inputs: the runs base (stage 1) and edges (stages 2 and 5); under the data folder given as the first argument (default
data/ at the repository root) those of samples.Web (planck2018-lensing/, act-dr6/v1.2/, kids1000/xipm_k1000.fits).
Outputs: web/web_sources_boosted-results.txt, and the run folder runs/web-sources-boosted/halos/, which keeps the
profiles M_c in sessile_mass_profiles.npz.
Commands, from the repository root:
    python -I -B web/web_sources_boosted.py data --workers 6     the run, about fifteen minutes
    python -I -B web/web_sources_boosted.py data --report        the results file from the stored stages, a few seconds
Needs numpy, scipy, astropy and camb.
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SHARES = (0.03, 0.1836, 1.0)
os.environ['RUN_NAME'] = 'web-sources-boosted'
sys.path.insert(0, HERE)
import web_bodies as wb  # noqa: E402

np, lc, hm, runs = wb.np, wb.lc, wb.hm, wb.runs
BIND_CK = runs.checkpoints('halos', 'edges')
OUTFILE = os.path.join(HERE, 'web_sources_boosted-results.txt')
SESSILE = {}
R_HOLD = 100.0


def binding(iz, ie):
    """The binding radius of every body at one redshift and ambient field, in physical Mpc, from the run edges."""
    with np.load(os.path.join(BIND_CK, f'stage2_z{iz:02d}.npz'), allow_pickle=False) as d:
        assert d['reach'].shape[0] == hm.EGRID.size, (BIND_CK, d['reach'].shape, hm.EGRID.size)
        return d['reach'][ie].copy()


def kernel(r, k):
    """K[r, k] with M(<r) = K @ rho~(k): M(<r) = (2/pi) int dk rho~(k) (sin kr - kr cos kr)/k on a log grid."""
    lk = np.log(k)
    w = np.empty_like(k)
    w[1:-1] = 0.5 * (lk[2:] - lk[:-2])
    w[0] = 0.5 * (lk[1] - lk[0])
    w[-1] = 0.5 * (lk[-1] - lk[-2])
    x = np.outer(r, k)
    return (2.0 / math.pi) * (np.sin(x) - x * np.cos(x)) * w[None, :]


def sessile_profiles(s1):
    """M_c(<r) on hm.RGRID for every redshift and body at a share of one: the two-halo term of the capped pattern of
    the dark sessile mass with the body's bias. No dark sessile mass is gathered round a body, so it has no one-halo
    term. Beyond 100 Mpc the enclosed mass is held at its value there."""
    import lensing_common as lens
    tpl = lens.Template(zs=np.unique(np.concatenate([hm.ZTAB, [0.05]])), kmax=50.0)
    h = tpl.h
    r = hm.RGRID
    k2 = np.geomspace(1e-4, 5.0, 8000)                   # h/Mpc comoving
    rho_m = lc.RHO_CRIT0_H2 * hm.OM
    out = np.zeros((hm.ZTAB.size, hm.LOGM.size, r.size))
    for iz, z in enumerate(hm.ZTAB):
        P = tpl.P(np.full_like(k2, z), k2, nonlinear=False)
        rho2 = (1.0 - hm.FB) * lc.A_PATTERN * rho_m * P * lc.pattern_transfer(k2, z)
        two = kernel(r * (1.0 + z) * h, k2) @ rho2 / h
        far = r > R_HOLD
        two[far] = two[np.where(far)[0][0] - 1]
        out[iz] = s1['bias'][iz][:, None] * two[None, :]
    return out


_BODIES = hm.bodies_at


def bodies_at_sessile(s1, iz):
    b = _BODIES(s1, iz)
    b['msessile'] = np.ascontiguousarray(SESSILE['all'][iz])
    return b


def _task2_sources(a):
    """web_edges._task2_binding at one binding radius, with a share of the dark sessile mass inside the edge in the
    source in each profile."""
    iz, ie, z, e, b = a
    rb = binding(iz, ie)
    r = hm.RGRID
    Mb = wb._BARYONS(r, b)
    Mc = b['msessile']
    mtot = Mb[:, -1]
    rm = r * lc.MPC
    nm = Mb.shape[0]
    rh = np.maximum(rb, 1e-6)
    loss = mtot[:, None] * np.minimum(1.0, (r[None, :] / rh[:, None]) ** 3)
    gath = np.maximum(Mb - loss, 0.0)
    inside = r[None, :] < rh[:, None]
    prof = np.empty((3, nm, r.size))
    mnet = np.empty((3, nm))
    for s, sh in enumerate(SHARES):
        extra = sh * Mc * inside
        gN = lc.G * (gath + extra) * lc.MSUN / rm[None, :] ** 2
        g = lc.internal_boost_unboosted_external(gN, e * lc.A_MOND)
        prof[s] = g * rm[None, :] ** 2 / lc.G / lc.MSUN - extra
        mnet[s] = mtot + np.max(prof[s] - gath, axis=1)            # the baryons and the largest phantom enclosed
    u = hm.transform(prof, hm.transform_matrix(z))
    return iz, ie, u, mnet, rb, mnet[1].copy(), rb.copy()


hm._task2 = _task2_sources
hm.bodies_at = bodies_at_sessile
if 'gal13:none' not in hm.VARIANTS_MAIN:
    hm.VARIANTS_MAIN.append('gal13:none')
for lst in (hm.VARIANTS_SENS, hm.VARIANTS_LIT, hm.VARIANTS_200M, hm.VARIANTS_SPREAD):
    lst[:] = []


def report():
    ref = wb.load(BIND_CK, 'stage5.json')
    new4, new5 = wb.load(hm.CK, 'stage4.json'), wb.load(hm.CK, 'stage5.json')
    kc = hm.KEY
    cell = lambda s, k, c: f'{1 / s[k]:6.3f} ({s[c]:7.1f})'
    row = lambda s: f"Planck {cell(s, 'pl_alpha', 'pl_chi2')}  ACT {cell(s, 'act_alpha', 'act_chi2')}  shear {cell(s, 'sh_alpha', 'sh_chi2')}"
    iz = hm.zi(0.25)
    L = ["The web under the rule with a share of the dark sessile mass inside each body's edge in the law's source (web_sources_boosted.py)", lc.banner(),
         f'setup: {lc.bg.label()}; {lc.pattern_label()}; the edge at one binding radius; standard halos above 10^13 solar masses, the baryons outside bodies on the linear field',
         f'this run: {wb.rel(hm.CK)}',
         'Model over data is the inverse of the fitted amplitude; chi2 at unit amplitude. Planck 2018 lensing (9 bins), ACT DR6 lensing (10 bins),',
         'KiDS-1000 shear (225 points, intrinsic alignment off), each at its own fixed point of the ambient field.', '']
    L.append(f"  {'the reference: the run edges at one binding radius':58s} {row(ref['fixed'][f'gal13:continuous|{kc}'])}")
    for mode, sh in zip(hm.MODES, SHARES):
        key = f'gal13:{mode}|{kc}'
        lab = f'a share of {sh:g} of the dark sessile mass in the source' + (', the baryons in the cosmic proportion' if abs(sh - 0.1836) < 1e-9 else '')
        L.append(f'  {lab:58s} {row(new5["fixed"][key])}')
        L.append(f"  {'':58s} ambient field at z = 0.25 {new4['fixed'][key]['e'][iz]:.6f} a_MOND; phantom mass at z = 0, the largest enclosed, "
                 f"{new4['fixed'][key]['omega_net'][0]:.3f} of the critical density")
    for var, lab in (('std-bodies', 'standard halos for every body'), ('faults', 'the pattern alone, no bodies')):
        L.append(f"  {lab:58s} {row(new5['fixed'][f'{var}|{kc}'])}")
    text = '\n'.join(L) + '\n'
    with open(OUTFILE, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    print(text)


def main():
    if '--report' not in sys.argv:
        wb.copy_base_stages()
        s1 = hm.load_npz(hm.ck_path(1))
        cpath = os.path.join(hm.CK, 'sessile_mass_profiles.npz')
        if os.path.exists(cpath):
            SESSILE['all'] = hm.load_npz(cpath)['all']
        else:
            SESSILE['all'] = sessile_profiles(s1)
            hm.save_npz(cpath, all=SESSILE['all'])
        wb.make_run()
    report()


if __name__ == '__main__':
    main()
