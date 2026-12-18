r"""The seven relaxed Chandra clusters of Vikhlinin et al. (2006, ApJ 640, 691): their hydrostatic masses, their
baryons, and the boost law and MOND on those baryons.

What it computes. The paper's Table 2 gives an analytic model of n_p n_e for each cluster and its Eq. (9) the average
3D temperature profile, T/T_mg as a function of r/r500, which the clusters above 2.5 keV follow to within 15 percent
at r > 0.05 r500. The hydrostatic mass is the paper's Eq. (7),
    M(r) = -3.71e13 Msun T[keV] r[Mpc] (dln rho_g/dln r + dln T/dln r),
with the gas density rho_g = 1.252 m_p (n_p n_e)^(1/2), in the paper's units (H0 = 72, Omega_m = 0.3). The rebuilt
M2500 and M500 are checked against its Table 3. The stars are an assumption: the stellar fraction within r500 of
Giodini et al. (2009), f_* = 0.05 (M500/5e13 Msun)^-0.37, of which 1e12 Msun is a central galaxy (Hernquist, a = 20
kpc) and the rest follows the total mass. The sample is the seven clusters above 2.5 keV, A2390 excluded.

The script prints, at x = r/r500 from 0.05 to 1, per cluster and as the median of the seven:
  - the baryons' share of the hydrostatic mass, which is their Newtonian field over the hydrostatic field;
  - the total field of the hydrostatic mass in units of the law's scale a0, and the range of the cores' fields in
    units of a_MOND = 1.2e-10 m/s^2;
  - the boost law at the working pair on every baryon with no dark mass, g_law(baryons)/g_HSE;
  - MOND's simple function at a_MOND on the same baryons;
  - the law's ratio with the stellar mass halved and doubled.
It supports Paper II §5.1 and Figure 5: the baryons' Newtonian field at 0.10 to 0.13 of the hydrostatic field, the
law with every baryon gathered at 0.24 of the field in the cores and 0.55 at r500, the stars moving the core value
between 0.20 and 0.30, the cores' total fields of 1.8 to 3.4 a_MOND, MOND's simple function close to the law, and
the clusters' M500c of 3.1e14 to 8.3e14 solar masses. Its figure data hold, per cluster, the hydrostatic field and
the baryons' share on a grid of 60 radii, which the scripts of the groups and clusters read.

Inputs, under the data folder given as the first argument (default data/ at the repository root):
    vikhlinin2006/x/mprof.tex   the TeX source of Vikhlinin et al. (2006), arXiv:astro-ph/0507092
Outputs: groups-clusters/chandra_clusters-results.txt (also printed) and groups-clusters/chandra_clusters-figdata.json.
Command, from the repository root (a few seconds):
    python -I -B groups-clusters/chandra_clusters.py data
Needs numpy and scipy.
"""
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'common'))
sys.stdout.reconfigure(encoding='utf-8')
import law_common as lc  # noqa: E402
import runs  # noqa: E402

DATA = runs.data_folder(sys.argv)
TEX = os.path.join(DATA, 'vikhlinin2006', 'x', 'mprof.tex')
RESULTS = os.path.join(HERE, 'chandra_clusters-results.txt')
FIGDATA = os.path.join(HERE, 'chandra_clusters-figdata.json')
H72 = 0.72
SAMPLE = ['A133', 'A383', 'A478', 'A907', 'A1413', 'A1795', 'A2029']   # T > 2.5 keV, A2390 excluded
M_P_G = 1.67262192e-24          # g
GCM3_TO_MSUN_MPC3 = (MPC_CM := 3.0856775814913673e24) ** 3 / 1.98847e33


def clean(s):
    s = s.replace('\\pz', '').replace('\\dotfill', '').replace('$', '').strip()
    return s


def parse_tables():
    t = open(TEX, encoding='latin-1').read()

    def table(label):
        i = t.index(label)
        a = t.index('\\startdata', i)
        b = t.index('\\enddata', a)
        return t[a + len('\\startdata'):b]
    out = {}
    for row in table('tab:sample').split('\\\\'):
        f = [clean(x) for x in row.split('&')]
        if len(f) >= 4 and f[0]:
            out.setdefault(f[0].replace('\\,', '').replace('~', ''), {})['z'] = float(f[1])
    for row in table('tab:rhogas:fit').split('\\\\'):
        f = [clean(x) for x in row.split('&')]
        if len(f) < 11 or not f[0]:
            continue
        name = f[0].replace('\\,', '').replace('~', '')
        nd = lambda s: None if 'nodata' in s else float(s)
        out.setdefault(name, {}).update(dict(rdet=float(f[1]), n0=float(f[2]), rc=float(f[3]), rs=float(f[4]),
                                             alpha=float(f[5]), beta=float(f[6]), eps=float(f[7]),
                                             n02=nd(f[8]), rc2=nd(f[9]), beta2=nd(f[10])))
    for row in table('tab:masses').split('\\\\'):
        f = [clean(x) for x in row.split('&')]
        if len(f) < 7 or not f[0]:
            continue
        name = f[0].replace('\\,', '').replace('~', '')
        num = lambda s: None if 'nodata' in s else float(re.split(r'\\pm|\^', s)[0])
        out.setdefault(name, {}).update(dict(r500=num(f[1]), Tspec=num(f[2]), Tmg=num(f[3]), c500=num(f[4]),
                                             M2500=num(f[5]), M500=num(f[6])))
    return out


class Cluster:
    def __init__(self, name, p):
        self.name, self.p = name, p
        self.z = p['z']
        self.r500 = p['r500'] / 1e3          # Mpc
        self.r = np.geomspace(1e-3, 4.0, 3000)  # Mpc
        self.npne = self._npne(self.r * 1e3)
        self.rho_g = 1.252 * M_P_G * np.sqrt(self.npne) * GCM3_TO_MSUN_MPC3      # Msun/Mpc^3
        lr = np.log(self.r)
        dV = 4.0 * math.pi * self.r ** 3 * np.gradient(lr)
        self.Mgas = np.cumsum(self.rho_g * dV)
        self.T = self._T(self.r)
        dlnrho = np.gradient(np.log(self.rho_g), lr)
        dlnT = np.gradient(np.log(self.T), lr)
        self.Mhse = -3.71e13 * self.T * self.r * (dlnrho + dlnT)

    def _npne(self, rk):
        p = self.p
        g = 3.0
        a = p['n0'] * 1e-3
        x = rk / p['rc']
        v = a * a * x ** (-p['alpha']) / (1 + x * x) ** (3 * p['beta'] - p['alpha'] / 2) \
            / (1 + (rk / p['rs']) ** g) ** (p['eps'] / g)
        if p['n02'] is not None:
            b = p['n02'] * 1e-1
            v = v + b * b / (1 + (rk / p['rc2']) ** 2) ** (3 * p['beta2'])
        return v

    def _T(self, r):
        x = r / self.r500
        y = (x / 0.045) ** 1.9
        return self.p['Tmg'] * 1.35 * (y + 0.45) / (y + 1.0) / (1.0 + (x / 0.6) ** 2) ** 0.45

    def M_at(self, arr, r):
        return np.interp(np.log(r), np.log(self.r), arr)

    def overdensity_radius(self, Delta):
        rc = lc.rho_crit_phys(self.z, h=H72, om=0.30)
        f = self.Mhse - Delta * rc * 4.0 / 3.0 * math.pi * self.r ** 3
        sel = np.where((f[:-1] > 0) & (f[1:] <= 0) & (self.r[:-1] > 0.05))[0]
        i = sel[0]
        r = self.r[i] - f[i] * (self.r[i + 1] - self.r[i]) / (f[i + 1] - f[i])
        return r, float(self.M_at(self.Mhse, r))


def stars(cl):
    M500 = cl.p['M500'] * 1e14
    fstar = 0.05 * (M500 / 5e13) ** (-0.37)
    Mtot = fstar * M500
    Mbcg = 1e12
    a = 0.02
    bcg = Mbcg * cl.r ** 2 / (cl.r + a) ** 2
    rs = cl.r500 / cl.p['c500']
    m = lambda x: np.log1p(x) - x / (1 + x)
    sat = (Mtot - Mbcg) * m(cl.r / rs) / m(cl.p['c500'])
    return bcg + sat, fstar


def nfw_200(cl):
    """M200c and c200 from the paper's NFW fit (M500, c500)."""
    M500 = cl.p['M500'] * 1e14
    rs = cl.r500 / cl.p['c500']
    m = lambda x: math.log1p(x) - x / (1 + x)
    rc = lc.rho_crit_phys(cl.z, h=H72, om=0.30)
    lo, hi = cl.r500, 4.0 * cl.r500
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        Mm = M500 * m(mid / rs) / m(cl.p['c500'])
        if Mm > 200 * rc * 4 / 3 * math.pi * mid ** 3:
            lo = mid
        else:
            hi = mid
    r200 = 0.5 * (lo + hi)
    return M500 * m(r200 / rs) / m(cl.p['c500']), r200 / rs, r200


LINES = []


def P(s=''):
    LINES.append(s)
    print(s, flush=True)


def main():
    P('Clusters: the Chandra sample of Vikhlinin et al. (2006), clusters above 2.5 keV, A2390 excluded')
    tabs = parse_tables()
    P('\nValidation: masses rebuilt from Table 2 and the average temperature profile, against Table 3')
    P('  cluster   z       r500 (Mpc) rebuilt/paper   M500 (1e14) rebuilt/paper   M2500 rebuilt/paper')
    clusters = []
    for name in SAMPLE:
        cl = Cluster(name, tabs[name])
        r5, M5 = cl.overdensity_radius(500.0)
        r25, M25 = cl.overdensity_radius(2500.0)
        P(f"  {name:7s} {cl.z:.4f}   {r5:.3f}/{cl.r500:.3f}          {M5 / 1e14:5.2f}/{cl.p['M500']:5.2f}            "
          f"{M25 / 1e14:5.2f}/{cl.p['M2500']:5.2f}")
        clusters.append(cl)

    xs = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0])
    xfine = np.geomspace(0.05, 1.0, 60)
    fig = dict(x=xfine, clusters=[])
    for cl in clusters:
        Mst, fstar = stars(cl)
        M200, c200, r200 = nfw_200(cl)
        rr = xfine * cl.r500
        rm = rr * lc.MPC
        Mh = cl.M_at(cl.Mhse, rr)
        Mb = cl.M_at(cl.Mgas, rr) + cl.M_at(Mst, rr)
        g_hse = lc.G * Mh * lc.MSUN / rm ** 2
        g_bar = lc.G * Mb * lc.MSUN / rm ** 2
        nu_simple = 0.5 + np.sqrt(0.25 + lc.A_MOND / g_bar)
        out = dict(name=cl.name, z=cl.z, r500=cl.r500, M500=cl.p['M500'], fstar=fstar, M200=M200, c200=c200,
                   law=lc.law_g(g_bar) / g_hse, mond_simple=nu_simple * g_bar / g_hse)
        out['fb_obs'] = Mb / Mh
        out['X_obs'] = g_hse / lc.A0
        fig['clusters'].append(out)

    def table(key, title):
        P(f'\n{title}')
        P('  cluster  ' + ''.join(f'  x={x:<5.2f}' for x in xs))
        vals = []
        for c in fig['clusters']:
            v = np.interp(np.log(xs), np.log(xfine), c[key])
            vals.append(v)
            P(f"  {c['name']:7s}  " + ''.join(f'  {u:7.3f}' for u in v))
        med = np.median(np.array(vals), axis=0)
        P('  median   ' + ''.join(f'  {u:7.3f}' for u in med))
        return med

    P('\nCluster parameters: M500 (1e14 Msun), stellar fraction, NFW M200c (1e14 Msun) and c200')
    for c in fig['clusters']:
        P(f"  {c['name']:7s}  M500 {c['M500']:5.2f}  f* {c['fstar']:.3f}  M200 {c['M200'] / 1e14:5.2f}  c200 {c['c200']:.2f}")
    med = {}
    med['fb'] = table('fb_obs', 'Observed baryon fraction M_bar(<r)/M_HSE(<r) at x = r/r500')
    med['X'] = table('X_obs', f'Total field of the hydrostatic mass, g_HSE/a0 (a0 = {lc.A0:.4e} m/s^2, the law\'s scale)')
    xa = np.array([np.interp(np.log(xs), np.log(xfine), c['X_obs']) for c in fig['clusters']]) * lc.A0 / lc.A_MOND
    P(f'  in units of a_MOND = {lc.A_MOND:.1e} m/s^2: the cores at x = 0.05 and 0.10, {xa[:, :2].min():.2f} to {xa[:, :2].max():.2f};'
      f' x = 0.05 to 0.20, {xa[:, :3].min():.2f} to {xa[:, :3].max():.2f}; median at x = 0.05 and 0.10, '
      + ', '.join(f'{u:.2f}' for u in np.median(xa[:, :2], axis=0)))
    med['law'] = table('law', 'The boost law on every baryon, no dark mass: g_law(baryons)/g_HSE')
    med['mond_simple'] = table('mond_simple', "MOND's simple function at a_MOND = 1.2e-10 on the same baryons: g/g_HSE")
    # sensitivity of the law's shortfall to the stellar mass
    P('\nSensitivity of the law alone to the stars: median g_law/g_HSE with the stellar mass halved and doubled')
    for fac in (0.5, 2.0):
        vals = []
        for cl in clusters:
            Mst, _ = stars(cl)
            rr = xs * cl.r500
            rm = rr * lc.MPC
            g_hse = lc.G * cl.M_at(cl.Mhse, rr) * lc.MSUN / rm ** 2
            g_bar = lc.G * (cl.M_at(cl.Mgas, rr) + fac * cl.M_at(Mst, rr)) * lc.MSUN / rm ** 2
            vals.append(lc.law_g(g_bar) / g_hse)
        P(f'  stars x {fac}: ' + ''.join(f'  {u:7.3f}' for u in np.median(np.array(vals), axis=0)))
    fig['median'] = med
    fig['xs'] = xs
    lc.dump(FIGDATA, fig)
    P(f'\nfigure data: {os.path.basename(FIGDATA)}')
    with open(RESULTS, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(LINES) + '\n')


if __name__ == '__main__':
    main()
