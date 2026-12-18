r"""Shared pieces of the measurement of the satellite shares on the GAMA groups (Paper II §3.2 and Appendix C).

This module holds what satellite_shares.py, gama_spectroscopic_shares.py, kids_bright_isolation.py and
mass_conventions.py share: the distances, the survey regions, the readers of the GAMA
group catalogue G3C and of the KiDS-bright catalogue, the stellar masses in the convention of Brouwer et al. (2021),
the observed u - r colour that both lens papers split their types by, and the isolation criterion of the lens papers.
It runs nothing by itself.

Conventions, each read from the papers (Brouwer et al. 2021; Mistele et al. 2024) or from the catalogue's own page:
- distances: flat LCDM with Omega_m = 0.2793 and H0 = 70 km/s/Mpc, the background of Brouwer et al. (2021), which
  Mistele et al. (2024) keep "for consistency"; the isolation radii 3 and 4 h70^-1 Mpc are then 3 and 4 Mpc;
- the isolation sphere. The papers do not state how the 3D distance is formed. kids_bright_isolation.py finds that
  their published counts are reproduced (Brouwer et al.'s 259,383 isolated lenses to 2 percent, Mistele et al.'s
  isolated shares bin by bin) when each galaxy sits at its angular-diameter distance along its direction and the
  radius is a fixed 3 or 4 Mpc, with every galaxy of the catalogue as a possible neighbour: FRAME = 'da', the default.
  satellite_catalogue.py instead places the galaxies at comoving distances with a proper radius, R (1 + z) Mpc comoving,
  which along the line of sight is a smaller sphere: FRAME = 'proper' (the environment variable ISOLATION_FRAME=proper,
  which satellite_shares.py takes for its output -proper). kids_bright_isolation.py also forms the sphere at comoving
  distances with a comoving radius, frame 'comoving';
- a lens is isolated if no other galaxy with more than 0.1 of its stellar mass lies inside the sphere, and a
  neighbour counts only above the flux limit: every galaxy of the catalogue (the survey's own limit) or, as the
  catalogue of satellites does, only galaxies above a floor of stellar mass;
- the stellar mass of a KiDS-bright galaxy, as Brouwer et al. state it (their Sect. 3.3 and footnote 10): LePhare's
  MASS_BEST plus the fluxscale correction (MAG_GAAP_r - MAG_AUTO_CALIB)/2.5, normalised to GAMA by +0.056 dex. The
  public catalogue lacks MAG_GAAP_r, so it is rebuilt from LePhare's own outputs as the best-fit template's r
  magnitude, MAG_ABS_r + DM(REDSHIFT) + K_COR_r, with LePhare's background (H0 = 70, Omega_m = 0.3);
- the type split of both papers: red (early type) if the observed GAaP colour m_u - m_r exceeds 2.5, rebuilt in the
  same way as (MAG_ABS_u + K_COR_u) - (MAG_ABS_r + K_COR_r). On the 43,595 KiDS-bright galaxies at redshifts 0.1 to
  0.5 that the KiDS-1000 lensing catalogue also holds, the rebuilt u - r lies a median 0.06 mag below the GAaP colour
  less extinction and 0.14 mag below it as catalogued, so the scripts also take the rebuilt colour shifted by those
  amounts.
Inputs, under the data folder given as the first argument (default data/ at the repository root):
    gama-dr4-g3c/G3CGalv10.fits, G3CFoFGroupv10.fits                       the GAMA group catalogue G3C v10
    kids-dr4-brightsample-2026-11-30/KiDS_DR4_brightsample.fits and
        KiDS_DR4_brightsample_LePhare.fits                                  the KiDS-bright catalogue (Bilicki et al. 2021)
"""
import math
import os

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
C_KMS = 299792.458
OM_B, H_B = 0.2793, 0.70                                 # the background of Brouwer et al. (2021)
OM_LP, H_LP = 0.30, 0.70                                 # LePhare's background for the KiDS-bright masses
NORM_GAMA = 0.056                                        # Brouwer et al.: log M*(ANNz2) - log M*(GAMA) = -0.056 dex
F_SAT = 0.1
REGIONS = {'G09': (129.0, 141.0, -2.0, 3.0), 'G12': (174.0, 186.0, -3.0, 2.0), 'G15': (211.5, 223.5, -2.0, 3.0)}
FRAME = os.environ.get('ISOLATION_FRAME', 'da')
assert FRAME in ('da', 'proper'), 'ISOLATION_FRAME is da (the default) or proper'


def _chi_table(om, h, zmax=3.0, n=30001):
    zz = np.linspace(0.0, zmax, n)
    inv_e = 1.0 / np.sqrt(om * (1.0 + zz) ** 3 + 1.0 - om)
    chi = np.concatenate([[0.0], np.cumsum(0.5 * (inv_e[1:] + inv_e[:-1]) * np.diff(zz))]) * C_KMS / (100.0 * h)
    return zz, chi


_ZB, _CHIB = _chi_table(OM_B, H_B)
_ZL, _CHIL = _chi_table(OM_LP, H_LP)


def chi(z):
    """Comoving distance in Mpc in the background of Brouwer et al. (2021)."""
    return np.interp(np.asarray(z, dtype=float), _ZB, _CHIB)


def dist_mod_lephare(z):
    """Distance modulus in LePhare's background, for redshifts above zero."""
    z = np.maximum(np.asarray(z, dtype=float), 1e-6)
    dl = (1.0 + z) * np.interp(z, _ZL, _CHIL)
    return 5.0 * np.log10(dl) + 25.0


def dist_mod_b(z):
    """Distance modulus in the background of Brouwer et al. (2021)."""
    z = np.maximum(np.asarray(z, dtype=float), 1e-6)
    return 5.0 * np.log10((1.0 + z) * chi(z)) + 25.0


def xyz(ra, dec, dist):
    """Cartesian coordinates for the given distances along the given directions."""
    r, d = np.radians(ra), np.radians(dec)
    return np.stack([dist * np.cos(d) * np.cos(r), dist * np.cos(d) * np.sin(r), dist * np.sin(d)], axis=1)


def unit(ra, dec):
    return xyz(ra, dec, np.ones(np.shape(ra)))


def sky_match(ra1, dec1, ra2, dec2, tol_arcsec):
    """For each object of list 1 the index of its nearest object of list 2 and the separation in arcsec; the index is
    -1 beyond the tolerance."""
    t = cKDTree(unit(ra2, dec2))
    bound = 2.0 * math.sin(math.radians(2.0 * tol_arcsec / 3600.0) / 2.0)
    d, i = t.query(unit(ra1, dec1), k=1, distance_upper_bound=bound)
    far = ~np.isfinite(d)
    sep = np.degrees(2.0 * np.arcsin(np.clip(np.where(far, 2.0, d) / 2.0, 0.0, 1.0))) * 3600.0
    i = np.where(~far & (sep < tol_arcsec), i, -1)
    return i, sep


def region_edge(ra, dec):
    """The GAMA equatorial region of each position (0, 1, 2 for G09, G12, G15; -1 outside) and its angular distance
    in degrees to the nearest edge of that region."""
    reg = np.full(np.shape(ra), -1, dtype=int)
    edge = np.full(np.shape(ra), -1.0)
    for k, (r0, r1, d0, d1) in enumerate(REGIONS.values()):
        s = (ra >= r0) & (ra <= r1) & (dec >= d0) & (dec <= d1)
        cd = np.cos(np.radians(dec[s]))
        e = np.minimum.reduce([(ra[s] - r0) * cd, (r1 - ra[s]) * cd, dec[s] - d0, d1 - dec[s]])
        reg[s], edge[s] = k, e
    return reg, edge


def place(z, frame=None):
    """The distance at which the isolation places a galaxy of redshift z, in Mpc: the angular-diameter distance for
    FRAME 'da', the comoving distance otherwise."""
    frame = frame or FRAME
    c = chi(z)
    return c / (1.0 + np.asarray(z, dtype=float)) if frame == 'da' else c


def sphere_radius(r_isol, z, frame=None):
    """The isolation sphere's radius in the coordinates of place() for lenses at redshift z, in Mpc. Its angular
    radius on the sky is the radius over the lens's distance, the same for 'da' and 'proper'."""
    frame = frame or FRAME
    z = np.asarray(z, dtype=float)
    return r_isol * (1.0 + z) if frame == 'proper' else np.full(z.shape, float(r_isol))


def isolated(pos, logm, cand, rcom, floor=None, f=F_SAT, chunk=150_000, nb_mask=None):
    """For each candidate (indices into pos): True if no other galaxy with log stellar mass above log10(f) plus the
    candidate's lies within the candidate's comoving radius rcom, counting only neighbours above the floor (log10
    solar masses; None counts every galaxy) and, if given, only those where nb_mask is True."""
    elig = np.ones(logm.size, dtype=bool) if floor is None else logm > floor
    if nb_mask is not None:
        elig &= nb_mask
    keep = np.where(elig)[0]
    tn = cKDTree(pos[keep])
    out = np.ones(cand.size, dtype=bool)
    lf = math.log10(f)
    for a in range(0, cand.size, chunk):
        ch = cand[a:a + chunk]
        rc = rcom[a:a + chunk]
        tc = cKDTree(pos[ch])
        sm = tc.sparse_distance_matrix(tn, float(rc.max()), output_type='coo_matrix')
        ci, k = ch[sm.row], keep[sm.col]
        bad = (k != ci) & (sm.data < rc[sm.row]) & (logm[k] > logm[ci] + lf)
        out[a + np.unique(sm.row[bad])] = False
    return out


def isolated_brute(pos, logm, cand, rcom, floor=None, f=F_SAT):
    """The same criterion by direct count over every pair, for the known-answer check on a small region."""
    out = np.ones(cand.size, dtype=bool)
    lf = math.log10(f)
    for j, c in enumerate(cand):
        d = np.sqrt(((pos - pos[c]) ** 2).sum(axis=1))
        nb = (d < rcom[j]) & (logm > logm[c] + lf)
        if floor is not None:
            nb &= logm > floor
        nb[c] = False
        out[j] = not nb.any()
    return out


def share(k, n):
    """A share with its binomial error, as (p, sigma); (nan, nan) for an empty set."""
    if n == 0:
        return float('nan'), float('nan')
    p = k / n
    return p, math.sqrt(max(p * (1.0 - p), 1.0 / n) / n)


def read_g3c(data_dir):
    """The galaxies of G3CGal v10 in the three equatorial regions, with their groups' properties from G3CFoFGroup v10:
    a dict of arrays."""
    from astropy.io import fits
    gdir = os.path.join(data_dir, 'gama-dr4-g3c')
    with fits.open(os.path.join(gdir, 'G3CGalv10.fits'), memmap=False) as h:
        g = h[1].data
        out = {k: np.array(g[k]) for k in ('CATAID', 'RA', 'Dec', 'Z', 'Rpetro', 'GroupID', 'RankIterCen', 'RankBCG',
                                            'CoSepIterCen', 'SURVEY_CODE')}
    with fits.open(os.path.join(gdir, 'G3CFoFGroupv10.fits'), memmap=False) as h:
        gr = h[1].data
        grp = {k: np.array(gr[k]) for k in ('GroupID', 'Nfof', 'IterCenCATAID', 'BCGCATAID', 'IterCenZ', 'Zfof',
                                             'GroupEdge', 'Zcomp', 'MassAfunc')}
    out['RA'] = out['RA'].astype(float)
    out['Dec'] = out['Dec'].astype(float)
    out['Z'] = out['Z'].astype(float)
    reg, edge = region_edge(out['RA'], out['Dec'])
    keep = reg >= 0
    out = {k: v[keep] for k, v in out.items()}
    out['region'], out['edge'] = reg[keep], edge[keep]
    # the group of each galaxy
    order = np.argsort(grp['GroupID'])
    gid = grp['GroupID'][order]
    j = np.searchsorted(gid, out['GroupID'])
    j = np.clip(j, 0, gid.size - 1)
    ingrp = (out['GroupID'] > 0) & (gid[j] == out['GroupID'])
    assert np.all(ingrp == (out['GroupID'] > 0)), 'a grouped galaxy has no group in G3CFoFGroup'
    for k in ('Nfof', 'IterCenCATAID', 'BCGCATAID', 'IterCenZ', 'Zfof', 'GroupEdge', 'Zcomp', 'MassAfunc'):
        v = grp[k][order][j]
        out[k] = np.where(ingrp, v, 0 if v.dtype.kind in 'iu' else np.nan)
    out['grouped'] = ingrp
    out['sat_iter'] = ingrp & (out['CATAID'] != out['IterCenCATAID'])
    out['sat_bcg'] = ingrp & (out['CATAID'] != out['BCGCATAID'])
    out['groups'] = grp
    return out


def read_kids_bright(data_dir):
    """The KiDS-bright catalogue of Bilicki et al. (2021) with the stellar masses of Brouwer et al. (2021) rebuilt
    as stated in the module's docstring: a dict of arrays."""
    from astropy.io import fits
    kdir = os.path.join(data_dir, 'kids-dr4-brightsample-2026-11-30')
    with fits.open(os.path.join(kdir, 'KiDS_DR4_brightsample.fits'), memmap=False) as h:
        a = h[1].data
        out = {'ra': np.array(a['RAJ2000'], float), 'dec': np.array(a['DECJ2000'], float),
               'mag_auto': np.array(a['MAG_AUTO_CALIB'], float), 'zph': np.array(a['zphot_ANNz2'], float),
               'masked': np.array(a['masked'], int)}
    with fits.open(os.path.join(kdir, 'KiDS_DR4_brightsample_LePhare.fits'), memmap=False) as h:
        b = h[1].data
        assert np.array_equal(np.array(b['RAJ2000'], float), out['ra']), 'the two files are not in the same order'
        for k in ('MASS_BEST', 'REDSHIFT', 'MAG_ABS_u', 'MAG_ABS_r', 'K_COR_u', 'K_COR_r'):
            out[k] = np.array(b[k], float)
    good = (out['MASS_BEST'] > -90) & (out['MAG_ABS_r'] > -90) & (out['MAG_ABS_u'] > -90)
    dm = dist_mod_lephare(out['REDSHIFT'])
    out['mag_r_tmpl'] = out['MAG_ABS_r'] + dm + out['K_COR_r']
    out['mag_u_tmpl'] = out['MAG_ABS_u'] + dm + out['K_COR_u']
    out['log_fluxscale'] = (out['mag_r_tmpl'] - out['mag_auto']) / 2.5
    out['logm_b'] = np.where(good, out['MASS_BEST'] + out['log_fluxscale'] + NORM_GAMA, np.nan)
    out['u_r'] = np.where(good, out['mag_u_tmpl'] - out['mag_r_tmpl'], np.nan)
    out['good'] = good
    return out


def mstar_at_redshift(logm, z_from, z_to):
    """A stellar mass moved from one redshift to another at fixed flux and mass-to-light ratio: the luminosity
    distance squared, in LePhare's background."""
    return logm + 0.4 * (dist_mod_lephare(z_to) - dist_mod_lephare(z_from))
