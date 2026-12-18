r"""The background on which every computation of Paper II runs: the Planck 2018 fit.

The parameters are those of Planck 2018 TT,TE,EE+lowE+lensing (Planck Collaboration 2020, A&A 641, A6, Table 2),
flat, with one massive neutrino of 0.06 eV:
    h = 0.6736, Omega_b = omega_b / h^2 = 0.0493, Omega_m = (omega_b + omega_c + omega_nu) / h^2 = 0.3152,
with omega_nu = m_nu / 93.14 eV. The matter power of every computation is a CAMB run at the same parameters
(lensing_common.Template), so the power, the distances, the lensing kernels and the baryons' share of the matter share
one background (Paper II §4.1, Appendix A).
"""
P18 = dict(H0=67.36, ombh2=0.02237, omch2=0.1200, mnu=0.06)

H_P18 = P18['H0'] / 100.0
OB_P18 = P18['ombh2'] / H_P18 ** 2
OM_P18 = (P18['ombh2'] + P18['omch2'] + P18['mnu'] / 93.14) / H_P18 ** 2


def label():
    """One line that states the background in a results file."""
    return f'Planck 2018 background: flat, Omega_m = {OM_P18:.4f}, Omega_b = {OB_P18:.4f}, H0 = {P18["H0"]} km/s/Mpc'
