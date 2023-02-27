"""
Formulae supporting `PySDM.dynamics.collisions.breakup_fragmentations.mcfarquhar`
"""

import numpy as np

from PySDM.physics.constants import si


class McFarquharNf:  # pylint: disable=too-few-public-methods
    def __init__(self, _):
        pass

    @staticmethod
    def get_params_lnf(deltaS, We, ds, dl):
        dlCM = dl / si.cm
        dsCM = ds / si.cm

        # Equation (17)
        amu_lnf = -3.884 * si.cm
        bmu_lnf = 1.115 * np.log(si.cm)
        cmu_lnf = -6.6e6 * si.J
        mu_lnf = amu_lnf + bmu_lnf * (1 - np.exp(cmu_lnf * deltaS))

        as_lnf = 0.408 * np.log(si.cm)
        bs_lnf = -0.105 * np.log(si.cm)
        cs_lnf = -1.546
        sigma_lnf = as_lnf + bs_lnf * (We + cs_lnf) ** 2

        Ff1 = (  # LL eq 3.3
            (-2.25e4 * (dlCM - 0.403) ** 2 - 37.9) * (dsCM) ** (2.5)
            + 9.67 * (dlCM - 0.170) ** 2
            + 4.95
        )
        Ff2 = 1.02e4 * dsCM ** (2.83) + 2
        Ff = Ff1 + Ff2
        Flnf = Ff - 2
        D0 = 0.05 * si.cm

        Hlnf = (
            Flnf
            / sigma_lnf
            * np.sqrt(2 / np.pi)
            * (1 + np.erf((mu_lnf - np.log(D0)) / np.sqrt(2) / sigma_lnf))
        )

        return (Hlnf, mu_lnf, sigma_lnf)

    @staticmethod
    def get_params_sf(We, CKE, ds):
        dsCM = ds / si.cm

        # Equation (19)
        mu_sf = dsCM

        # Equation (20)
        aH_sf = 54.1 / si.cm
        bH_sf = -0.851
        cH_sf = 10.4 / si.cm
        H_sf = aH_sf * (We**bH_sf) + cH_sf

        # Equation (11)
        sigma_sf = 1 / (np.sqrt(2 * np.pi) * H_sf)

        return (H_sf, mu_sf, sigma_sf)

    def get_params_lns(We, CKE, St):
        # Equation (21)
        amu_lns = -3.65 * np.log(si.cm)
        bmu_lns = 0.51 * np.log(si.cm)
        mu_lns = amu_lns + bmu_lns * We

        # Equation (22)
        as_lns = 0.279 * np.log(si.cm)
        bs_lns = 1.91e4 * np.log(si.cm) / si.J
        sigma_lns = as_lns + bs_lns * CKE

        Fs = 5 * np.erf((St - 2.52e-6) / (1.85e-6)) + 6  # LL (3.7)
        Flns = Fs - 1
        D0 = 0.05 * si.cm

        Hlns = (
            Flns
            / sigma_lns
            * np.sqrt(2 / np.pi)
            * (1 + np.erf((mu_lns - np.log(D0)) / np.sqrt(2) / sigma_lns))
        )

        return (Hlns, mu_lns, sigma_lns)

    def get_params_ls(gam, deltaS):
        # Equation (23)
        as_ls = 0.00612 * si.cm
        bs_ls = 9.65e-4 * si.cm
        cs_ls = 3.84e4 * si.cm / si.J
        sigma_ls = as_ls + bs_ls * gam + cs_ls * deltaS

        return sigma_ls

    def get_params_lnd(gam, CKE, ds, dl):
        dlCM = dl / si.cm
        dsCM = ds / si.cm
        # Equation (24)
        amu_lnd = -2.904 * np.log(si.cm)
        bmu_lnd = 1.224 * np.log(si.cm)
        mu_lnd = amu_lnd + bmu_lnd * gam

        # Equation (25)
        as_lnd = 0.0949 * np.log(si.cm)
        bs_lnd = 2.131 * np.log(si.cm) / si.cm
        cs_lnd = -2.986 * np.log(si.cm) / si.cm
        sigma_lnd = as_lnd + bs_lnd * dlCM + cs_lnd * dsCM

        Fd = 297.5 + 23.7 * np.log(CKE)  # LL (3.9)
        Flnd = Fd - 1
        D0 = 0.05 * si.cm

        Hlnd = (
            Flnd
            / sigma_lnd
            * np.sqrt(2 / np.pi)
            * (1 + np.erf((mu_lnd - np.log(D0)) / np.sqrt(2) / sigma_lnd))
        )

        return (Hlnd, mu_lnd, sigma_lnd)

    def get_params_ld(CKE):
        # Equation (26)
        as_ld = -0.0233 * si.cm
        bs_ld = 6.76e3 * si.cm / si.J
        sigma_ld = as_ld + bs_ld * CKE

        return sigma_ld


@staticmethod
def p_lognormal(D, H, mu, sigma):
    return H / D * np.exp(-0.5 * (np.log(D) - mu) ** 2 / sigma**2)


@staticmethod
def p_gaussian(D, H, mu, sigma):
    return H * np.exp(-0.5 * (D - mu) ** 2 / sigma**2)


@staticmethod
def p_dirac(D, mu, tol=1e-2):
    if np.abs((D - mu) / mu) < tol:
        return 1 / (mu * tol)
    else:
        return 0.0
