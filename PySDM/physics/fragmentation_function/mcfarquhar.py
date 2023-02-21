"""
Formulae supporting `PySDM.dynamics.collisions.breakup_fragmentations.mcfarquhar`
"""


import numpy as np


class McFarquharNf:  # pylint: disable=too-few-public-methods
    def __init__(self, _):
        pass

    @staticmethod
    def p_lognormal(D, H, mu, sigma):
        return (
            H / D * np.exp(-0.5 * (np.log(D) - mu)**2 / sigma**2)
        )
    
    @staticmethod
    def p_gaussian(D, H, mu, sigma):
        return (
            H * np.exp(-0.5 * (D - mu)**2 / sigma**2)
        )

    @staticmethod
    def p_dirac(D, mu, tol=1e-2):
        if np.abs((D-mu)/mu) < tol:
            return (1/(mu*tol))
        else:
            return (0.0)