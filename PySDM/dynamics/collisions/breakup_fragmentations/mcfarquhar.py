"""
See McFarquhar 2004
"""
from PySDM.physics.constants import si
import numpy as np


class McFarquharNf:
    # pylint: disable=too-many-instance-attributes
    def __init__(self, vmin=0.0, nfmax=None):
        self.particulator = None
        self.vmin = vmin
        self.nfmax = nfmax
        self.arrays = {}
        self.mcf_tmp = {}
        self.max_size = None
        self.sum_of_volumes = None
        self.const = None

    def register(self, builder):
        self.particulator = builder.particulator
        self.max_size = self.particulator.PairwiseStorage.empty(
            self.particulator.n_sd // 2, dtype=float
        )
        self.sum_of_volumes = self.particulator.PairwiseStorage.empty(
            self.particulator.n_sd // 2, dtype=float
        )
        self.const = self.particulator.formulae.constants
        builder.request_attribute("radius")
        builder.request_attribute("volume")
        builder.request_attribute("terminal velocity")
        for key in ("deltaS", "Sc", "tmp", "tmp2", "CKE", "We", "gam", "ds"):
            self.arrays[key] = self.particulator.PairwiseStorage.empty(
                self.particulator.n_sd // 2, dtype=float
            )
        for key in ("mu_lnf", "sigma_lnf", "H_sf", "mu_lns", "sigma_lns", "sigma_ls", "mu_lnd","sigma_lnd","sigma_ld"):
            self.straub_tmp[key] = self.particulator.PairwiseStorage.empty(
                self.particulator.n_sd // 2, dtype=float
            )
        for key in ("S_init"):
            self.arrays[key] = self.particulator.PairwiseStorage.empty(
                self.particulator.n_sd, dtype=float
            )

    def __call__(self, nf, frag_size, u01, is_first_in_pair):
        self.max_size.max(self.particulator.attributes["volume"], is_first_in_pair)
        self.sum_of_volumes.sum(
            self.particulator.attributes["volume"], is_first_in_pair
        )
        self.arrays["ds"].min(self.particulator.attributes["radius"], is_first_in_pair)
        self.arrays["ds"] *= 2

        # COMPUTE NECESSARY DIMENSIONLESS NUMBERS
        # compute deltaS
        self.arrays["S_init"][:] = self.particulator.attributes["volume"]
        self.arrays["S_init"] ** 2/3
        self.arrays["S_init"] *= (
            self.const.PI * self.const.sgm_w * (6 / self.const.PI) ** (2 / 3)
        )
        self.arrays["tmp"].sum(self.particulator.attributes["volume"], is_first_in_pair)
        self.arrays["deltaS"][:] = self.arrays["tmp"][:]  # TODO #976
        self.arrays["deltaS"] **= 2 / 3
        self.arrays["deltaS"] *= (
            self.const.PI * self.const.sgm_w * (6 / self.const.PI) ** (2 / 3)
        )
        self.arrays["tmp2"].sum(self.arrays["S_init"], is_first_in_pair)
        self.arrays["deltaS"] -= self.arrays["tmp2"]

        # compute CKE
        self.arrays["tmp"] *= 2
        self.arrays["tmp2"].distance(
            self.particulator.attributes["terminal velocity"], is_first_in_pair
        )
        self.arrays["tmp2"] **= 2
        self.arrays["CKE"].multiply(
            self.particulator.attributes["volume"], is_first_in_pair
        )
        self.arrays["CKE"].divide_if_not_zero(self.arrays["tmp"])
        self.arrays["CKE"] *= self.arrays["tmp2"]
        self.arrays["CKE"] *= self.const.rho_w

        # compute Weber number, W
        self.arrays["We"][:] = self.arrays["CKE"][:]  # TODO #976
        self.arrays["We"].divide_if_not_zero(self.arrays["Sc"])

        self.arrays["gam"].max(self.particulator.attributes["radius"], is_first_in_pair)
        self.arrays["tmp"].min(self.particulator.attributes["radius"], is_first_in_pair)
        self.arrays["gam"].divide_if_not_zero(self.arrays["tmp"])

        # Equation (17)
        amu_lnf = -3.884 * si.cm
        bmu_lnf = 1.115 * np.log(si.cm)
        cmu_lnf = -6.6e6 * si.J
        self.arrays["mu_lnf"][:] = amu_lnf + bmu_lnf*(1-np.exp(cmu_lnf * self.arrays["deltaS"][:]))

        # Equation (18)
        as_lnf = 0.408 * np.log(si.cm)
        bs_lnf = -0.105 * np.log(si.cm)
        cs_lnf = -1.546
        self.arrays["sigma_lnf"][:] = as_lnf + bs_lnf*(self.arrays["We"][:]+cs_lnf)**2

        # Equation (19)
        self.arrays["mu_sf"][:] = self.arrays["ds"][:]

        # Equation (20)
        aH_sf = 54.1 / si.cm
        bH_sf = -0.851
        cH_sf = 10.4 / si.cm
        self.arrays["H_sf"][:] = aH_sf * (self.arrays["We"][:]**bH_sf) + cH_sf

        # Equation (21)
        amu_lns = -3.65 * np.log(si.cm)
        bmu_lns = 0.51 * np.log(si.cm)
        self.arrays["mu_lns"][:] = amu_lns + bmu_lns * self.arrays["We"][:]

        # Equation (22)
        as_lns = 0.279 * np.log(si.cm)
        bs_lns = 1.91e4 * np.log(si.cm) / si.J
        self.arrays["sigma_lns"][:] = as_lns + bs_lns * self.arrays["CKE"][:]

        # Equation (23)
        as_ls = 0.00612 * si.cm
        bs_ls = 9.65e-4 * si.cm
        cs_ls = 3.84e4 * si.cm / si.J
        self.arrays["sigma_ls"][:] = as_ls + bs_ls * self.arrays["gam"][:] + cs_ls * self.arrays["deltaS"][:]

        # Equation (24)
        amu_lnd = -2.904 * np.log(si.cm)
        bmu_lnd = 1.224 * np.log(si.cm)
        self.arrays["mu_lnd"][:] = amu_lnd + bmu_lnd * self.arrays["gam"][:]

        # Equation (25)
        as_lnd = 0.0949 * np.log(si.cm)
        bs_lnd = 2.131 * np.log(si.cm) / si.cm
        cs_lnd = -2.986 * np.log(si.cm) / si.cm
        self.arrays["sigma_lnd"][:] = as_lnd + bs_lnd*self.arrays["gam"][:]*self.arrays["ds"][:] + cs_lnd*self.arrays["ds"][:]

        # Equation (26)
        as_ld = -0.0233 * si.cm
        bs_ld = 6.76e3 * si.cm / si.J
        self.arrays["sigma_ld"][:] = as_ld + bs_ld*self.arrays["CKE"][:]

        self.particulator.backend.mcfarquhar_fragmentation(
            n_fragment=nf,
            deltaS=self.arrays["deltaS"],
            W=self.arrays["We"],
            CKE=self.arrays["CKE"],
            dsdl=self.arrays["gam"],
            ds=self.arrays["ds"],
            frag_size=frag_size,
            v_max=self.max_size,
            x_plus_y=self.sum_of_volumes,
            rand=u01,
            vmin=self.vmin,
            nfmax=self.nfmax,
            mu_lnf=self.arrays["mu_lnf"],
            sigma_lnf=self.arrays["sigma_lnf"],
            H_sf=self.arrays["H_sf"],
            sigma_lns=self.arrays["sigma_ls"],
            mu_lnd=self.arrays["mu_lnd"],
            sigma_lnd=self.arrays["sigma_lnd"],
            sigma_ld=self.arrays["sigma_ld"]
        )