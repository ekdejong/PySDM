"""
See McFarquhar 2004
"""
import numpy as np

from PySDM.physics.constants import si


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
        for key in (
            "mu_lnf",
            "sigma_lnf",
            "H_sf",
            "mu_lns",
            "sigma_lns",
            "sigma_ls",
            "mu_lnd",
            "sigma_lnd",
            "sigma_ld",
        ):
            self.straub_tmp[key] = self.particulator.PairwiseStorage.empty(
                self.particulator.n_sd // 2, dtype=float
            )
        for key in "S_init":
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
        self.arrays["S_init"] ** 2 / 3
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
            sigma_ld=self.arrays["sigma_ld"],
        )
