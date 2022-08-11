"""
Always produces N fragments in a given collisional breakup
"""

import numpy as np


class SometimesN:
    def __init__(self, n, prob_n, else_n=1.0, vmin=0.0, nfmax=None):
        self.particulator = None
        self.n = float(n)
        self.P_n = float(prob_n)
        self.else_n = else_n

    def __call__(self, output, u01, is_first_in_pair):
        self.particulator.backend.sometimes_n(
            n_fragment=output, nf=self.n, prob_n=self.P_n, else_n=self.else_n, rand=u01
        )

    def register(self, builder):
        self.particulator = builder.particulator
