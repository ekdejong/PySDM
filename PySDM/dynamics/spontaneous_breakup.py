"""
Created at 05.13.21 by jb-mackay
"""

import numpy as np
from PySDM.physics import si
from PySDM.dynamics.impl.random_generator_optimizer import RandomGeneratorOptimizer
from PySDM.dynamics.impl.random_generator_optimizer_nopair import RandomGeneratorOptimizerNoPair
import warnings

# checks that timestep is within this range
default_dt_coal_range = (.1 * si.second, 100 * si.second)


class SpontaneousBreakup:

    def __init__(self,
                 breakup_rate, # rate function
                 fragmentation, # frag function 
                 seed=None, # rng seed
                 croupier=None,
                 optimized_random=False,
                 substeps: int = 1,
                 adaptive: bool = False,
                 dt_coal_range=default_dt_coal_range
                 ):
        assert substeps == 1 or adaptive is False

        self.core = None # .core is the parent for all attributes, dynamics, etc
        self.enable = True # on/off for the dynamic

        self.breakup_rate = breakup_rate
        self.fragmentation = fragmentation
        self.seed = seed

        assert dt_coal_range[0] > 0
        self.croupier = croupier
        self.optimized_random = optimized_random
        self.__substeps = substeps
        self.adaptive = adaptive
        self.stats_n_substep = None
        self.stats_dt_min = None
        self.dt_coal_range = tuple(dt_coal_range)

        # temporary storage for outputs (may need add some (and remove))
        self.n_fragment = None
        self.breakup_rate_temp = None
        self.norm_factor_temp = None # renormalizes the system
        self.prob = None
        self.dt_left = None

        # simulation diagnositcs (TODO)
       

    # registering the process with the builder (initialization)
    def register(self, builder):
        self.core = builder.core

        # outputs a random number (will need one for IF breakup? and for fragmentation number)
        self.rnd_opt = RandomGeneratorOptimizerNoPair(optimized_random=self.optimized_random,
                                                dt_min=self.dt_coal_range[0],
                                                seed=self.seed) #self.core.formulae.seed+1)
        self.rnd_opt_frag = RandomGeneratorOptimizerNoPair(optimized_random=self.optimized_random,
                                                dt_min=self.dt_coal_range[0],
                                                seed=self.seed) #self.core.formulae.seed+1)
        
        self.optimised_random = None

        if self.dt_coal_range[1] > self.core.dt:
            self.dt_coal_range = (self.dt_coal_range[0], self.core.dt)
        assert self.dt_coal_range[0] <= self.dt_coal_range[1]

        # init temporary storage; swap to Storage (see Condensation)
        self.n_fragment = self.core.Storage.empty(self.core.n_sd, dtype=int)
        self.breakup_rate_temp = self.core.Storage.empty(self.core.n_sd, dtype=float)
        self.norm_factor_temp = self.core.Storage.empty(self.core.mesh.n_cell, dtype=float)
        self.prob = self.core.Storage.empty(self.core.n_sd, dtype=float) # does the event happen?
        self.dt_left = self.core.Storage.empty(self.core.mesh.n_cell, dtype=float)

        self.stats_n_substep = self.core.Storage.empty(self.core.mesh.n_cell, dtype=int)
        self.stats_n_substep[:] = 0 if self.adaptive else self.__substeps
        self.stats_dt_min = self.core.Storage.empty(self.core.mesh.n_cell, dtype=float)
        self.stats_dt_min[:] = np.nan

        # registering helper processes
        self.rnd_opt.register(builder)
        self.rnd_opt_frag.register(builder)
        self.breakup_rate.register(builder)
        self.fragmentation.register(builder)

        if self.croupier is None:
            self.croupier = self.core.backend.default_croupier
        
        # Diagnostics
        # self.collision_rate = self.core.Storage.from_ndarray(np.zeros(self.core.mesh.n_cell, dtype=int))
        # self.collision_rate_deficit = self.core.Storage.from_ndarray(np.zeros(self.core.mesh.n_cell, dtype=int))

    def __call__(self):
        if self.enable:
            if not self.adaptive:
                for _ in range(self.__substeps):
                    self.step()
            else:
                self.dt_left[:] = self.core.dt

                # work on all particles
                while self.core.particles.get_working_length() != 0:
                    self.core.particles.cell_idx.sort_by_key(self.dt_left)
                    self.step() # do breakup

                self.core.particles.reset_working_length()
                self.core.particles.reset_cell_idx()
            self.rnd_opt.reset()
            self.rnd_opt_frag.reset()

    def step(self):
        # (1) Make the superdroplet list and random numbers for fragmentation
        rand = self.rnd_opt.get_random_arrays() # does event occur
        rand_frag = self.rnd_opt_frag.get_random_arrays() # for # fragments
        
        # (3a) Compute the probability of spontaneous breakup
        self.compute_probability(self.prob, self.is_first_in_pair)
        
        # (3b) Compute the number of fragments
        self.compute_n_fragment(self.n_fragment, rand_frag, self.is_first_in_pair)
        
        # (4) Compute gamma...
        self.compute_gamma(self.prob, rand, self.is_first_in_pair)
        
        # (5) Perform the collisional-breakup step: 
        self.core.particles.breakup(gamma=self.prob, n_fragment=self.n_fragment, is_first_in_pair=self.is_first_in_pair)
        
        if self.adaptive:
            self.core.particles.cut_working_length(self.core.particles.adaptive_sdm_end(self.dt_left))

    # (3) TODO: Does spont breakup occur?
    def compute_probability(self, prob, is_first_in_pair):
        self.kernel(self.kernel_temp, is_first_in_pair) # args: 1: where to put output (hint: temp storage), other args
        self.coal_eff(self.coal_eff_temp, is_first_in_pair)
        self.coal_eff_temp *= self.neg_ones
        self.coal_eff_temp -= self.neg_ones
        # P_jk = max(xi_j, xi_k)*P_jk*E_c
        prob.max(self.core.particles['n'], is_first_in_pair)
        prob *= self.kernel_temp
        prob *= self.coal_eff_temp

        self.core.normalize(prob, self.norm_factor_temp)
        
    # (4a) Compute n_fragment
    def compute_n_fragment(self, n_fragment, u01, is_first_in_pair):
        self.fragmentation(n_fragment, u01, is_first_in_pair)

    # (4) Compute gamma, i.e. whether the collision leads to breakup
    def compute_gamma(self, prob, rand, is_first_in_pair):
        if self.adaptive:
            self.core.backend.adaptive_sdm_gamma(
                prob,
                self.core.particles['n'],
                self.core.particles["cell id"],
                self.dt_left,
                self.core.dt,
                self.dt_coal_range,
                is_first_in_pair,
                self.stats_n_substep,
                self.stats_dt_min
            )
            if self.stats_dt_min.amin() == self.dt_coal_range[0]:
                warnings.warn("breakup adaptive time-step reached dt_min")
        else:
            prob /= self.__substeps
            
        # src is ../backends/numba/impl/_algorithmic_methods.py, line 149
        self.core.backend.compute_gamma(
            prob,
            rand,
            self.core.particles['n'],
            self.core.particles["cell id"],
            self.collision_rate_deficit,
            self.collision_rate,
            is_first_in_pair
        )
        

