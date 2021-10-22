'''
Linear fragmentation function in volume.

For a fragmentation function of the form:
    Q(D0, D) dD = A * (D0)**3 * exp(-B * D) dD
where D0 is the parent droplet size, Q(D) dD is the number of drops of size D
formed from the breakup. Then it can be shown that:
    N_frag = int (Q(D0, D) dD) = A * (D0)**3 / B
and furthermore for consistency with mass conservation:
    D0**3 = int(D**3 Q(D0, D) dD) => 6*A = B**4

Therefore this function takes a single argument C = A/B = 1/6 * B**3, and 
translates to a fragmentation function which is cubic in the parent size D0.
    N_frag = C * (D0)**3
'''
class SpontaneousExpoCube:

    def __init__(self, C):
        self.core = None
        self.C = C  

    def __call__(self, output, u01):
        output[:] = self.core.particles['volume']
        output *= self.C
        
    def register(self, builder):
        self.core = builder.core
        builder.request_attribute('volume')
        