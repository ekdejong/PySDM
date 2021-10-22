from PySDM.physics import constants as const

class Expon:
    '''Exponential breakup rate by particle diameter: a * r**b'''
    def __init__(self, a, b):
        self.a = a
        self.b = b
        self.core = None

    def __call__(self, output):
        self.core.backend.exponential(output, self.b, self.core.particles['radius'], const.si.um)
        output *= self.a

    def register(self, builder):
        self.core = builder.core
        builder.request_attribute('radius')