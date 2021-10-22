class Constant:
    '''Constant rate of breakup for particles of any size'''
    def __init__(self, a):
        self.a = a
        self.core = None

    def __call__(self, output):
        output *= 0
        output += self.a

    def register(self, builder):
        self.core = builder.core