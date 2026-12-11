'''creates design matrices using variety of sampling techniques'''

import numpy as np
import pandas as pd
from numpy import random
from scipy.stats import qmc
from scipy.stats.qmc import LatinHypercube


class UniformSampler:
    '''
    docstring
    '''

    def __init__(self, size: list, lower_bounds: list, upper_bounds: list):
        self.samples = size
        self.lower_bounds = lower_bounds
        self.upper_bounds = upper_bounds

        self.generate_samples()

    def generate_samples(self) -> np.array:
        '''
        generates uniform grid of samples based on inputted user bounds and sample numbers
        '''
        if len(self.upper_bounds) and len(self.lower_bounds) != len(self.samples):
            raise ValueError("upper and lower bounds must be same length")

        parameter_number = len(self.upper_bounds)

        self.lower_bounds = np.asarray(self.lower_bounds, dtype=float)
        self.upper_bounds = np.asarray(self.upper_bounds, dtype=float)
        self.samples = np.asarray(self.samples, dtype=int)

        ranges = self.upper_bounds-self.lower_bounds

        spacings = ranges/self.samples

        total_samples = np.prod(self.samples)

        values = np.empty(total_samples)

        for i in range(parameter_number):
            coordinates = np.arange(self.lower_bounds[i], self.upper_bounds[i], spacings[i], dtype = object)
            values = np.append(values, coordinates)


            
        print(values)
            


if __name__ == "__main__":
    UniformSampler(size =[4, 2],
                   lower_bounds=[0, 5],
                   upper_bounds=[4, 10])





#class RandomSampler:

#class CartesianGridSampler:

#class LatinHypercubeSampler:

#class NormalSampler:

