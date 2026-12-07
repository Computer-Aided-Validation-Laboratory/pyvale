'''module docstring'''
# right just using this one to try get some code to go!

import numpy as np
from numpy import random

from scipy.stats import qmc

from scipy.stats.qmc import LatinHypercube

SAMPLES = 20

youngs_modulus = 108*10**-3 #MPa
youngs_modulus_range = 50*10**-3

poissons_ratio = 0.33
poissons_ratio_range = 0.05

# should probs change the inputs here tho so that it will generate like x arrays
# for x input parameters, use args/kwargs for the inputs?

def random_matrix(samples: int, emod: float, pratio: float,
                             emod_range: float, pratio_range: float) -> np.array:
    '''
    generates a design matrix based on user inputted parameters and parameter
    spaces. matrix is generated randomly

    Args:
        samples (int): how many of each parameter is being generated (no. of rows)
        emod (float): value of youngs modulus
        pratio (float): value of poissons ratio
        emod_range (float): plus minus for youngs mod (what values are generated between)
        pratio_range (float): plus minus for poissons ratio

    Returns:
        design_matrx (np.array) -> the generated design matrix
    '''

    emod_min = emod - emod_range
    emod_max = emod + emod_range

    pratio_max = pratio - pratio_range
    pratio_min = pratio + pratio_range

    emod_array = random.uniform(low = emod_min, high = emod_max, size = samples)
    pratio_array = random.uniform(low = pratio_min, high = pratio_max, size = samples)

    design_matrix = np.column_stack((emod_array, pratio_array))

    return design_matrix


def latin_hypercube_matrix(samples: int, parameters: list, plus_minus: list) -> np.array:
    '''
    docstring
    '''

    parameters = np.asarray(parameters)
    plus_minus = np.asarray(plus_minus)
    
    number_of_params = len(parameters)

    lowers = parameters - plus_minus
    uppers = parameters + plus_minus

    sampler = qmc.LatinHypercube(d=number_of_params)

    sample = sampler.random(n=samples)

    design_matrix = qmc.scale(sample, l_bounds = lowers, u_bounds = uppers)

    return design_matrix

def cartesian_grid_matrix(samples:int, parameters: list, plus_minus: list) -> np.array:
    '''docstring'''

    design_matrix = None

    target_samples = samples
    n_parameters = len(parameters)
    levels = max(2, int(np.ceil(target_samples**(1/n_parameters))))

    if n_parameters >= 5:
        print('too many parameters for suitable cartesian grid')
    elif 3**n_parameters >= target_samples:
        print('cartesian grid not suitable for design')
    else:
        parameters = np.asarray(parameters)
        plus_minus = np.asarray(plus_minus)

        lower = parameters - plus_minus
        higher = parameters + plus_minus
        
        axes= [np.linspace(lo, hi, levels) for lo, hi in zip(lower, higher)]

        mesh = np.meshgrid(*axes, indexing='ij')

        design_matrix = np.stack([m.ravel() for m in mesh],axis=-1)

    return design_matrix


if __name__ == "__main__":
    matrix = random_matrix(samples = SAMPLES, emod = youngs_modulus,pratio = poissons_ratio,
                           emod_range=youngs_modulus_range, pratio_range=poissons_ratio_range)
    matrix = latin_hypercube_matrix(samples = SAMPLES, parameters = [youngs_modulus, poissons_ratio],
                                    plus_minus = [youngs_modulus_range, poissons_ratio_range])
    matrix = cartesian_grid_matrix(samples = SAMPLES, parameters = [youngs_modulus, poissons_ratio],
                                   plus_minus =[youngs_modulus_range, poissons_ratio_range])
