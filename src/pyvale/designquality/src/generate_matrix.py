'''
contains class of GenerateMatrix which generates the design matrix based off of user-inputted parameters 
and parameter spaces. contains three ways of doing this: randomly generated parameter values based off of
parameter space, matrix generated from latin hypercube sampling and using cartesian grid if possible.
also contains method 'normalise matrix' for normalising a matrix to the unit hypercube
'''

import numpy as np
from numpy import random
from scipy.stats import qmc
from scipy.stats.qmc import LatinHypercube


class GenerateMatrix:
    '''
    class for generating design matrices to be used in design quality assessments.
    three options for generating a design 

    Attributes:
        samples (int): number of samples (rows in design matrix)
        parameters (list): values of parameters (mean) being sampled around
        plus_minus (list): values added/subtracted to/from parameter values to get the
        parameter ranges being sampled

    Methods:
        random_matrix() -> np.array:
            generates a design matrix based on user inputted parameters and parameter
            spaces. matrix is generated randomly
        
        latin_hypercube_matrix() -> np.array:
            generates a design matrix using latin hypercube sampling based on user
            inputted parameter values and ranges

        cartesian_grid_matrix() -> np.array:
            generates a design matrix using a cartesian grid if possible based on user
            inputted parameter values and ranges

        generate() -> np.array
            generates the matrices by running the above methods
    '''

    def __init__(self, samples: int, parameters: list, plus_minus: list):

        self.samples = samples
        self.parameters = parameters
        self.plus_minus = plus_minus

        self.generate()

    def random_matrix(self) -> np.array:
        '''
        generates a design matrix based on user inputted parameters and parameter
        spaces. matrix is generated randomly

        Args:
            None

        Returns:
            design_matrx (np.array) -> the generated design matrix
        '''

        parameters = np.asarray(self.parameters, dtype = float)
        plus_minus = np.asarray(self.plus_minus, dtype = float)

        if len(self.parameters) != len(self.plus_minus):
            raise ValueError("parameters and plus_minus must be the same length")

        mins = parameters - plus_minus
        maxs = parameters + plus_minus


        design_matrix = random.uniform(low=mins, high=maxs, size=(self.samples, len(self.parameters)))

        return design_matrix


    def latin_hypercube_matrix(self) -> np.array:
        '''
        generates a design matrix based on latin hypercube sampling. works by splitting the
        parameter space into even probability bins and selecting a point in each one. then each
        paramaters values are shuffled so that the samples are mixed up.

        Args:
            None

        Returns:
            design_matrix (np.array): design matrix to be used in subsequent analysis
        '''

        parameters = np.asarray(self.parameters, dtype = float)
        plus_minus = np.asarray(self.plus_minus, dtype = float)

        number_of_params = len(self.parameters)

        if len(self.parameters) != len(self.plus_minus):
            raise ValueError("parameters and plus_minus must be the same length")

        lowers = parameters - plus_minus
        uppers = parameters + plus_minus

        sampler = LatinHypercube(d=number_of_params)
        sample = sampler.random(n=self.samples)
        design_matrix = qmc.scale(sample, l_bounds = lowers, u_bounds = uppers)

        return design_matrix

    def cartesian_grid_matrix(self) -> np.array:
        '''
        generates design matrix using cartesian grid. Will generate the grid based on the
        condition that 3**(n_parameters) <= sample_number as otherwise will only have
        two levels of comparison. If have more than 5 parameters, it will be too large to
        use cartesian grid (minimum will be 3^5 = 243). raises ValueErrors if conditions are
        broken.

        Args:
            None

        Returns:
            design_matrix (np.array): generated design matrix to be used in subsequent analysis
        '''

        design_matrix = None

        target_samples = self.samples
        n_parameters = len(self.parameters)
        levels = max(2, int(np.ceil(target_samples**(1/n_parameters))))

        if n_parameters >= 5:
            raise ValueError('too many parameters for suitable cartesian grid')
        if 3**n_parameters >= target_samples:
            raise ValueError('cartesian grid not suitable for design - too many parameters for samples')

        parameters = np.asarray(self.parameters, dtype = float)
        plus_minus = np.asarray(self.plus_minus, dtype = float)

        if len(self.parameters) != len(self.plus_minus):
            raise ValueError("parameters and plus_minus must be the same length")

        lower = parameters - plus_minus
        higher = parameters + plus_minus

        axes= [np.linspace(lo, hi, levels) for lo, hi in zip(lower, higher)]

        mesh = np.meshgrid(*axes, indexing='ij')

        design_matrix = np.stack([m.ravel() for m in mesh],axis=-1)

        return design_matrix

    def generate(self) -> np.array:
        '''
        generates design matrices based on user inputted sample number, parameters
        and parameter ranges. Runs the cartesian grid method if possible.

        Args:
            None
        
        Returns:
            random_design_matrix (np.array): matrix generated from random generation
            latin_hypercube_design_matrix (np.array): matrix generated using latin hypercube sampling
            cartesian_grid_design_matrix (np.array): matrix generated using a cartesian grid
        '''
        random_design_matrix = self.random_matrix()
        latin_hypercube_design_matrix = self.latin_hypercube_matrix()

        if len(self.parameters) < 6 and (3**len(self.parameters) <= self.samples):
            cartesian_grid_design_matrix = self.cartesian_grid_matrix()
        else:
            print('did not generate cartesian grid design matrix as parameter/samples values incompatible')
            cartesian_grid_design_matrix = None

        print(cartesian_grid_design_matrix)
        return random_design_matrix, latin_hypercube_design_matrix, cartesian_grid_design_matrix


def normalise_matrix(design_matrix: np.array) -> np.array:
    '''
    computes the min-max normalised matrix based on the inputted design matrix
    
    Args:
        design_matrix (np.array) -> user-inputted design matrix of shape (samples,
        parameters)
    Returns:
        normalised_design_matrix (np.array) -> min-max scaled / normalised
        design matrix
    '''
    maximum_values = design_matrix.max(axis = 0, keepdims = True)
    minimum_values = design_matrix.min(axis = 0, keepdims = True)

    ranges = maximum_values - minimum_values

    scale_factors = 1 / ranges
    normalised_design_matrix = (design_matrix - minimum_values) * scale_factors

    return normalised_design_matrix


# might need to make it a bit better than this like is there a distribution that represents each parameter value
# can do the bounds as some multiple of the standard deviations of the values - maybe ask joel what his inputs will
# be.

if __name__ == "__main__":
    GenerateMatrix(samples = 80, parameters = [30, 50], plus_minus= [10, 20])